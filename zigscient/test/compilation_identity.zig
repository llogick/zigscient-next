//! Compilation-generation invariants for cached type/AIR data.
//!
//! A `Build` slot survives a redo while its `Compilation` does not. Cached
//! entries carry the ID of the compilation that produced them; readers accept
//! an entry only when it matches the slot's current generation and the slot
//! currently has a compilation.

const std = @import("std");
const builtin = @import("builtin");
const stk = @import("stk");

const context = @import("harness/context.zig");
const Aira = stk.Aira;

const Ast = std.zig.Ast;

test "CompilationId is monotonic and never zero" {
    const first = stk.BldDoc.CompilationId.next();
    const second = stk.BldDoc.CompilationId.next();

    try std.testing.expect(!first.eql(.zero));
    try std.testing.expect(!first.eql(second));
    try std.testing.expect(second.raw > first.raw);
}

test "computed data rejects entries from a replaced compilation" {
    const allocator = std.testing.allocator;

    var computed: stk.ZigDoc.ComputedData = .{};
    defer computed.type_decls.deinit(allocator);

    var build: stk.BldDoc.Build = .{};
    var dummy: stk.ZigDoc.Compilation = undefined;
    build.compilation = &dummy;

    const node: Ast.Node.Index = @fromBackingInt(@intCast(1));
    const old_id = stk.BldDoc.CompilationId.next();
    build.compilation_id = old_id;
    dummy.stk_compilation_id = old_id;

    try computed.type_decls.put(allocator, node, .{
        .ty = undefined,
        .tid = .main,
        .compilation_id = old_id,
    });

    // The entry belongs to the slot's current generation.
    try std.testing.expect(computed.typeDeclForBuild(&build, node) != null);

    // A redo advances the slot's generation before attaching the new
    // compilation. The old compilation is still attached but no longer current.
    build.compilation_id = stk.BldDoc.CompilationId.next();
    try std.testing.expect(computed.typeDeclForBuild(&build, node) == null);

    // Once the new compilation attaches, the old entry is still stale.
    const new_id = build.compilation_id;
    dummy.stk_compilation_id = new_id;
    try std.testing.expect(computed.typeDeclForBuild(&build, node) == null);

    // An attached compilation from another incarnation is not current, even if
    // a cache entry happens to match the slot's generation.
    dummy.stk_compilation_id = old_id;
    try std.testing.expect(build.currentCompilation() == null);
    try std.testing.expect(computed.typeDeclForBuild(&build, node) == null);

    // A compiler thread that outlived its compilation writes with the ID it
    // captured at attach time, not the slot's newer ID.
    try computed.type_decls.put(allocator, node, .{
        .ty = undefined,
        .tid = .main,
        .compilation_id = old_id,
    });
    try std.testing.expect(computed.typeDeclForBuild(&build, node) == null);

    // A missing compilation is a cache miss even when the IDs match.
    dummy.stk_compilation_id = new_id;
    try computed.type_decls.put(allocator, node, .{
        .ty = undefined,
        .tid = .main,
        .compilation_id = new_id,
    });
    build.compilation = null;
    try std.testing.expect(computed.typeDeclForBuild(&build, node) == null);
}

test "computed air rejects entries from a replaced compilation" {
    const allocator = std.testing.allocator;

    var computed: stk.ZigDoc.ComputedData = .{};
    defer computed.air.deinit(allocator);

    var build: stk.BldDoc.Build = .{};
    var dummy: stk.ZigDoc.Compilation = undefined;
    build.compilation = &dummy;

    const node: Ast.Node.Index = @fromBackingInt(@intCast(2));
    const old_id = stk.BldDoc.CompilationId.next();
    build.compilation_id = old_id;
    dummy.stk_compilation_id = old_id;

    try computed.air.put(allocator, node, .{
        .air = .{ .instructions = .empty, .extra = .empty },
        .tid = .main,
        .compilation_id = old_id,
    });

    try std.testing.expect(computed.airForBuild(&build, node) != null);

    build.compilation_id = stk.BldDoc.CompilationId.next();
    try std.testing.expect(computed.airForBuild(&build, node) == null);

    build.compilation_id = old_id;
    build.compilation = null;
    try std.testing.expect(computed.airForBuild(&build, node) == null);
}

test "Aira - a missing compilation is a cache miss" {
    const server = try context.createServer(null);
    defer server.destroy();

    const store = &server.document_store;
    const allocator = std.testing.allocator;
    const uri = "file:///nonexistent/aira.zig";
    try store.openLspSyncedDocument(uri, "pub fn foo() void {}\n");

    const handle = store.getHandle(uri) orelse return error.MissingHandle;
    const fn_decl = handle.tree.rootDecls()[0];

    // Assert the lookup path reaches the function scope, so a failure to find
    // the build below cannot be masked by `Aira.init` bailing out earlier.
    const doc_scope = try handle.getDocumentScope();
    const fn_scope = stk.DocumentScope.innermostScopeAtIndexWithTag(
        doc_scope,
        handle.tree.tokens.items(.start)[handle.tree.firstToken(fn_decl)],
        .initOne(.function),
    ).unwrap() orelse return error.NoFunctionScope;
    try std.testing.expect(doc_scope.getScopeAstNode(fn_scope) != null);

    var buf: [1]Ast.Node.Index = undefined;
    const fn_proto = handle.tree.fullFnProto(&buf, fn_decl).?.ast.proto_node;

    var build: stk.BldDoc.Build = .{
        .has_completed_once = true,
        .compilation_id = stk.BldDoc.CompilationId.next(),
    };
    defer handle.computed_data.build = null;

    // The AIR cache still holds an entry from the destroyed compilation. With
    // no attached compilation, Aira must report a miss rather than unwrap it.
    try handle.computed_data.air.put(allocator, fn_proto, .{
        .air = .{ .instructions = .empty, .extra = .empty },
        .tid = .main,
        .compilation_id = build.compilation_id,
    });
    handle.computed_data.build = &build;

    try std.testing.expect(try Aira.init(store, handle, fn_decl) == null);
}

test "CompilationState io aliases the state-owned io impl" {
    // The fixture (empty args vector) and `Threaded`'s Argv0 handling are
    // only valid on zigscient's supported targets; elsewhere `Args.Vector`
    // and `Argv0.init` differ, so skip explicitly instead of risking silent
    // misbehavior when someone adapts the test to another platform.
    switch (builtin.os.tag) {
        .linux, .macos, .windows => {},
        else => return error.SkipZigTest,
    }

    // `Io.io()` returns `userdata = receiver`, so `state.io` must point at
    // the state-owned impl. Wiring it from a receiver that dies with the
    // wiring call (a stack local) leaves every `io` user holding a dangling
    // pointer into reused memory once that frame is gone.
    stk.compiler.globals.root_gpa = std.testing.allocator;
    stk.compiler.globals.init = .{
        .environ = .empty,
        .args = .{ .vector = &.{} },
    };

    var state: stk.compiler.CompilationState = .{};
    // `CompilationState.deinit` also closes the `dirs` handles, which only
    // the full compilation-init path initializes; this test wires only io,
    // so it tears down only the io impl.
    defer if (state.io_impl) |*impl| impl.deinit();

    try state.initIo();

    try std.testing.expect(state.io_impl != null);
    try std.testing.expectEqual(
        @intFromPtr(state.io.userdata.?),
        @intFromPtr(&state.io_impl.?),
    );
}
