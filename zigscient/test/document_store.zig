//! Document-store invariants that are not observable through the LSP loop:
//! mutex discipline (map access under lock) and handle lifetime (retire, don't free).

const std = @import("std");
const builtin = @import("builtin");
const ls_kit = @import("ls-kit");

const context = @import("harness/context.zig");

const DocumentStore = ls_kit.DocumentStore;
const Handle = DocumentStore.Handle;
const offsets = ls_kit.offsets;

/// A temp directory plus its absolute path, for tests that load real files
/// through `DocumentStore` (which requires absolute fs paths).
const TempDir = struct {
    tmp: std.testing.TmpDir,
    abs_path: []u8,

    fn init(allocator: std.mem.Allocator) !TempDir {
        const io = std.testing.io;
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const cwd = try std.process.currentPathAlloc(io, allocator);
        defer allocator.free(cwd);
        const abs_path = try std.fs.path.join(allocator, &.{ cwd, ".zig-cache", "tmp", &tmp.sub_path });
        errdefer allocator.free(abs_path);
        return .{ .tmp = tmp, .abs_path = abs_path };
    }

    fn deinit(self: *TempDir, allocator: std.mem.Allocator) void {
        allocator.free(self.abs_path);
        self.tmp.cleanup();
    }

    fn uriFor(self: *TempDir, allocator: std.mem.Allocator, name: []const u8) ![]u8 {
        const path = try std.fs.path.join(allocator, &.{ self.abs_path, name });
        defer allocator.free(path);
        return try ls_kit.uri_util.fromPath(allocator, path);
    }

    fn writeFile(self: *TempDir, name: []const u8, data: []const u8) !void {
        try self.tmp.dir.writeFile(std.testing.io, .{ .sub_path = name, .data = data });
    }

    fn setMtime(self: *TempDir, name: []const u8, timestamp: std.Io.Timestamp) !void {
        try self.tmp.dir.setTimestamps(std.testing.io, name, .{
            .access_timestamp = .{ .new = timestamp },
            .modify_timestamp = .{ .new = timestamp },
        });
    }
};

test "DocumentStore - refresh serializes on the store mutex" {
    const server = try context.createServer(null);
    defer server.destroy();

    const io = std.testing.io;
    var holder: MutexHolder = .{ .store = &server.document_store, .io = io };
    server.wait_group.async(io, MutexHolder.run, .{&holder});

    // If the task ran inline there is no concurrency to observe (single-threaded
    // Io); the assertion below would be meaningless.
    if (holder.finished.load(.acquire)) return error.SkipZigTest;

    while (!holder.locked.load(.acquire)) std.atomic.spinLoopHint();

    const start = std.Io.Timestamp.now(io, .awake);
    const removed = try server.document_store.refreshDocumentFromFileSystem(
        "file:///nonexistent/refresh.zig",
        true,
    );
    const elapsed_ns = std.Io.Timestamp.now(io, .awake).nanoseconds - start.nanoseconds;

    try std.testing.expect(!removed);
    // Without the mutex the lookup would return immediately while the holder is
    // still sleeping. `wait_group` workers mutate the same map.
    try std.testing.expect(elapsed_ns >= 20 * std.time.ns_per_ms);

    try server.wait_group.await(io);
}

const MutexHolder = struct {
    store: *ls_kit.DocumentStore,
    io: std.Io,
    locked: std.atomic.Value(bool) = .init(false),
    finished: std.atomic.Value(bool) = .init(false),

    fn run(self: *MutexHolder) std.Io.Cancelable!void {
        defer self.finished.store(true, .release);

        try self.store.mutex.lock(self.io);
        defer self.store.mutex.unlock(self.io);

        self.locked.store(true, .release);
        try self.io.sleep(.fromMilliseconds(50), .awake);
    }
};

test "DocumentStore - deleting a handle retires it instead of freeing it" {
    const server = try context.createServer(null);
    defer server.destroy();

    const store = &server.document_store;
    const uri = "file:///nonexistent/retired.zig";
    try store.openLspSyncedDocument(uri, "pub fn main() void {}\n");

    const handle = store.getHandle(uri) orelse return error.MissingHandle;
    // What `closeDocumentHandler` does: the document is no longer synced over
    // the LSP protocol, so a watched-files deletion may now remove it.
    _ = handle.setLspSynced(false);

    try std.testing.expect(try store.refreshDocumentFromFileSystem(uri, true));
    try std.testing.expect(store.getHandle(uri) == null);

    // The handle (and its URI key) stays allocated so an in-flight
    // `wait_group` task holding `*Handle` cannot use-after-free.
    try std.testing.expectEqual(@as(usize, 1), store.retired_handles.items.len);
    try std.testing.expectEqualStrings(uri, store.retired_handles.items[0].uri);
}

test "DocumentStore - lazy load does not load build config; didOpen does" {
    if (!ls_kit.DocumentStore.supports_build_system) return error.SkipZigTest;

    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    // A real `build.zig` above a document, so the lazy-load cascade has something
    // to find. The store resolves documents through absolute paths and the test
    // cwd lives under `.zig-cache`, so derive the tmp dir's absolute path from
    // cwd (tmpDir creates `.zig-cache/tmp/<sub>` beneath it).
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const cwd = try std.process.currentPathAlloc(io, allocator);
    defer allocator.free(cwd);
    const tmp_abs = try std.fs.path.join(allocator, &.{ cwd, ".zig-cache", "tmp", &tmp.sub_path });
    defer allocator.free(tmp_abs);

    try tmp.dir.writeFile(io, .{
        .sub_path = "build.zig",
        .data =
        \\pub fn build(b: *std.Build) {}
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "a.zig",
        .data =
        \\pub const x: i32 = 1;
        \\
        ,
    });

    const a_path = try std.fs.path.join(allocator, &.{ tmp_abs, "a.zig" });
    defer allocator.free(a_path);
    const a_uri = try ls_kit.uri_util.fromPath(allocator, a_path);
    defer allocator.free(a_uri);

    // Lazy (non-synced) load of a document under a `build.zig` must not load the
    // build configuration. Drain `store.wait_group` (where the load triggers are
    // queued) repeatedly: the cascade nests (handle-load queues build-file load).
    _ = try store.getOrLoadHandle(a_uri);
    for (0..4) |_| try store.wait_group.await(io);

    // Use the store's own computed build.zig uri so the lookup matches exactly;
    // dupe it because the handle is replaced by the later didOpen.
    const build_zig_uri = blk: {
        const handle = store.getHandle(a_uri) orelse return error.MissingHandle;
        break :blk try allocator.dupe(u8, handle.closest_build_file_uri orelse return error.NoBuildZig);
    };
    defer allocator.free(build_zig_uri);
    try std.testing.expect(store.getBuildFile(build_zig_uri) == null);

    // Opening the same document (LspSync'd) loads the build configuration — even
    // though it was lazily loaded first, so the trigger must fire on the sync path.
    try store.openLspSyncedDocument(a_uri, "pub const x: i32 = 2;\n");
    for (0..4) |_| try store.wait_group.await(io);

    try std.testing.expect(store.getBuildFile(build_zig_uri) != null);
}

test "DocumentStore - synced build.zig trigger does not deadlock with a concurrency-limited group" {
    if (!ls_kit.DocumentStore.supports_build_system) return error.SkipZigTest;

    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{
        .async_limit = .nothing,
        .concurrent_limit = .nothing,
    });
    defer threaded.deinit();
    const io = threaded.io();

    const server = try context.createServerWithIo(io, null);
    defer server.destroy();
    const store = &server.document_store;
    const allocator = std.testing.allocator;

    var dir: TempDir = try .init(allocator);
    defer dir.deinit(allocator);
    const build_uri = try dir.uriFor(allocator, "build.zig");
    defer allocator.free(build_uri);

    const source = "pub fn build(b: *std.Build) void {}\n";
    try dir.writeFile("build.zig", source);

    // With concurrency and async limits at zero, `.concurrent` fails with
    // `ConcurrencyUnavailable` while `.async` runs the trigger inline. The old
    // fallback re-locked the store mutex still held by the creator and
    // deadlocked; triggering after unlocking lets the inline task take it.
    try store.openLspSyncedDocument(build_uri, source);
    try std.testing.expect(store.getBuildFile(build_uri) != null);
}

test "DocumentStore - nearest build trigger does not depend on group concurrency" {
    if (!ls_kit.DocumentStore.supports_build_system) return error.SkipZigTest;

    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{
        .async_limit = .nothing,
        .concurrent_limit = .nothing,
    });
    defer threaded.deinit();
    const io = threaded.io();

    const server = try context.createServerWithIo(io, null);
    defer server.destroy();
    const store = &server.document_store;
    const allocator = std.testing.allocator;

    var dir: TempDir = try .init(allocator);
    defer dir.deinit(allocator);
    const doc_uri = try dir.uriFor(allocator, "app.zig");
    defer allocator.free(doc_uri);

    try dir.writeFile("build.zig", "pub fn build(b: *std.Build) void {}\n");
    try dir.writeFile("app.zig", "pub const x: u8 = 1;\n");

    try store.openLspSyncedDocument(doc_uri, "pub const x: u8 = 1;\n");
    const handle = store.getHandle(doc_uri) orelse return error.MissingHandle;
    const build_uri = handle.closest_build_file_uri orelse return error.NoBuildZig;
    try std.testing.expect(store.getBuildFile(build_uri) != null);
}

test "DocumentStore - refresh replaces non-synced source, AST, and mtime in place" {
    // Dir.setTimestamps is unimplemented on Windows (std panics there), and the
    // test needs deterministic backdated mtimes to observe a refresh.
    if (builtin.target.os.tag == .windows) return error.SkipZigTest;

    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const allocator = std.testing.allocator;

    var dir: TempDir = try .init(allocator);
    defer dir.deinit(allocator);
    const uri = try dir.uriFor(allocator, "refresh.zig");
    defer allocator.free(uri);

    // Whole-second timestamps survive any filesystem truncation.
    const old_mtime: std.Io.Timestamp = .fromNanoseconds(1_600_000_000 * std.time.ns_per_s);
    const new_mtime: std.Io.Timestamp = .fromNanoseconds((1_600_000_000 + 30) * std.time.ns_per_s);
    const old_source = "pub const x: i32 = 1;\nconst lib = @import(\"lib.zig\");\n";
    const new_source =
        \\pub const x: i32 = 1;
        \\pub const y: i32 = 2;
        \\pub fn f() void {}
        \\
    ;

    try dir.writeFile("refresh.zig", old_source);
    try dir.setMtime("refresh.zig", old_mtime);

    const handle = (try store.getOrLoadHandle(uri)) orelse return error.MissingHandle;
    try std.testing.expectEqual(old_mtime.nanoseconds, handle.mtime.nanoseconds);
    try std.testing.expectEqualStrings(old_source, handle.tree.source);
    const old_node_count = handle.tree.nodes.len;

    // Populate the AST-derived caches so the refresh must clear and destroy
    // them along with the old tree (leak-checked by testing.allocator).
    _ = try handle.getDocumentScope();
    _ = try handle.getZir(null);
    try std.testing.expectEqual(@as(usize, 1), (try handle.getImportUris()).len);

    try dir.writeFile("refresh.zig", new_source);
    try dir.setMtime("refresh.zig", new_mtime);

    try std.testing.expect(try store.refreshDocumentFromFileSystem(uri, false));

    // Same handle and map entry; source, AST, and mtime are all new.
    try std.testing.expect(store.getHandle(uri).? == handle);
    try std.testing.expectEqualStrings(new_source, handle.tree.source);
    try std.testing.expect(handle.tree.nodes.len != old_node_count);
    try std.testing.expectEqual(new_mtime.nanoseconds, handle.mtime.nanoseconds);
    // Caches were reset; recomputing from the new tree works and the old
    // import list is gone.
    _ = try handle.getDocumentScope();
    try std.testing.expectEqual(@as(usize, 0), (try handle.getImportUris()).len);
}

test "DocumentStore - refresh leaves an LSP-synced buffer untouched" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const allocator = std.testing.allocator;

    var dir: TempDir = try .init(allocator);
    defer dir.deinit(allocator);
    const uri = try dir.uriFor(allocator, "synced.zig");
    defer allocator.free(uri);

    try dir.writeFile("synced.zig", "pub const disk: u8 = 1;\n");
    const buffer = "pub const client: u8 = 9;\n";
    try store.openLspSyncedDocument(uri, buffer);

    const handle = store.getHandle(uri) orelse return error.MissingHandle;
    try std.testing.expect(handle.isLspSynced());
    try std.testing.expectEqualStrings(buffer, handle.tree.source);
    const mtime_before = handle.mtime.nanoseconds;

    try dir.writeFile("synced.zig", "pub const disk: u8 = 2;\npub const other: u8 = 3;\n");

    try std.testing.expect(!try store.refreshDocumentFromFileSystem(uri, false));
    const after = store.getHandle(uri) orelse return error.MissingHandle;
    try std.testing.expect(after == handle);
    try std.testing.expect(after.isLspSynced());
    try std.testing.expectEqualStrings(buffer, after.tree.source);
    try std.testing.expectEqual(mtime_before, after.mtime.nanoseconds);

    // A watched deletion must not remove an open buffer either.
    try std.testing.expect(!try store.refreshDocumentFromFileSystem(uri, true));
    try std.testing.expect(store.getHandle(uri).? == handle);
}

test "DocumentStore - line index tracks applyContentChanges splices" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const types = ls_kit.lsp.types;

    const uri = "file:///line_index_document.zig";
    try store.openLspSyncedDocument(uri, "const a = 1;\nconst b = 2;\n");
    const handle = store.getHandle(uri) orelse return error.MissingHandle;

    const changes = [_]types.TextDocument.ContentChangeEvent{
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 10 },
                .end = .{ .line = 0, .character = 12 },
            },
            .rangeLength = 2,
            .text = "10;\nconst c = 3;",
        } },
        // Expressed in the coordinates produced by the first change.
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 2, .character = 10 },
                .end = .{ .line = 2, .character = 12 },
            },
            .rangeLength = null,
            .text = "20;",
        } },
    };
    try handle.applyContentChanges(&changes, .@"utf-8", &server.diagnostics_collection);

    const expected = "const a = 10;\nconst c = 3;\nconst b = 20;\n";
    try std.testing.expectEqualStrings(expected, handle.tree.source);

    // The maintained index must equal one built from scratch over the result.
    var fresh = try offsets.LineIndex.build(std.testing.allocator, expected);
    defer fresh.deinit(std.testing.allocator);
    try std.testing.expectEqualSlices(u32, fresh.line_starts.items, handle.line_index.line_starts.items);

    // And conversions after the edit go through the updated index.
    const start = handle.line_index.positionToIndex(handle.tree.source, .{ .line = 2, .character = 10 }, .@"utf-8");
    const end = handle.line_index.positionToIndex(handle.tree.source, .{ .line = 2, .character = 12 }, .@"utf-8");
    try std.testing.expectEqualStrings("20", handle.tree.source[start..end]);
    const line_end = std.mem.indexOfScalar(u8, handle.tree.source, '\n').?;
    try std.testing.expectEqual(
        types.Position{ .line = 0, .character = @intCast(line_end) },
        handle.line_index.indexToPosition(handle.tree.source, line_end, .@"utf-8"),
    );
}

fn expectDocumentErrorMatches(
    expected: std.zig.Ast.Error,
    actual: std.zig.Ast.Error,
) !void {
    try std.testing.expectEqual(expected.tag, actual.tag);
    try std.testing.expectEqual(expected.is_note, actual.is_note);
    try std.testing.expectEqual(expected.token_is_prev, actual.token_is_prev);
    try std.testing.expectEqual(expected.token, actual.token);
    switch (expected.tag) {
        .expected_token => try std.testing.expectEqual(expected.extra.expected_tag, actual.extra.expected_tag),
        .invalid_byte => try std.testing.expectEqual(expected.extra.offset, actual.extra.offset),
        else => {},
    }
}

/// Parses `handle.tree.source` from scratch and checks that the incrementally
/// maintained AST, tokens, extra data, errors, and line index all match,
/// regardless of whether the source parses cleanly.
fn expectDocumentMatchesFreshTree(handle: *Handle) !void {
    const allocator = std.testing.allocator;
    var fresh = try std.zig.Ast.parse(allocator, handle.tree.source, .{});
    defer fresh.deinit(allocator);

    try std.testing.expectEqualStrings(fresh.source, handle.tree.source);
    try std.testing.expectEqualSlices(
        std.zig.Token.Tag,
        fresh.tokens.items(.tag),
        handle.tree.tokens.items(.tag),
    );
    try std.testing.expectEqualSlices(
        std.zig.Ast.ByteOffset,
        fresh.tokens.items(.start),
        handle.tree.tokens.items(.start),
    );
    try std.testing.expectEqualSlices(
        std.zig.Ast.Node.Tag,
        fresh.nodes.items(.tag),
        handle.tree.nodes.items(.tag),
    );
    try std.testing.expectEqualSlices(
        std.zig.Ast.TokenIndex,
        fresh.nodes.items(.main_token),
        handle.tree.nodes.items(.main_token),
    );
    try std.testing.expectEqualSlices(u32, fresh.extra_data, handle.tree.extra_data);
    try std.testing.expectEqual(fresh.errors.len, handle.tree.errors.len);
    for (fresh.errors, handle.tree.errors, 0..) |expected, actual, i| {
        expectDocumentErrorMatches(expected, actual) catch |err| {
            std.debug.print("error {d} mismatch: fresh tag={s} token={d}, tree tag={s} token={d}\n", .{
                i,
                @tagName(expected.tag),
                expected.token,
                @tagName(actual.tag),
                actual.token,
            });
            return err;
        };
    }

    var fresh_index = try offsets.LineIndex.build(allocator, handle.tree.source);
    defer fresh_index.deinit(allocator);
    try std.testing.expectEqualSlices(u32, fresh_index.line_starts.items, handle.line_index.line_starts.items);

    // The maintained index's conversions must agree with the fresh index at
    // every line boundary.
    for (fresh_index.line_starts.items, 0..) |start, line| {
        const position = handle.line_index.indexToPosition(handle.tree.source, start, .@"utf-8");
        try std.testing.expectEqual(@as(u32, @intCast(line)), position.line);
        try std.testing.expectEqual(@as(u32, 0), position.character);
        try std.testing.expectEqual(
            @as(usize, start),
            handle.line_index.positionToIndex(handle.tree.source, position, .@"utf-8"),
        );
    }
}

/// Parses `handle.tree.source` from scratch and checks that the incrementally
/// maintained AST, tokens, extra data, errors, and line index all match.
fn expectDocumentMatchesFresh(handle: *Handle) !void {
    try expectDocumentMatchesFreshTree(handle);
    try std.testing.expectEqual(@as(usize, 0), handle.tree.errors.len);
}

test "DocumentStore - bridge merges a change strictly inside earlier inserted text" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const types = ls_kit.lsp.types;

    const uri = "file:///bridge_inside_insert.zig";
    try store.openLspSyncedDocument(uri, "const x = 1;\n");
    const handle = store.getHandle(uri) orelse return error.MissingHandle;

    const changes = [_]types.TextDocument.ContentChangeEvent{
        // Insert "foo" before '1'.
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 10 },
                .end = .{ .line = 0, .character = 10 },
            },
            .rangeLength = null,
            .text = "foo",
        } },
        // Replace an interior character of "foo".
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 11 },
                .end = .{ .line = 0, .character = 12 },
            },
            .rangeLength = 1,
            .text = "OO",
        } },
        // Insert between the two replacement characters: still inside the
        // merged edit's inserted span.
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 12 },
                .end = .{ .line = 0, .character = 12 },
            },
            .rangeLength = null,
            .text = "Z",
        } },
    };
    try handle.applyContentChanges(&changes, .@"utf-8", &server.diagnostics_collection);

    try std.testing.expectEqualStrings("const x = fOZOo1;\n", handle.tree.source);
    try expectDocumentMatchesFresh(handle);
}

test "DocumentStore - bridge merges a range spanning an earlier edit" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const types = ls_kit.lsp.types;

    const uri = "file:///bridge_span_edit.zig";
    try store.openLspSyncedDocument(uri, "const abc = 1;\n");
    const handle = store.getHandle(uri) orelse return error.MissingHandle;

    const changes = [_]types.TextDocument.ContentChangeEvent{
        // "bc" -> "B", shrinking the line by one.
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 7 },
                .end = .{ .line = 0, .character = 9 },
            },
            .rangeLength = 2,
            .text = "B",
        } },
        // Replace "B = 1" in the post-first-change state: spans the earlier
        // edit and its unchanged surroundings.
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 7 },
                .end = .{ .line = 0, .character = 12 },
            },
            .rangeLength = 5,
            .text = "Z",
        } },
    };
    try handle.applyContentChanges(&changes, .@"utf-8", &server.diagnostics_collection);

    try std.testing.expectEqualStrings("const aZ;\n", handle.tree.source);
    try expectDocumentMatchesFresh(handle);
}

test "DocumentStore - bridge keeps out-of-order edits in original-frame order" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const types = ls_kit.lsp.types;

    const uri = "file:///bridge_out_of_order.zig";
    try store.openLspSyncedDocument(uri, "const a = 1;\nconst b = 2;\n");
    const handle = store.getHandle(uri) orelse return error.MissingHandle;

    const changes = [_]types.TextDocument.ContentChangeEvent{
        // Later line first, growing by three bytes.
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 1, .character = 10 },
                .end = .{ .line = 1, .character = 11 },
            },
            .rangeLength = 1,
            .text = "2222",
        } },
        // Earlier line second, growing by one byte.
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 10 },
                .end = .{ .line = 0, .character = 11 },
            },
            .rangeLength = 1,
            .text = "11",
        } },
    };
    try handle.applyContentChanges(&changes, .@"utf-8", &server.diagnostics_collection);

    try std.testing.expectEqualStrings("const a = 11;\nconst b = 2222;\n", handle.tree.source);
    try expectDocumentMatchesFresh(handle);
}

test "DocumentStore - bridge merges a change spanning two earlier edits" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const types = ls_kit.lsp.types;

    const uri = "file:///bridge_span_two.zig";
    try store.openLspSyncedDocument(uri, "const a = 1;\nconst b = 2;\n");
    const handle = store.getHandle(uri) orelse return error.MissingHandle;

    const changes = [_]types.TextDocument.ContentChangeEvent{
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 10 },
                .end = .{ .line = 0, .character = 11 },
            },
            .rangeLength = 1,
            .text = "10",
        } },
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 1, .character = 10 },
                .end = .{ .line = 1, .character = 11 },
            },
            .rangeLength = 1,
            .text = "20",
        } },
        // Covers both earlier edits and the unchanged text between them.
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 10 },
                .end = .{ .line = 1, .character = 12 },
            },
            .rangeLength = null,
            .text = "Q",
        } },
    };
    try handle.applyContentChanges(&changes, .@"utf-8", &server.diagnostics_collection);

    try std.testing.expectEqualStrings("const a = Q;\n", handle.tree.source);
    try expectDocumentMatchesFresh(handle);
}

test "DocumentStore - bridge handles whole-document and whole-range changes" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const types = ls_kit.lsp.types;

    const uri = "file:///bridge_whole_document.zig";
    try store.openLspSyncedDocument(uri, "const a = 1;\n");
    const handle = store.getHandle(uri) orelse return error.MissingHandle;

    // A trailing whole-document change makes the earlier change irrelevant.
    const whole_changes = [_]types.TextDocument.ContentChangeEvent{
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 10 },
                .end = .{ .line = 0, .character = 11 },
            },
            .rangeLength = 1,
            .text = "2",
        } },
        .{ .text_document_content_change_whole_document = .{
            .text = "const b = 3;\n",
        } },
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 10 },
                .end = .{ .line = 0, .character = 11 },
            },
            .rangeLength = 1,
            .text = "33",
        } },
    };
    try handle.applyContentChanges(&whole_changes, .@"utf-8", &server.diagnostics_collection);
    try std.testing.expectEqualStrings("const b = 33;\n", handle.tree.source);
    try expectDocumentMatchesFresh(handle);

    // A partial range covering the whole buffer acts as a whole replacement.
    const partial_whole_changes = [_]types.TextDocument.ContentChangeEvent{
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 0 },
                .end = .{ .line = 1, .character = 0 },
            },
            .rangeLength = null,
            .text = "const d = 5;\n",
        } },
        .{ .text_document_content_change_partial = .{
            .range = .{
                .start = .{ .line = 0, .character = 10 },
                .end = .{ .line = 0, .character = 11 },
            },
            .rangeLength = 1,
            .text = "55",
        } },
    };
    try handle.applyContentChanges(&partial_whole_changes, .@"utf-8", &server.diagnostics_collection);
    try std.testing.expectEqualStrings("const d = 55;\n", handle.tree.source);
    try expectDocumentMatchesFresh(handle);
}

const BridgeFuzzSpan = struct {
    lo: usize,
    hi: usize,
};

fn bridgeFuzzPosition(source: []const u8, offset: usize) ls_kit.lsp.types.Position {
    var line: u32 = 0;
    var line_start: usize = 0;
    for (source[0..offset], 0..) |c, i| {
        if (c == '\n') {
            line += 1;
            line_start = i + 1;
        }
    }
    return .{ .line = line, .character = @intCast(offset - line_start) };
}

fn bridgeFuzzText(rand: std.Random, buf: []u8) []const u8 {
    const alphabet = "abcXYZ0123 \n\r\t;=(){}.,\"'_";
    const len = rand.uintLessThan(usize, buf.len + 1);
    for (buf[0..len]) |*c| c.* = alphabet[rand.uintLessThan(usize, alphabet.len)];
    return buf[0..len];
}

fn bridgeFuzzSpan(rand: std.Random, source: []const u8, prev_insert: ?BridgeFuzzSpan) BridgeFuzzSpan {
    const len = source.len;
    if (prev_insert) |span| {
        if (span.hi > span.lo and rand.uintLessThan(u8, 4) == 0) {
            const a = span.lo + rand.uintLessThan(usize, span.hi - span.lo + 1);
            const b = span.lo + rand.uintLessThan(usize, span.hi - span.lo + 1);
            return .{ .lo = @min(a, b), .hi = @max(a, b) };
        }
    }
    var lo = rand.uintLessThan(usize, len + 1);
    var hi = rand.uintLessThan(usize, len + 1);
    if (rand.uintLessThan(u8, 4) == 0) hi = @min(len, lo + rand.uintLessThan(usize, 5));
    if (rand.uintLessThan(u8, 8) == 0) lo = 0;
    if (rand.uintLessThan(u8, 8) == 0) hi = len;
    if (lo > hi) std.mem.swap(usize, &lo, &hi);
    if (rand.uintLessThan(u8, 5) == 0 and len > 0) {
        // Snap to line boundaries to exercise multi-line spans.
        while (lo > 0 and source[lo - 1] != '\n') lo -= 1;
        while (hi < len and source[hi] != '\n') hi += 1;
        if (hi < len and rand.uintLessThan(u8, 2) == 0) hi += 1;
    }
    return .{ .lo = lo, .hi = hi };
}

test "DocumentStore - bridge differential fuzz matches fresh document and line index" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const types = ls_kit.lsp.types;
    const allocator = std.testing.allocator;

    const initial = "const a = 1;\nconst b = 2;\n// comment\nfn foo(x: u32) u32 {\n    return x + 1;\n}\n";
    const uri = "file:///bridge_fuzz.zig";
    try store.openLspSyncedDocument(uri, initial);
    const handle = store.getHandle(uri) orelse return error.MissingHandle;

    var shadow: std.ArrayList(u8) = .empty;
    defer shadow.deinit(allocator);
    try shadow.appendSlice(allocator, initial);

    var prng = std.Random.DefaultPrng.init(0x51d6e0b8f2a4c791);
    const rand = prng.random();

    const max_changes = 8;
    const max_text = 24;
    for (0..150) |_| {
        var changes: [max_changes]types.TextDocument.ContentChangeEvent = undefined;
        var texts: [max_changes][max_text]u8 = undefined;
        const batch_len = 1 + rand.uintLessThan(usize, max_changes);
        var prev_insert: ?BridgeFuzzSpan = null;

        for (0..batch_len) |ci| {
            const text = bridgeFuzzText(rand, &texts[ci]);
            // Bound document growth: a batch on a grown buffer starts with a
            // partial-range replacement covering the whole buffer.
            const shrink = shadow.items.len > 512 and ci == 0;
            const whole_document = !shrink and rand.uintLessThan(u8, 24) == 0;
            const whole_range = shrink or (!whole_document and rand.uintLessThan(u8, 24) == 0);
            if (whole_document) {
                changes[ci] = .{ .text_document_content_change_whole_document = .{
                    .text = text,
                } };
                shadow.clearRetainingCapacity();
                try shadow.appendSlice(allocator, text);
                prev_insert = if (text.len > 0) .{ .lo = 0, .hi = text.len } else null;
                continue;
            }

            const span: BridgeFuzzSpan = if (whole_range)
                .{ .lo = 0, .hi = shadow.items.len }
            else
                bridgeFuzzSpan(rand, shadow.items, prev_insert);
            changes[ci] = .{ .text_document_content_change_partial = .{
                .range = .{
                    .start = bridgeFuzzPosition(shadow.items, span.lo),
                    .end = bridgeFuzzPosition(shadow.items, span.hi),
                },
                .rangeLength = null,
                .text = text,
            } };
            try shadow.replaceRange(allocator, span.lo, span.hi - span.lo, text);
            prev_insert = if (text.len > 0) .{ .lo = span.lo, .hi = span.lo + text.len } else null;
        }

        try handle.applyContentChanges(changes[0..batch_len], .@"utf-8", &server.diagnostics_collection);
        try std.testing.expectEqualStrings(shadow.items, handle.tree.source);
        try expectDocumentMatchesFreshTree(handle);
    }
}

test "DocumentStore - refresh never creates a handle for an absent or removed file" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const allocator = std.testing.allocator;

    var dir: TempDir = try .init(allocator);
    defer dir.deinit(allocator);
    const uri = try dir.uriFor(allocator, "removed.zig");
    defer allocator.free(uri);
    const unloaded_uri = try dir.uriFor(allocator, "unloaded.zig");
    defer allocator.free(unloaded_uri);

    try dir.writeFile("removed.zig", "pub const x: u8 = 1;\n");
    try dir.writeFile("unloaded.zig", "pub const y: u8 = 2;\n");

    _ = (try store.getOrLoadHandle(uri)) orelse return error.MissingHandle;
    try std.testing.expect(try store.refreshDocumentFromFileSystem(uri, true));
    try std.testing.expect(store.getHandle(uri) == null);

    // The file still exists on disk, but watcher refresh must not recreate it.
    try std.testing.expect(!try store.refreshDocumentFromFileSystem(uri, false));
    try std.testing.expect(store.getHandle(uri) == null);

    // A file that was never loaded is also left alone.
    try std.testing.expect(!try store.refreshDocumentFromFileSystem(unloaded_uri, false));
    try std.testing.expect(store.getHandle(unloaded_uri) == null);
    try std.testing.expectEqual(@as(usize, 0), store.loads.count());
}

fn loadHandleTask(store: *DocumentStore, uri: []const u8) error{ Canceled, OutOfMemory }!?*Handle {
    return store.getOrLoadHandle(uri);
}

test "DocumentStore - concurrent lazy loads converge on one handle and one parse" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var dir: TempDir = try .init(allocator);
    defer dir.deinit(allocator);
    const uri = try dir.uriFor(allocator, "concurrent.zig");
    defer allocator.free(uri);
    try dir.writeFile("concurrent.zig", "pub const x: u8 = 1;\n");

    var load_started: std.Io.Event = .unset;
    var load_gate: std.Io.Event = .unset;
    var waiter_joined: std.Io.Event = .unset;
    store.test_hooks.load_started = &load_started;
    store.test_hooks.load_gate = &load_gate;
    store.test_hooks.waiter_joined = &waiter_joined;

    var owner_future = io.concurrent(loadHandleTask, .{ store, uri }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer if (owner_future.cancel(io)) |_| {} else |_| {};
    try load_started.wait(io);

    var waiter_future = io.concurrent(loadHandleTask, .{ store, uri }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer if (waiter_future.cancel(io)) |_| {} else |_| {};
    try waiter_joined.wait(io);

    // The waiter joined instead of starting a second read/parse.
    try std.testing.expectEqual(@as(usize, 0), store.test_hooks.parse_count.load(.acquire));

    load_gate.set(io);

    const owner_handle = (try owner_future.await(io)) orelse return error.MissingHandle;
    const waiter_handle = (try waiter_future.await(io)) orelse return error.MissingHandle;

    try std.testing.expect(owner_handle == waiter_handle);
    try std.testing.expect(store.getHandle(uri).? == owner_handle);
    try std.testing.expectEqual(@as(usize, 1), store.test_hooks.parse_count.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), store.loads.count());
}

test "DocumentStore - cancelled load wakes its waiter and lets it retry" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var dir: TempDir = try .init(allocator);
    defer dir.deinit(allocator);
    const uri = try dir.uriFor(allocator, "cancel_owner.zig");
    defer allocator.free(uri);
    try dir.writeFile("cancel_owner.zig", "pub const x: u8 = 7;\n");

    var load_started: std.Io.Event = .unset;
    var load_gate: std.Io.Event = .unset;
    var waiter_joined: std.Io.Event = .unset;
    store.test_hooks.load_started = &load_started;
    store.test_hooks.load_gate = &load_gate;
    store.test_hooks.waiter_joined = &waiter_joined;

    var owner_future = io.concurrent(loadHandleTask, .{ store, uri }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer if (owner_future.cancel(io)) |_| {} else |_| {};
    try load_started.wait(io);

    var waiter_future = io.concurrent(loadHandleTask, .{ store, uri }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer if (waiter_future.cancel(io)) |_| {} else |_| {};
    try waiter_joined.wait(io);

    // Cancel the owner while it is still blocked before reading. Its cleanup
    // defer must remove the in-flight entry and wake the waiter, which then
    // retries as the new owner and completes the load.
    const owner_result = owner_future.cancel(io);
    try std.testing.expectError(error.Canceled, owner_result);

    const waiter_handle = (try waiter_future.await(io)) orelse return error.MissingHandle;
    try std.testing.expect(store.getHandle(uri).? == waiter_handle);
    try std.testing.expectEqual(@as(usize, 1), store.test_hooks.parse_count.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), store.loads.count());
}

test "DocumentStore - failed load wakes its waiter instead of stranding it" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const io = std.testing.io;

    // No filesystem path, so the read fails and returns null without logging a
    // read error (which the test runner counts as a failure).
    const uri = "untitled:missing.zig";

    var load_started: std.Io.Event = .unset;
    var load_gate: std.Io.Event = .unset;
    var waiter_joined: std.Io.Event = .unset;
    store.test_hooks.load_started = &load_started;
    store.test_hooks.load_gate = &load_gate;
    store.test_hooks.waiter_joined = &waiter_joined;

    var owner_future = io.concurrent(loadHandleTask, .{ store, uri }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer if (owner_future.cancel(io)) |_| {} else |_| {};
    try load_started.wait(io);

    var waiter_future = io.concurrent(loadHandleTask, .{ store, uri }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer if (waiter_future.cancel(io)) |_| {} else |_| {};
    try waiter_joined.wait(io);

    load_gate.set(io);

    try std.testing.expect((try owner_future.await(io)) == null);
    // The waiter observes the failed load's completion, retries once, and
    // returns null rather than waiting forever on a dead cell.
    try std.testing.expect((try waiter_future.await(io)) == null);
    try std.testing.expect(store.getHandle(uri) == null);
    try std.testing.expectEqual(@as(usize, 0), store.loads.count());
    try std.testing.expectEqual(@as(usize, 0), store.test_hooks.parse_count.load(.acquire));
}

test "DocumentStore - didOpen during a lazy load wins for owner and waiters" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var dir: TempDir = try .init(allocator);
    defer dir.deinit(allocator);
    const uri = try dir.uriFor(allocator, "did_open_race.zig");
    defer allocator.free(uri);
    try dir.writeFile("did_open_race.zig", "pub const disk: u8 = 1;\n");

    var load_started: std.Io.Event = .unset;
    var load_gate: std.Io.Event = .unset;
    var waiter_joined: std.Io.Event = .unset;
    store.test_hooks.load_started = &load_started;
    store.test_hooks.load_gate = &load_gate;
    store.test_hooks.waiter_joined = &waiter_joined;

    var owner_future = io.concurrent(loadHandleTask, .{ store, uri }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer if (owner_future.cancel(io)) |_| {} else |_| {};
    try load_started.wait(io);

    var waiter_future = io.concurrent(loadHandleTask, .{ store, uri }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer if (waiter_future.cancel(io)) |_| {} else |_| {};
    try waiter_joined.wait(io);

    // The client opens the document while the lazy load is paused before
    // reading. The client buffer is the handle from then on.
    const buffer = "pub const client: u8 = 2;\n";
    try store.openLspSyncedDocument(uri, buffer);
    const opened_handle = store.getHandle(uri) orelse return error.MissingHandle;
    try std.testing.expect(opened_handle.isLspSynced());
    try std.testing.expectEqualStrings(buffer, opened_handle.tree.source);

    load_gate.set(io);

    const owner_handle = (try owner_future.await(io)) orelse return error.MissingHandle;
    const waiter_handle = (try waiter_future.await(io)) orelse return error.MissingHandle;
    // The lazy load lost to didOpen: it must not replace or duplicate the
    // synced handle, and both callers receive it.
    try std.testing.expect(owner_handle == opened_handle);
    try std.testing.expect(waiter_handle == opened_handle);
    try std.testing.expect(store.getHandle(uri).? == opened_handle);
    try std.testing.expectEqual(@as(usize, 1), store.handles.count());
    try std.testing.expect(opened_handle.isLspSynced());
    try std.testing.expectEqualStrings(buffer, opened_handle.tree.source);
    try std.testing.expectEqual(@as(usize, 0), store.loads.count());
}

fn getZirTask(doc: *Handle) error{ Canceled, OutOfMemory }!std.zig.Zir {
    return doc.getZir(null);
}

fn getZirCancelTask(doc: *Handle, token: *const ls_kit.cancel.Token) error{ Canceled, OutOfMemory }!std.zig.Zir {
    return doc.getZir(token);
}

test "ZigDoc - cancelled getZir waiter returns Canceled while creator publishes" {
    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var dir: TempDir = try .init(allocator);
    defer dir.deinit(allocator);
    const uri = try dir.uriFor(allocator, "lazy_bail.zig");
    defer allocator.free(uri);
    try dir.writeFile("lazy_bail.zig",
        \\pub const x: u8 = 1 + 2;
        \\pub const y: u8 = x * 3;
        \\
    );

    const handle = (try store.getOrLoadHandle(uri)) orelse return error.MissingHandle;
    var create_started: std.Io.Event = .unset;
    var create_gate: std.Io.Event = .unset;
    handle.test_hooks.create_started = &create_started;
    handle.test_hooks.create_gate = &create_gate;

    // The creator enters AstCheck and is held at the gate, before publishing.
    var creator = io.concurrent(getZirTask, .{handle}) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer if (creator.cancel(io)) |_| {} else |_| {};
    try create_started.wait(io);

    var token: ls_kit.cancel.Token = .{ .id = .{ .number = 700 }, .method = "test/getZir" };
    var waiter = io.concurrent(getZirCancelTask, .{ handle, &token }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer if (waiter.cancel(io)) |_| {} else |_| {};

    token.cancelled.store(true, .release);
    // Let the creator finish regardless: the cancelled waiter must still get
    // Canceled (it checks the token before the data), never the published Zir.
    create_gate.set(io);

    try std.testing.expectError(error.Canceled, waiter.await(io));

    // The creator is unaffected and publishes a non-empty result ...
    const zir = try creator.await(io);
    try std.testing.expect(zir.instructions.len > 0);
    // ... which subsequent callers get from the cache.
    const zir2 = try handle.getZir(null);
    try std.testing.expectEqual(zir.instructions.len, zir2.instructions.len);
}

fn loadBuildFileTask(store: *DocumentStore, uri: []const u8) error{ Canceled, OutOfMemory }!*ls_kit.BldDoc {
    return store.getOrLoadBuildFile(uri);
}

test "DocumentStore - concurrent first build-file loads return one BldDoc and one map entry" {
    if (!ls_kit.DocumentStore.supports_build_system) return error.SkipZigTest;

    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var dir: TempDir = try .init(allocator);
    defer dir.deinit(allocator);
    const build_uri = try dir.uriFor(allocator, "build.zig");
    defer allocator.free(build_uri);
    try dir.writeFile("build.zig", "pub fn build(b: *std.Build) void {}\n");

    var constructed: std.Io.Event = .unset;
    var gate: std.Io.Event = .unset;
    store.test_hooks.build_constructed = &constructed;
    store.test_hooks.build_construct_gate = &gate;

    var first_future = io.concurrent(loadBuildFileTask, .{ store, build_uri }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer if (first_future.cancel(io)) |_| {} else |_| {};
    try constructed.wait(io);
    store.test_hooks.build_constructed = null;

    // The first loader built its BldDoc and is paused before inserting it;
    // the store mutex is not held across construction or options parsing.
    try std.testing.expect(store.mutex.tryLock());
    store.mutex.unlock(io);

    var second_future = io.concurrent(loadBuildFileTask, .{ store, build_uri }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer if (second_future.cancel(io)) |_| {} else |_| {};
    const second = try second_future.await(io);

    // Releasing the first loader makes it find the inserted entry, discard
    // its own build file, and return the winner.
    gate.set(io);
    const first = try first_future.await(io);

    try std.testing.expect(first == second);
    try std.testing.expect(store.getBuildFile(build_uri).? == second);
    try std.testing.expectEqual(@as(usize, 1), store.build_files.count());
}

test "DocumentStore - failed build options still load a usable BldDoc and queue the config load" {
    if (!ls_kit.DocumentStore.supports_build_system) return error.SkipZigTest;

    const server = try context.createServer(null);
    defer server.destroy();
    const store = &server.document_store;
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var dir: TempDir = try .init(allocator);
    defer dir.deinit(allocator);
    const build_uri = try dir.uriFor(allocator, "build.zig");
    defer allocator.free(build_uri);
    try dir.writeFile("build.zig", "pub fn build(b: *std.Build) void {}\n");
    // Malformed options must not prevent the BldDoc or its config load.
    try dir.writeFile("zls.build.json", "{");

    store.settings.bss_check = .success;
    store.test_hooks.config_worker_stop = true;

    const build_file = try store.getOrLoadBuildFile(build_uri);
    try std.testing.expectEqualStrings(build_uri, build_file.flat_uri);
    try std.testing.expect(build_file.options == null);
    try std.testing.expect(store.getBuildFile(build_uri).? == build_file);

    // The failed options load still queued exactly one configuration load:
    // drain the worker group and observe the worker entry.
    try store.wait_group.await(io);
    try std.testing.expectEqual(@as(usize, 1), store.test_hooks.config_worker_starts.load(.acquire));
}
