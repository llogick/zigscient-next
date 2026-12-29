//! In-flight request cancellation.
//!
//! `$/cancelRequest` is applied at receipt by the reader lane, exactly once, in
//! receive order, and the notification is consumed there — it is never
//! enqueued or dispatched. The table is the only shared cancel state: `Server`
//! owns one instance, the lane writes it, the loop and workers read it and
//! remove entries. No futures, no reaper, no second thread — the JSON-RPC id is
//! the only stable handle and one atomic bit is all the signal needed.
//!
//! The apply is single-shot on purpose: the id-only `CancelParams` is only
//! unambiguous at the instant the cancel is read, before a later request can
//! reuse the id of a request that was already answered (ABA). Re-applying the
//! cancel by id later would target whichever request owns the id then.
//!
//! Lifetime: the table owns each token, including a table-allocator copy of a
//! string id. `remove` frees the token and that copy; the message arena owns
//! nothing the table references, so removal is not ordered against arena
//! teardown. The removal sites are `processMessageReportError`'s defer
//! (dispatched concurrent requests), `disposeInbound` (cancelled-at-receipt
//! skip, reject, discarded backlog and teardown queue drain), and the lane's
//! enqueue-failure `errdefer`.
//!
//! Rule: only read-only requests may be registered. Every `.concurrent`
//! request is currently read-only (`rename`/`willSaveWaitUntil` return edits;
//! the client applies them), so discarding a cancelled result is safe.
//! Registering a mutating request later would break that.

const std = @import("std");

const ls_kit = @import("ls-kit");

const lsp = ls_kit.lsp;
const types = lsp.types;

const Server = @import("Server.zig");

const ID = types.ID;

pub const Token = struct {
    /// Table-owned: a `.string` id is a table-allocator copy, freed by
    /// `Table.remove`; a `.number` id is stored by value.
    id: ID,
    /// A comptime string literal from the registry; logging and table dumps
    /// only.
    method: []const u8,
    /// The only signal. Set by the lane at receipt, exactly once (the
    /// notification is consumed there); read by the loop before dispatch and
    /// by the worker after the handler, before the response write.
    cancelled: std.atomic.Value(bool) = .init(false),

    pub fn isCancelled(self: *const Token) bool {
        return self.cancelled.load(.acquire);
    }
};

/// Hash and equality over the tag and the payload. `ID.eql` compares tags
/// first, so a numeric and a string id never collide even when their bytes
/// match.
pub const IdContext = struct {
    pub fn hash(self: IdContext, id: ID) u64 {
        _ = self;
        var hasher = std.hash.Wyhash.init(0);
        std.hash.autoHash(&hasher, std.meta.activeTag(id));
        switch (id) {
            .number => |n| std.hash.autoHash(&hasher, n),
            .string => |s| hasher.update(s),
        }
        return hasher.final();
    }

    pub fn eql(self: IdContext, a: ID, b: ID) bool {
        _ = self;
        return a.eql(b);
    }
};

pub const Table = struct {
    io: std.Io,
    /// Backs the map, every token, and each token's string-id copy.
    allocator: std.mem.Allocator,
    /// `lockUncancelable` only; every critical section is tiny and log-free
    /// (the reader blocks on it).
    mutex: std.Io.Mutex = .init,
    map: std.hash_map.Custom(ID, *Token, IdContext, 80) = .empty,

    pub fn init(io: std.Io, allocator: std.mem.Allocator) Table {
        return .{ .io = io, .allocator = allocator };
    }

    pub fn deinit(self: *Table) void {
        self.map.deinit(self.allocator);
        self.* = undefined;
    }

    /// Allocates the token (and, for a string id, a copy of the id) from the
    /// table allocator and inserts it under the mutex. On a duplicate id the
    /// slot is overwritten and its key is re-pointed at the new token's id
    /// copy, so removing the superseded token cannot dangle the live key.
    /// Returns `null` on OOM: registration degrades — that one request runs
    /// un-cancellable — and must never fail the request.
    pub fn register(self: *Table, id: ID, method: []const u8) ?*Token {
        const token = self.allocator.create(Token) catch return null;
        const owned_id: ID = switch (id) {
            .number => |n| .{ .number = n },
            .string => |s| .{ .string = self.allocator.dupe(u8, s) catch {
                self.allocator.destroy(token);
                return null;
            } },
        };
        token.* = .{ .id = owned_id, .method = method };

        const inserted = blk: {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            const gop = self.map.getOrPut(self.allocator, owned_id) catch break :blk false;
            if (gop.found_existing) gop.key_ptr.* = owned_id;
            gop.value_ptr.* = token;
            break :blk true;
        };
        if (!inserted) {
            self.freeToken(token);
            return null;
        }
        return token;
    }

    fn freeToken(self: *Table, token: *Token) void {
        switch (token.id) {
            .string => |s| self.allocator.free(s),
            .number => {},
        }
        self.allocator.destroy(token);
    }

    /// Applies a cancel: look up and store under the same lock section. Do
    /// not look up, unlock, then store: the owner may free the token in
    /// between. Cancelling an unknown or finished id is a no-op.
    pub fn cancel(self: *Table, id: ID) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        // `getPtr` yields a pointer to the slot; the entry may be absent.
        if (self.map.getPtr(id)) |slot| slot.*.cancelled.store(true, .release);
    }

    /// Removes the entry only if the stored pointer is `token`: defends
    /// against id reuse overwriting the slot (a stale owner must not delete
    /// someone else's entry). Frees the token and its string-id copy in every
    /// case, including a superseded registration whose slot was overwritten.
    pub fn remove(self: *Table, token: *Token) void {
        {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            if (self.map.getPtr(token.id)) |slot| {
                if (slot.* == token) _ = self.map.remove(token.id);
            }
        }
        self.freeToken(token);
    }

    /// For the teardown assertion in `Server.destroy`.
    pub fn count(self: *Table) usize {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.map.count();
    }
};

/// `$/cancelRequest`: the reader lane applies the cancel at receipt and
/// consumes the notification, so this handler is never dispatched in
/// production. The registry entry stays so malformed params still fail the
/// lane's typed parse; the handler is a no-op because a delayed re-apply by id
/// could cancel a later request that reused the id (ABA).
pub fn cancelRequestHandler(_: *Server, _: std.mem.Allocator, _: types.CancelParams) Server.Error!void {}

test "table - register, cancel, remove" {
    var table = Table.init(std.testing.io, std.testing.allocator);
    defer table.deinit();

    const id: ID = .{ .number = 7 };
    const token = table.register(id, "textDocument/hover").?;
    try std.testing.expectEqual(@as(usize, 1), table.count());
    try std.testing.expect(!token.isCancelled());

    table.cancel(.{ .number = 8 }); // unknown id: a no-op
    try std.testing.expect(!token.isCancelled());

    table.cancel(id);
    try std.testing.expect(token.isCancelled());

    table.remove(token);
    try std.testing.expectEqual(@as(usize, 0), table.count());
}

test "table - duplicate id overwrites; a stale remove is a no-op" {
    var table = Table.init(std.testing.io, std.testing.allocator);
    defer table.deinit();

    const id: ID = .{ .string = "reuse" };
    const first = table.register(id, "textDocument/hover").?;
    const second = table.register(id, "textDocument/hover").?;
    try std.testing.expect(first != second);
    try std.testing.expectEqual(@as(usize, 1), table.count());

    table.cancel(id);
    try std.testing.expect(!first.isCancelled());
    try std.testing.expect(second.isCancelled());

    // Id reuse (ABA): the stale owner must not delete the live slot; it frees
    // only its own token and id copy.
    table.remove(first);
    try std.testing.expectEqual(@as(usize, 1), table.count());

    // The live slot still finds its token through its own id copy.
    table.remove(second);
    try std.testing.expectEqual(@as(usize, 0), table.count());
}

test "handler - a delayed cancel notification does not target a reused id" {
    // The lane resolves a cancel once, at receipt, and never dispatches the
    // notification. Re-applying it later by id would cancel a new request that
    // reused the id of the completed one (ABA).
    var server: Server = undefined;
    server.cancel_table = Table.init(std.testing.io, std.testing.allocator);
    defer server.cancel_table.deinit();

    const id: ID = .{ .number = 42 };
    const first = server.cancel_table.register(id, "textDocument/hover").?;
    server.cancel_table.cancel(id);
    try std.testing.expect(first.isCancelled());
    server.cancel_table.remove(first);

    const reused = server.cancel_table.register(id, "textDocument/definition").?;
    try cancelRequestHandler(&server, std.testing.allocator, .{ .id = id });
    try std.testing.expect(!reused.isCancelled());
    server.cancel_table.remove(reused);
}

test "table - numeric and string ids do not collide" {
    var table = Table.init(std.testing.io, std.testing.allocator);
    defer table.deinit();

    const number: ID = .{ .number = 3 };
    const string: ID = .{ .string = "3" };
    const number_token = table.register(number, "textDocument/hover").?;
    const string_token = table.register(string, "textDocument/hover").?;
    try std.testing.expectEqual(@as(usize, 2), table.count());

    table.cancel(number);
    try std.testing.expect(number_token.isCancelled());
    try std.testing.expect(!string_token.isCancelled());

    table.remove(number_token);
    table.remove(string_token);
    try std.testing.expectEqual(@as(usize, 0), table.count());
}

test "table - register degrades to null on OOM" {
    var table = Table.init(std.testing.io, std.testing.failing_allocator);
    defer table.deinit();

    // One request runs un-cancellable; the table stays usable and empty.
    try std.testing.expectEqual(@as(?*Token, null), table.register(.{ .number = 1 }, "m"));
    try std.testing.expectEqual(@as(usize, 0), table.count());
}

test "table - token owns a copy of a string id past its source arena" {
    var table = Table.init(std.testing.io, std.testing.allocator);
    defer table.deinit();

    const token = blk: {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const id: ID = .{ .string = "owned-id" };
        break :blk table.register(id, "textDocument/hover").?;
    };

    try std.testing.expectEqualStrings("owned-id", token.id.string);
    table.cancel(.{ .string = "owned-id" });
    try std.testing.expect(token.isCancelled());
    table.remove(token);
    try std.testing.expectEqual(@as(usize, 0), table.count());
}
