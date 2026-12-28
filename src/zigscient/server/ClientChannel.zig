//! Gated client writes: the one chokepoint every component's client-bound
//! traffic goes through.
//!
//! The channel owns only write state that is safe to touch from any lane: the
//! transport, the shutdown gate (atomic), the io, and the allocator. Server
//! lifecycle policy — `showMessage`'s pending queue, log mirroring,
//! status-dependent behavior — lives in `Server.zig` and must not move
//! here: the gate is safe for worker lanes to read *because* it is atomic,
//! while `Server.status` is loop-thread confined.
//!
//! Every send is one frame: stringified with null optional fields omitted and
//! written uncancelable, because a cancellation mid-write would truncate the
//! JSON-RPC frame and desync the stream. Announcements (notifications and
//! server→client requests) are dropped — logged at debug level so the drop
//! stays diagnosable — once the owning server has handled `shutdown`.
//! Responses are never dropped: the client is owed the answer to its own
//! `shutdown` request, and a request that arrives too late must be answered
//! with `InvalidRequest` (LSP §shutdown).
//!
//! A failed frame write may leave the stream mid-frame, so the channel marks
//! itself dead (monotonic): later sends — responses and the log mirror
//! included — skip serialization and the transport lock without logging,
//! after the first failure is logged once.

const std = @import("std");
const lsp = @import("lsp");

const hooks_mod = @import("../hooks.zig");

const log = std.log.scoped(.ls_transport);

const ClientChannel = @This();

transport: ?*lsp.Transport = null,
/// Non-null when the channel belongs to a server: the server sets the pointee
/// once it has handled `shutdown`, after which nothing more may be announced
/// to the client (see `Server.clientWritesClosed`). Null in standalone uses
/// (tests), which never close their writes.
gate: ?*const std.atomic.Value(bool) = null,
/// Set once when a frame write fails. A failed write may leave the stream
/// mid-frame, so nothing more can be sent (responses included). Monotonic
/// false→true; atomic because every lane writes and reads it. Separate from
/// `gate`, which is shutdown policy and still allows responses.
writes_dead: std.atomic.Value(bool) = .init(false),
/// Test observation seam; see `hooks.zig`.
test_hooks: TestHooks = .{},
io: std.Io,
allocator: std.mem.Allocator,

/// Comptime-gated test hooks. When `on_write_error` is installed, the first
/// write failure is reported there instead of through `std.log`, so tests can
/// assert log-once without emitting an `.err` log (the test runner fails any
/// run that logs at `.err`). The dead transition and its decision are
/// unchanged.
pub const TestHooks = if (hooks_mod.enabled) struct {
    on_write_error: ?*const fn (ctx: *anyopaque, err: lsp.Transport.WriteError) void = null,
    on_write_error_ctx: ?*anyopaque = null,
} else struct {};

/// Sends a server→client request. An announcement: gated like `notify`. Write
/// failures are logged by the channel; only OOM propagates.
pub fn request(
    self: *ClientChannel,
    id: lsp.JsonRPCMessage.ID,
    method: []const u8,
    params: anytype,
) error{OutOfMemory}!void {
    const message = lsp.TypedJsonRPCRequest(@TypeOf(params)){
        .id = id,
        .method = method,
        .params = params,
    };
    try self.send(method, message);
}

/// Sends a notification. An announcement: gated. Write failures are logged by
/// the channel; only OOM propagates.
pub fn notify(self: *ClientChannel, method: []const u8, params: anytype) error{OutOfMemory}!void {
    const message = lsp.TypedJsonRPCNotification(@TypeOf(params)){
        .method = method,
        .params = params,
    };
    try self.send(method, message);
}

/// Sends a response to a client request. Not an announcement: the gate does
/// not apply (see the module doc). Write failures are logged by the channel;
/// only OOM propagates.
pub fn respond(
    self: *ClientChannel,
    id: lsp.JsonRPCMessage.ID,
    result: anytype,
) error{OutOfMemory}!void {
    const message = lsp.TypedJsonRPCResponse(@TypeOf(result)){
        .id = id,
        .result_or_error = .{ .result = result },
    };
    try self.send(null, message);
}

/// Sends an error response. Same ungated policy as `respond`. Write failures
/// are logged by the channel; only OOM propagates.
pub fn respondError(
    self: *ClientChannel,
    id: lsp.JsonRPCMessage.ID,
    err: lsp.JsonRPCMessage.Response.Error,
) error{OutOfMemory}!void {
    const message = lsp.JsonRPCMessage{
        .response = .{ .id = id, .result_or_error = .{ .@"error" = err } },
    };
    try self.send(null, message);
}

/// Writes an already-rendered announcement frame. The log mirror owns its
/// rendering buffer and must not re-stringify; it still checks the gate and
/// the dead bit. Drops are not logged to avoid recursing into the logger.
pub fn rawAnnouncement(self: *ClientChannel, json_message: []const u8) void {
    if (self.transport == null) return;
    if (self.writes_dead.load(.acquire)) return;
    if (self.gate) |gate| {
        if (gate.load(.acquire)) return;
    }
    self.writeFrame(json_message);
}

/// One path for announcements (`method != null`) and responses (`method ==
/// null`). Both checks precede stringification, so a dropped or dead-sink
/// write pays neither allocation nor serialization.
fn send(self: *ClientChannel, method: ?[]const u8, message: anytype) error{OutOfMemory}!void {
    if (self.transport == null) return;
    if (self.writes_dead.load(.acquire)) return;
    if (method) |announcement_method| {
        if (self.gate) |gate| {
            if (gate.load(.acquire)) {
                log.debug("dropping client-bound message after shutdown: {s}", .{announcement_method});
                return;
            }
        }
    }
    const json_message = try self.stringify(message);
    defer self.allocator.free(json_message);
    self.writeFrame(json_message);
}

fn stringify(self: *ClientChannel, message: anytype) std.mem.Allocator.Error![]u8 {
    return std.json.Stringify.valueAlloc(
        self.allocator,
        message,
        .{ .emit_null_optional_fields = false },
    );
}

/// A client-bound frame is written atomically or not at all: the write is not
/// a cancel point (`lsp.Transport` recommends the uncancelable variant for
/// this), so `error.Canceled` is not part of the inferred set. Any failure
/// marks the channel dead; the first one is logged once, after the bit is set
/// so the logger's LSP mirror short-circuits instead of recursing.
fn writeFrame(self: *ClientChannel, json_message: []const u8) void {
    const transport = self.transport orelse return;
    transport.writeJsonMessageUncancelable(self.io, json_message) catch |err| {
        if (self.markWritesDead()) self.reportWriteError(err);
    };
}

fn reportWriteError(self: *ClientChannel, err: lsp.Transport.WriteError) void {
    if (hooks_mod.enabled) {
        if (self.test_hooks.on_write_error) |on_write_error| {
            on_write_error(self.test_hooks.on_write_error_ctx.?, err);
            return;
        }
    }
    log.err("failed to write message: {}; disabling further client writes", .{err});
}

fn markWritesDead(self: *ClientChannel) bool {
    return self.writes_dead.cmpxchgStrong(false, true, .acq_rel, .acquire) == null;
}

const FakeTransport = struct {
    transport: lsp.Transport,
    writes: usize = 0,
    fail: bool = false,

    const vtable: lsp.Transport.VTable = .{
        .readJsonMessage = &neverRead,
        .writeJsonMessage = &write,
    };

    fn neverRead(_: *lsp.Transport, _: std.Io, _: std.mem.Allocator) lsp.Transport.ReadError![]u8 {
        return error.EndOfStream;
    }

    fn write(transport: *lsp.Transport, _: std.Io, _: []const u8) lsp.Transport.WriteError!void {
        const self: *FakeTransport = @ptrCast(@alignCast(transport));
        self.writes += 1;
        if (self.fail) return error.BrokenPipe;
    }
};

/// Stands in for the error log; counts first-failure reports.
const WriteErrorRecorder = struct {
    calls: usize = 0,
    channel: *ClientChannel = undefined,
    /// When set, the hook re-enters the channel through `rawAnnouncement`,
    /// standing in for the production logger's LSP mirror.
    reenter_mirror: bool = false,

    fn record(ctx: *anyopaque, _: lsp.Transport.WriteError) void {
        const self: *WriteErrorRecorder = @ptrCast(@alignCast(ctx));
        self.calls += 1;
        // Bound the recursion if the dead bit were set after reporting.
        if (self.reenter_mirror and self.calls <= 3) self.channel.rawAnnouncement("{}");
    }
};

/// A payload that records whether it was serialized; its presence is the
/// observation point for "was `stringify` called?".
const StringifyProbe = struct {
    calls: *usize,

    pub fn jsonStringify(self: @This(), jws: anytype) !void {
        self.calls.* += 1;
        try jws.write(null);
    }
};

test "channel - closed gate drops before stringifying" {
    var fake: FakeTransport = .{ .transport = .{ .vtable = &FakeTransport.vtable } };
    var gate: std.atomic.Value(bool) = .init(true);
    var channel: ClientChannel = .{
        .io = std.testing.io,
        .allocator = std.testing.allocator,
        .transport = &fake.transport,
        .gate = &gate,
    };

    var calls: usize = 0;
    try channel.notify("window/showMessage", StringifyProbe{ .calls = &calls });

    try std.testing.expectEqual(@as(usize, 0), calls);
    try std.testing.expectEqual(@as(usize, 0), fake.writes);
}

test "channel - missing transport skips stringify" {
    var channel: ClientChannel = .{
        .io = std.testing.io,
        .allocator = std.testing.allocator,
    };

    var calls: usize = 0;
    try channel.respond(.{ .number = 1 }, StringifyProbe{ .calls = &calls });

    try std.testing.expectEqual(@as(usize, 0), calls);
}

test "channel - raw announcement checks the gate" {
    var fake: FakeTransport = .{ .transport = .{ .vtable = &FakeTransport.vtable } };
    var gate: std.atomic.Value(bool) = .init(true);
    var channel: ClientChannel = .{
        .io = std.testing.io,
        .allocator = std.testing.allocator,
        .transport = &fake.transport,
        .gate = &gate,
    };

    channel.rawAnnouncement("{}");
    try std.testing.expectEqual(@as(usize, 0), fake.writes);

    gate.store(false, .release);
    channel.rawAnnouncement("{}");
    try std.testing.expectEqual(@as(usize, 1), fake.writes);
}

test "channel - failed write marks dead and later sends skip serialize and write" {
    var fake: FakeTransport = .{
        .transport = .{ .vtable = &FakeTransport.vtable },
        .fail = true,
    };
    var channel: ClientChannel = .{
        .io = std.testing.io,
        .allocator = std.testing.allocator,
        .transport = &fake.transport,
    };
    var recorder: WriteErrorRecorder = .{};
    channel.test_hooks = .{
        .on_write_error = &WriteErrorRecorder.record,
        .on_write_error_ctx = &recorder,
    };

    var calls: usize = 0;
    try channel.notify("window/showMessage", StringifyProbe{ .calls = &calls });
    try std.testing.expect(channel.writes_dead.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), calls);
    try std.testing.expectEqual(@as(usize, 1), fake.writes);
    try std.testing.expectEqual(@as(usize, 1), recorder.calls);

    // Every send kind short-circuits once dead: no serialization, no write,
    // no second error report.
    try channel.notify("window/showMessage", StringifyProbe{ .calls = &calls });
    try channel.request(.{ .number = 1 }, "window/workDoneProgress/create", StringifyProbe{ .calls = &calls });
    try channel.respond(.{ .number = 2 }, StringifyProbe{ .calls = &calls });
    try channel.respondError(.{ .number = 2 }, .{ .code = .internal_error, .message = "internal error" });
    channel.rawAnnouncement("{}");

    try std.testing.expectEqual(@as(usize, 1), calls);
    try std.testing.expectEqual(@as(usize, 1), fake.writes);
    try std.testing.expectEqual(@as(usize, 1), recorder.calls);
}

test "channel - raw announcement failure marks dead and reports once" {
    var fake: FakeTransport = .{
        .transport = .{ .vtable = &FakeTransport.vtable },
        .fail = true,
    };
    var channel: ClientChannel = .{
        .io = std.testing.io,
        .allocator = std.testing.allocator,
        .transport = &fake.transport,
    };
    var recorder: WriteErrorRecorder = .{};
    channel.test_hooks = .{
        .on_write_error = &WriteErrorRecorder.record,
        .on_write_error_ctx = &recorder,
    };

    channel.rawAnnouncement("{}");
    channel.rawAnnouncement("{}");

    try std.testing.expect(channel.writes_dead.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), fake.writes);
    try std.testing.expectEqual(@as(usize, 1), recorder.calls);
}

test "channel - serialization OOM does not mark dead" {
    var fake: FakeTransport = .{ .transport = .{ .vtable = &FakeTransport.vtable } };
    var failing: std.testing.FailingAllocator = .init(std.testing.allocator, .{ .fail_index = 0 });
    var channel: ClientChannel = .{
        .io = std.testing.io,
        .allocator = failing.allocator(),
        .transport = &fake.transport,
    };

    var calls: usize = 0;
    try std.testing.expectError(
        error.OutOfMemory,
        channel.notify("window/showMessage", StringifyProbe{ .calls = &calls }),
    );
    try std.testing.expect(!channel.writes_dead.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), fake.writes);

    // The transport is still healthy: a later send with a working allocator
    // reaches it normally.
    channel.allocator = std.testing.allocator;
    try channel.notify("window/showMessage", StringifyProbe{ .calls = &calls });
    try std.testing.expectEqual(@as(usize, 1), calls);
    try std.testing.expectEqual(@as(usize, 1), fake.writes);
}

test "channel - logger mirror failure marks dead without recursing" {
    var fake: FakeTransport = .{
        .transport = .{ .vtable = &FakeTransport.vtable },
        .fail = true,
    };
    var channel: ClientChannel = .{
        .io = std.testing.io,
        .allocator = std.testing.allocator,
        .transport = &fake.transport,
    };
    var recorder: WriteErrorRecorder = .{ .channel = &channel, .reenter_mirror = true };
    channel.test_hooks = .{
        .on_write_error = &WriteErrorRecorder.record,
        .on_write_error_ctx = &recorder,
    };

    channel.rawAnnouncement("{}");

    // The dead bit is set before reporting, so the mirror re-entry finds the
    // channel dead and does not write or report again.
    try std.testing.expect(channel.writes_dead.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), fake.writes);
    try std.testing.expectEqual(@as(usize, 1), recorder.calls);
}
