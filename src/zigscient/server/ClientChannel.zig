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

const std = @import("std");
const lsp = @import("lsp");

const log = std.log.scoped(.ls_transport);

const ClientChannel = @This();

transport: ?*lsp.Transport = null,
/// Non-null when the channel belongs to a server: the server sets the pointee
/// once it has handled `shutdown`, after which nothing more may be announced
/// to the client (see `Server.clientWritesClosed`). Null in standalone uses
/// (tests), which never close their writes.
gate: ?*const std.atomic.Value(bool) = null,
io: std.Io,
allocator: std.mem.Allocator,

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
    try self.sendAnnouncement(method, message);
}

/// Sends a notification. An announcement: gated. Write failures are logged by
/// the channel; only OOM propagates.
pub fn notify(self: *ClientChannel, method: []const u8, params: anytype) error{OutOfMemory}!void {
    const message = lsp.TypedJsonRPCNotification(@TypeOf(params)){
        .method = method,
        .params = params,
    };
    try self.sendAnnouncement(method, message);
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
    try self.sendResponse(message);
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
    try self.sendResponse(message);
}

/// Writes an already-rendered announcement frame. The log mirror owns its
/// rendering buffer and must not re-stringify; it still checks the gate.
/// Write failures are ignored because a failed log mirror cannot be reported
/// over itself, and drops are not logged to avoid recursing into the logger.
pub fn rawAnnouncement(self: *ClientChannel, json_message: []const u8) void {
    if (self.transport == null) return;
    if (self.gate) |gate| {
        if (gate.load(.acquire)) return;
    }
    self.writeFrame(json_message) catch {};
}

/// Announcements: dropped — debug-logged so the drop stays diagnosable —
/// once the gate is set. The gate is checked before stringifying so a
/// post-shutdown announcement pays neither allocation nor serialization.
fn sendAnnouncement(self: *ClientChannel, method: []const u8, message: anytype) error{OutOfMemory}!void {
    if (self.transport == null) return;
    if (self.gate) |gate| {
        if (gate.load(.acquire)) {
            log.debug("dropping client-bound message after shutdown: {s}", .{method});
            return;
        }
    }
    const json_message = try self.stringify(message);
    defer self.allocator.free(json_message);
    self.writeFrame(json_message) catch |err| log.err("failed to write message: {}", .{err});
}

/// Responses: never dropped — the gate governs announcements only.
fn sendResponse(self: *ClientChannel, message: anytype) error{OutOfMemory}!void {
    if (self.transport == null) return;
    const json_message = try self.stringify(message);
    defer self.allocator.free(json_message);
    self.writeFrame(json_message) catch |err| log.err("failed to write message: {}", .{err});
}

fn stringify(self: *ClientChannel, message: anytype) std.mem.Allocator.Error![]u8 {
    return std.json.Stringify.valueAlloc(
        self.allocator,
        message,
        .{ .emit_null_optional_fields = false },
    );
}

fn writeFrame(self: *ClientChannel, json_message: []const u8) !void {
    const transport = self.transport orelse return;
    // A client-bound frame is written atomically or not at all: the write is
    // not a cancel point (`lsp.Transport` recommends the uncancelable
    // variant for this), so `error.Canceled` is not part of the inferred set.
    try transport.writeJsonMessageUncancelable(self.io, json_message);
}

const FakeTransport = struct {
    transport: lsp.Transport,
    writes: usize = 0,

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
