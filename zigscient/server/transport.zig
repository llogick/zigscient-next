//! Writing JSON-RPC messages to the client. The frontends take the
//! `ClientChannel` to write through and carry only tracing; lifecycle policy
//! (message queueing, shutdown drops) lives on `Server`, and write-failure
//! logging lives in `ClientChannel`.

const ClientChannel = @import("ClientChannel.zig");
const ls_kit = @import("ls-kit");
const lsp = ls_kit.lsp;
const tracy = @import("tracy");

pub fn sendToClientResponse(channel: *ClientChannel, id: lsp.JsonRPCMessage.ID, result: anytype) error{OutOfMemory}!void {
    const tracy_zone = tracy.traceNamed(@src(), "sendToClientResponse(" ++ @typeName(@TypeOf(result)) ++ ")");
    defer tracy_zone.end();

    // TODO validate result type is a possible response
    // TODO validate response is from a client to server request
    // TODO validate result type

    // The channel logs write failures; only OOM propagates so the caller can
    // report it.
    try channel.respond(id, result);
}

pub fn sendToClientRequest(channel: *ClientChannel, id: lsp.JsonRPCMessage.ID, method: []const u8, params: anytype) error{OutOfMemory}!void {
    const tracy_zone = tracy.traceNamed(@src(), "sendToClientRequest(" ++ @typeName(@TypeOf(params)) ++ ")");
    defer tracy_zone.end();

    // TODO validate method is a request
    // TODO validate method is server to client
    // TODO validate params type

    // The channel logs write failures; only OOM propagates so the caller can
    // report it.
    try channel.request(id, method, params);
}

pub fn sendToClientNotification(channel: *ClientChannel, method: []const u8, params: anytype) error{OutOfMemory}!void {
    const tracy_zone = tracy.traceNamed(@src(), "sendToClientNotification(" ++ @typeName(@TypeOf(params)) ++ ")");
    defer tracy_zone.end();

    // TODO validate method is a notification
    // TODO validate method is server to client
    // TODO validate params type

    // The channel logs write failures; only OOM propagates so the caller can
    // report it.
    try channel.notify(method, params);
}

pub fn sendToClientResponseError(channel: *ClientChannel, id: lsp.JsonRPCMessage.ID, err: lsp.JsonRPCMessage.Response.Error) error{OutOfMemory}!void {
    const tracy_zone = tracy.trace(@src());
    defer tracy_zone.end();

    try channel.respondError(id, err);
}
