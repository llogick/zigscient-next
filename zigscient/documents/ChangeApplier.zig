//! Client-side bridge from LSP content changes to extended-zccs surgery edits.
//!
//! The engine's `Edit` contract wants sorted, disjoint spans in the
//! pre-change frame plus each replacement's final length. LSP `didChange`
//! instead sends changes in sequence, each range expressed in the document
//! state left by the previous change. This module:
//! - resolves each sequential range to byte offsets using the document's
//!   maintained line index and splices it through the document's single
//!   bytes/line-index choke point;
//! - maintains the composed edit list in the original frame, merging a
//!   change with any earlier edit its range overlaps or whose inserted text
//!   contains one of its endpoints (widening to the union of conflicting
//!   spans while still splicing the original current-frame range); and
//! - returns the edits for `Ast.surgery`.

const std = @import("std");
const zccs = @import("extended-zccs");
const lsp = @import("lsp");
const offsets = @import("lsp").offsets;
const ZigDoc = @import("ZigDoc.zig");

const Ast = zccs.Ast;

pub const ApplyResult = struct {
    edits: std.ArrayList(Ast.Edit),
    /// Index of the last change that replaced the whole document, if any.
    last_full_text_index: ?usize,

    pub fn deinit(self: *ApplyResult, gpa: std.mem.Allocator) void {
        self.edits.deinit(gpa);
    }
};

const MapResult = union(enum) {
    old: u32,
    conflict: usize,
};

fn toU32(value: usize) error{InternalError}!u32 {
    return std.math.cast(u32, value) orelse error.InternalError;
}

/// Maps a boundary position in the current document frame back to the
/// original frame. A position strictly inside an edit's inserted text has no
/// unique original-frame anchor and is reported as a conflict with that edit.
fn mapPosition(edits: []const Ast.Edit, pos: u32) error{InternalError}!MapResult {
    var delta: i64 = 0;
    for (edits, 0..) |e, j| {
        const cur_lo = @as(i64, e.old_lo) + delta;
        const cur_hi = cur_lo + @as(i64, e.new_len);
        const p: i64 = pos;
        if (p < cur_lo) {
            return .{ .old = try toU32(@intCast(p - delta)) };
        }
        if (p == cur_lo) return .{ .old = e.old_lo };
        if (p < cur_hi) return .{ .conflict = j };
        if (p == cur_hi) return .{ .old = e.old_hi };
        const old_span_len: i64 = @as(i64, e.old_hi) - @as(i64, e.old_lo);
        delta += @as(i64, e.new_len) - old_span_len;
    }
    return .{ .old = try toU32(@intCast(@as(i64, pos) - delta)) };
}

const Bounds = struct {
    lo: u32 = std.math.maxInt(u32),
    hi: u32 = 0,

    fn add(self: *Bounds, value: u32) void {
        self.lo = @min(self.lo, value);
        self.hi = @max(self.hi, value);
    }
};

/// Folds one sequential replacement `[lo, hi)` -> `new_len` bytes into the
/// sorted, disjoint edit list in original-frame coordinates.
fn recordEdit(
    edits: *std.ArrayList(Ast.Edit),
    lo_usize: usize,
    hi_usize: usize,
    new_len_usize: usize,
) error{InternalError}!void {
    const lo = try toU32(lo_usize);
    const hi = try toU32(hi_usize);
    const new_len = try toU32(new_len_usize);

    var bounds: Bounds = .{};
    for ([_]u32{ lo, hi }) |p| {
        switch (try mapPosition(edits.items, p)) {
            .old => |old| bounds.add(old),
            .conflict => |j| {
                const e = edits.items[j];
                bounds.add(e.old_lo);
                bounds.add(e.old_hi);
            },
        }
    }
    const m_lo = bounds.lo;
    const m_hi = bounds.hi;
    const change_delta: i64 = @as(i64, new_len) - (@as(i64, hi) - @as(i64, lo));

    var first: ?usize = null;
    var last: usize = 0;
    for (edits.items, 0..) |e, j| {
        if (e.old_lo <= m_hi and m_lo <= e.old_hi) {
            if (first == null) first = j;
            last = j;
        }
    }

    if (first) |f| {
        var union_lo = m_lo;
        var union_hi = m_hi;
        var total_delta = change_delta;
        for (edits.items[f .. last + 1]) |e| {
            union_lo = @min(union_lo, e.old_lo);
            union_hi = @max(union_hi, e.old_hi);
            const old_span_len: i64 = @as(i64, e.old_hi) - @as(i64, e.old_lo);
            total_delta += @as(i64, e.new_len) - old_span_len;
        }
        const merged_len = @as(i64, @intCast(union_hi - union_lo)) + total_delta;
        const merged_new_len = std.math.cast(u32, merged_len) orelse return error.InternalError;
        edits.replaceRangeAssumeCapacity(f, last + 1 - f, &.{.{
            .old_lo = union_lo,
            .old_hi = union_hi,
            .new_len = merged_new_len,
        }});
        return;
    }

    const final_len = @as(i64, @intCast(m_hi - m_lo)) + change_delta;
    const final_new_len = std.math.cast(u32, final_len) orelse return error.InternalError;
    var idx: usize = 0;
    while (idx < edits.items.len and edits.items[idx].old_lo < m_lo) : (idx += 1) {}
    edits.insertAssumeCapacity(idx, .{
        .old_lo = m_lo,
        .old_hi = m_hi,
        .new_len = final_new_len,
    });
}

/// Applies a batch of LSP content changes to `doc.ast` and its line index
/// through `ZigDoc.spliceText`.
pub fn apply(
    doc: *ZigDoc,
    content_changes: []const lsp.types.TextDocument.ContentChangeEvent,
    encoding: offsets.Encoding,
) error{ OutOfMemory, InternalError }!ApplyResult {
    const ast = &doc.ast;
    const gpa = ast.gpa;

    var result: ApplyResult = .{
        .edits = .empty,
        .last_full_text_index = null,
    };
    errdefer result.deinit(gpa);
    try result.edits.ensureTotalCapacity(gpa, content_changes.len + 1);
    if (content_changes.len == 0) return result;

    const orig_content_len = ast.bytes.items.len - 1;

    // A trailing whole-document replacement subsumes every earlier change:
    // apply only that event and the partial changes after it.
    var start: usize = 0;
    var found_whole: ?usize = null;
    {
        var i = content_changes.len;
        while (i != 0) {
            i -= 1;
            switch (content_changes[i]) {
                .text_document_content_change_whole_document => {
                    found_whole = i;
                    break;
                },
                .text_document_content_change_partial => {},
            }
        }
    }

    if (found_whole) |whole_index| {
        const text = content_changes[whole_index].text_document_content_change_whole_document.text;
        try doc.spliceText(0, orig_content_len, text);
        result.edits.appendAssumeCapacity(.{
            .old_lo = 0,
            .old_hi = try toU32(orig_content_len),
            .new_len = try toU32(text.len),
        });
        result.last_full_text_index = whole_index;
        start = whole_index + 1;
    }

    for (content_changes[start..], start..) |item, change_index| {
        const pcc = switch (item) {
            .text_document_content_change_partial => |partial| partial,
            .text_document_content_change_whole_document => unreachable,
        };

        const content_len = ast.bytes.items.len - 1;
        const source = ast.bytes.items[0..content_len];
        const loc = doc.line_index.rangeToLoc(source, pcc.range, encoding);
        const lo = @min(loc.start, content_len);
        const hi = @min(@max(loc.end, lo), content_len);
        const text = pcc.text;

        if (lo == 0 and hi == content_len) {
            // A partial replacement covering the whole buffer acts as a full
            // document change: drop earlier composed edits and replace all.
            try doc.spliceText(0, content_len, text);
            result.edits.clearRetainingCapacity();
            result.edits.appendAssumeCapacity(.{
                .old_lo = 0,
                .old_hi = try toU32(orig_content_len),
                .new_len = try toU32(text.len),
            });
            result.last_full_text_index = change_index;
            continue;
        }

        if (lo == hi and text.len == 0) continue;

        try recordEdit(&result.edits, lo, hi, text.len);
        try doc.spliceText(lo, hi, text);
    }

    return result;
}
