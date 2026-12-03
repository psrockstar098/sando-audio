//! Client for the SANDO Audio OneAPI — the Zig SDK's network half.
//!
//! The library half (`engine`, `conversation`, `language`, ...) runs
//! models in-process; this file talks to a running
//! `sando-audio serve` over HTTP, so a Zig program gets every
//! endpoint the JS/Python SDKs have — including the ones the
//! library API cannot express: interrupt, audio devices, streaming
//! inference, and the full-duplex WebSocket.
//!
//! Stdlib only (`std.http.Client` for HTTP, a raw TCP socket for
//! the WebSocket — Zig 0.17.1's http client has no WebSocket
//! support, so the handshake and framing are done here, mirroring
//! the Python SDK's minimal client). Only plain http:// is
//! supported — the server is local-first, and TLS is out of scope
//! for this client.
//!
//!   const sando = @import("sando");
//!   var client = try sando.client.Client.init(alloc, io, "http://127.0.0.1:8080", null);
//!   defer client.deinit();
//!   const health = try client.health();
//!   defer health.deinit();
//!
//! Errors: a non-2xx status is `error.SandoHttp` — the status is
//! in `client.lastStatus()` and the parsed server error
//! ("404 session_not_found: ...") in `client.lastError()`. TTS
//! honestly reports 503 tts_unavailable when the model does not
//! fit in RAM — the client surfaces it, never fakes audio.

const std = @import("std");

pub const ClientError = error{
    SandoHttp,
    BadUrl,
    TlsUnsupported,
    WebsocketFailed,
    OutOfMemory,
};

/// One HTTP response: status + owned body bytes.
pub const Response = struct {
    status: std.http.Status,
    body: []u8,

    pub fn deinit(self: *Response, alloc: std.mem.Allocator) void {
        alloc.free(self.body);
        self.* = undefined;
    }

    /// Parse the body as JSON. The parsed value borrows the body,
    /// so keep the Response alive while using it.
    pub fn json(self: *const Response, alloc: std.mem.Allocator) !std.json.Parsed(std.json.Value) {
        return std.json.parseFromSlice(std.json.Value, alloc, self.body, .{});
    }
};

/// The server's {"error": {"code", "message"}} shape, pulled out
/// of an error body. `parse` dupes the strings (the parsed JSON
/// arena is freed on return), so the caller owns the result and
/// must call deinit(). Pure — unit-tested below.
pub const ErrorInfo = struct {
    code: []const u8 = "",
    message: []const u8 = "",
    owned: bool = false,

    pub fn deinit(self: *ErrorInfo, alloc: std.mem.Allocator) void {
        if (!self.owned) return;
        if (self.code.len > 0) alloc.free(self.code);
        if (self.message.len > 0) alloc.free(self.message);
        self.* = .{};
    }

    pub fn parse(body: []const u8, alloc: std.mem.Allocator) ErrorInfo {
        const parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch
            return .{ .message = alloc.dupe(u8, body) catch "", .owned = true };
        defer parsed.deinit();
        const err = parsed.value.object.get("error") orelse return .{};
        switch (err) {
            .object => |o| {
                var info: ErrorInfo = .{ .owned = true };
                if (o.get("code")) |c| {
                    if (c == .string) info.code = alloc.dupe(u8, c.string) catch "";
                }
                if (o.get("message")) |m| {
                    if (m == .string) info.message = alloc.dupe(u8, m.string) catch "";
                }
                return info;
            },
            .string => |str| return .{ .message = alloc.dupe(u8, str) catch "", .owned = true },
            else => return .{},
        }
    }

    pub fn format(self: ErrorInfo, alloc: std.mem.Allocator, status: u16) ![]u8 {
        if (self.code.len > 0 and self.message.len > 0)
            return std.fmt.allocPrint(alloc, "{d} {s}: {s}", .{ status, self.code, self.message });
        if (self.code.len > 0)
            return std.fmt.allocPrint(alloc, "{d} {s}", .{ status, self.code });
        if (self.message.len > 0)
            return std.fmt.allocPrint(alloc, "{d} {s}", .{ status, self.message });
        return std.fmt.allocPrint(alloc, "{d}", .{status});
    }
};

/// Join a base URL (no trailing slash) and a path. Pure.
pub fn joinUrl(alloc: std.mem.Allocator, base: []const u8, path: []const u8) ![]u8 {
    const trimmed = std.mem.trimEnd(u8, base, "/");
    return std.fmt.allocPrint(alloc, "{s}{s}", .{ trimmed, path });
}

/// Percent-encode one path segment. Pure.
pub fn urlEncodeSegment(alloc: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    const hex = "0123456789ABCDEF";
    for (s) |c| {
        const ok = std.ascii.isAlphanumeric(c) or c == '-' or c == '_' or c == '.' or c == '~';
        if (ok) {
            try out.append(alloc, c);
        } else {
            try out.append(alloc, '%');
            try out.append(alloc, hex[c >> 4]);
            try out.append(alloc, hex[c & 0xF]);
        }
    }
    return out.toOwnedSlice(alloc);
}

/// JSON-escape a string (no surrounding quotes). Pure.
pub fn jsonEscape(alloc: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(alloc, "\\\""),
            '\\' => try out.appendSlice(alloc, "\\\\"),
            '\n' => try out.appendSlice(alloc, "\\n"),
            '\r' => try out.appendSlice(alloc, "\\r"),
            '\t' => try out.appendSlice(alloc, "\\t"),
            0x08 => try out.appendSlice(alloc, "\\b"),
            0x0c => try out.appendSlice(alloc, "\\f"),
            else => {
                if (c < 0x20) {
                    var esc_buf: [6]u8 = undefined;
                    const esc_text = std.fmt.bufPrint(&esc_buf, "\\u{x:0>4}", .{c}) catch unreachable;
                    try out.appendSlice(alloc, esc_text);
                } else try out.append(alloc, c);
            },
        }
    }
    return out.toOwnedSlice(alloc);
}

/// Split NDJSON bytes into lines, skipping blanks. Pure.
pub const NdjsonLines = struct {
    rest: []const u8,

    pub fn init(body: []const u8) NdjsonLines {
        return .{ .rest = body };
    }

    pub fn next(self: *NdjsonLines) ?[]const u8 {
        while (self.rest.len > 0) {
            const nl = std.mem.indexOfScalar(u8, self.rest, '\n');
            const line = if (nl) |i| self.rest[0..i] else self.rest;
            self.rest = if (nl) |i| self.rest[i + 1 ..] else "";
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (trimmed.len > 0) return trimmed;
        }
        return null;
    }
};

pub const Client = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    base_url: []u8,
    api_key: ?[]u8,
    last_status: u16 = 0,
    last_error: []u8,

    pub fn init(alloc: std.mem.Allocator, io: std.Io, base_url: []const u8, api_key: ?[]const u8) !Client {
        const uri = std.Uri.parse(base_url) catch return error.BadUrl;
        if (!std.mem.eql(u8, uri.scheme, "http")) return error.TlsUnsupported;
        return .{
            .alloc = alloc,
            .io = io,
            .base_url = try alloc.dupe(u8, std.mem.trimEnd(u8, base_url, "/")),
            .api_key = if (api_key) |k| try alloc.dupe(u8, k) else null,
            .last_error = try alloc.dupe(u8, "no error"),
        };
    }

    pub fn deinit(self: *Client) void {
        self.alloc.free(self.base_url);
        if (self.api_key) |k| self.alloc.free(k);
        self.alloc.free(self.last_error);
        self.* = undefined;
    }

    pub fn lastStatus(self: *const Client) u16 {
        return self.last_status;
    }

    pub fn lastError(self: *const Client) []const u8 {
        return self.last_error;
    }

    fn setError(self: *Client, status: u16, body: []const u8) void {
        self.last_status = status;
        self.alloc.free(self.last_error);
        var info = ErrorInfo.parse(body, self.alloc);
        defer info.deinit(self.alloc);
        self.last_error = info.format(self.alloc, status) catch
            self.alloc.dupe(u8, "no error") catch @panic("OOM");
    }

    /// One request. `body` is the exact request body (or null for
    /// none); `content_type` defaults to application/json when a
    /// body is present. Returns the raw response; the caller owns
    /// it. Non-2xx is error.SandoHttp with lastError() set.
    pub fn request(
        self: *Client,
        method: std.http.Method,
        path: []const u8,
        body: ?[]const u8,
        content_type: ?[]const u8,
    ) !Response {
        const alloc = self.alloc;
        const url = try joinUrl(alloc, self.base_url, path);
        defer alloc.free(url);
        const uri = try std.Uri.parse(url);
        var client = std.http.Client{ .allocator = alloc, .io = self.io };
        defer client.deinit();

        // Header list built at runtime so the Authorization header
        // only exists when a key is set — never an empty `Bearer `.
        var headers_buf: [4]std.http.Header = undefined;
        var n_headers: usize = 0;
        headers_buf[n_headers] = .{ .name = "Content-Type", .value = content_type orelse "application/json" };
        n_headers += 1;
        headers_buf[n_headers] = .{ .name = "Accept", .value = "application/json" };
        n_headers += 1;
        var auth_buf: ?[]u8 = null;
        if (self.api_key) |k| {
            auth_buf = try std.fmt.allocPrint(alloc, "Bearer {s}", .{k});
            headers_buf[n_headers] = .{ .name = "Authorization", .value = auth_buf.? };
            n_headers += 1;
        }
        defer if (auth_buf) |a| alloc.free(a);

        const plain = std.http.Client.Protocol.fromUri(uri) == .plain;
        var req = if (plain) blk: {
            var host_buf: [std.Io.net.HostName.max_len]u8 = undefined;
            const host = try std.Io.net.HostName.fromUri(uri, &host_buf);
            const conn = try client.connectTcpOptions(.{
                .host = host,
                .port = uri.port orelse 80,
                .protocol = .plain,
                .timeout = .{ .duration = .{ .raw = .fromSeconds(10), .clock = .real } },
            });
            break :blk try client.request(method, uri, .{
                .connection = conn,
                .extra_headers = headers_buf[0..n_headers],
            });
        } else try client.request(method, uri, .{
            .extra_headers = headers_buf[0..n_headers],
        });
        defer req.deinit();
        const body_bytes = body orelse "";
        req.transfer_encoding = .{ .content_length = body_bytes.len };
        var body_w = try req.sendBodyUnflushed(&.{});
        try body_w.writer.writeAll(body_bytes);
        try body_w.end();
        try req.connection.?.flush();
        var redirect_buf: [8192]u8 = undefined;
        var response = try req.receiveHead(&redirect_buf);
        const status: u16 = @intFromEnum(response.head.status);
        self.last_status = status;
        var transfer_buf: [64]u8 = undefined;
        const body_reader = response.reader(&transfer_buf);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        var chunk_buf: [4096]u8 = undefined;
        var vecs = [_][]u8{&chunk_buf};
        while (true) {
            const n = body_reader.readVec(&vecs) catch |err| switch (err) {
                error.EndOfStream => break,
                else => |e| return e,
            };
            if (n == 0) break;
            try out.appendSlice(alloc, chunk_buf[0..n]);
        }
        const owned = try out.toOwnedSlice(alloc);
        if (status < 200 or status >= 300) {
            self.setError(status, owned);
            alloc.free(owned);
            return error.SandoHttp;
        }
        return .{ .status = response.head.status, .body = owned };
    }

    /// Request + parse the body as JSON. The parsed value borrows
    /// the response body, so free the Parsed (not the Response —
    /// there is none: the body is freed on parse error, and on
    /// success it is owned by the Parsed value's arena).
    pub fn requestJson(
        self: *Client,
        method: std.http.Method,
        path: []const u8,
        body: ?[]const u8,
    ) !std.json.Parsed(std.json.Value) {
        var res = try self.request(method, path, body, "application/json");
        errdefer res.deinit(self.alloc);
        // parseFromSlice copies strings into its own arena; the raw
        // body can be freed once parsing succeeds.
        const parsed = std.json.parseFromSlice(std.json.Value, self.alloc, res.body, .{}) catch |err| {
            self.setError(self.last_status, "unparsable server response");
            return err;
        };
        res.deinit(self.alloc);
        return parsed;
    }

    fn jsonBody(self: *Client, comptime fmt: []const u8, args: anytype) ![]u8 {
        return std.fmt.allocPrint(self.alloc, fmt, args);
    }

    // --- meta ---
    pub fn health(self: *Client) !std.json.Parsed(std.json.Value) {
        return self.requestJson(.GET, "/v1/health", null);
    }
    pub fn version(self: *Client) !std.json.Parsed(std.json.Value) {
        return self.requestJson(.GET, "/v1/version", null);
    }
    pub fn metrics(self: *Client) !std.json.Parsed(std.json.Value) {
        return self.requestJson(.GET, "/v1/metrics", null);
    }
    pub fn models(self: *Client) !std.json.Parsed(std.json.Value) {
        return self.requestJson(.GET, "/v1/models", null);
    }

    // --- languages ---
    pub fn languages(self: *Client) !std.json.Parsed(std.json.Value) {
        return self.requestJson(.GET, "/v1/languages", null);
    }
    pub fn identify(self: *Client, text: []const u8) !std.json.Parsed(std.json.Value) {
        const esc = try jsonEscape(self.alloc, text);
        defer self.alloc.free(esc);
        const body = try self.jsonBody("{{\"text\":\"{s}\"}}", .{esc});
        defer self.alloc.free(body);
        return self.requestJson(.POST, "/v1/language/identify", body);
    }
    pub fn vocab(self: *Client, word: []const u8, language: []const u8) !std.json.Parsed(std.json.Value) {
        const ew = try jsonEscape(self.alloc, word);
        defer self.alloc.free(ew);
        const el = try jsonEscape(self.alloc, language);
        defer self.alloc.free(el);
        const body = try self.jsonBody("{{\"word\":\"{s}\",\"language\":\"{s}\"}}", .{ ew, el });
        defer self.alloc.free(body);
        return self.requestJson(.POST, "/v1/language/vocab", body);
    }
    pub fn pronounce(self: *Client, word: []const u8, language: []const u8) !std.json.Parsed(std.json.Value) {
        const ew = try jsonEscape(self.alloc, word);
        defer self.alloc.free(ew);
        const el = try jsonEscape(self.alloc, language);
        defer self.alloc.free(el);
        const body = try self.jsonBody("{{\"word\":\"{s}\",\"language\":\"{s}\"}}", .{ ew, el });
        defer self.alloc.free(body);
        return self.requestJson(.POST, "/v1/language/pronounce", body);
    }
    pub fn route(self: *Client, text: []const u8) !std.json.Parsed(std.json.Value) {
        const esc = try jsonEscape(self.alloc, text);
        defer self.alloc.free(esc);
        const body = try self.jsonBody("{{\"text\":\"{s}\"}}", .{esc});
        defer self.alloc.free(body);
        return self.requestJson(.POST, "/v1/language/route", body);
    }

    // --- conversations ---
    pub fn createConversation(self: *Client, language: []const u8, voice: []const u8) !std.json.Parsed(std.json.Value) {
        const el = try jsonEscape(self.alloc, language);
        defer self.alloc.free(el);
        const ev = try jsonEscape(self.alloc, voice);
        defer self.alloc.free(ev);
        const body = try self.jsonBody("{{\"language\":\"{s}\",\"voice\":\"{s}\"}}", .{ el, ev });
        defer self.alloc.free(body);
        return self.requestJson(.POST, "/v1/conversation", body);
    }
    pub fn listConversations(self: *Client) !std.json.Parsed(std.json.Value) {
        return self.requestJson(.GET, "/v1/conversations", null);
    }
    pub fn getConversation(self: *Client, id: []const u8) !std.json.Parsed(std.json.Value) {
        const enc = try urlEncodeSegment(self.alloc, id);
        defer self.alloc.free(enc);
        const path = try std.fmt.allocPrint(self.alloc, "/v1/conversation/{s}", .{enc});
        defer self.alloc.free(path);
        return self.requestJson(.GET, path, null);
    }
    pub fn ask(self: *Client, id: []const u8, text: []const u8) !std.json.Parsed(std.json.Value) {
        const enc = try urlEncodeSegment(self.alloc, id);
        defer self.alloc.free(enc);
        const path = try std.fmt.allocPrint(self.alloc, "/v1/conversation/{s}/ask", .{enc});
        defer self.alloc.free(path);
        const esc = try jsonEscape(self.alloc, text);
        defer self.alloc.free(esc);
        const body = try self.jsonBody("{{\"text\":\"{s}\"}}", .{esc});
        defer self.alloc.free(body);
        return self.requestJson(.POST, path, body);
    }
    /// Stop the turn in flight and flush the queued output audio.
    /// Returns {"id", "interrupted": true, "discarded": N}.
    /// Unknown id is error.SandoHttp with status 404.
    pub fn interrupt(self: *Client, id: []const u8) !std.json.Parsed(std.json.Value) {
        const enc = try urlEncodeSegment(self.alloc, id);
        defer self.alloc.free(enc);
        const path = try std.fmt.allocPrint(self.alloc, "/v1/conversation/{s}/interrupt", .{enc});
        defer self.alloc.free(path);
        return self.requestJson(.POST, path, null);
    }
    pub fn deleteConversation(self: *Client, id: []const u8) !std.json.Parsed(std.json.Value) {
        const enc = try urlEncodeSegment(self.alloc, id);
        defer self.alloc.free(enc);
        const path = try std.fmt.allocPrint(self.alloc, "/v1/conversation/{s}", .{enc});
        defer self.alloc.free(path);
        return self.requestJson(.DELETE, path, null);
    }

    // --- live audio ---
    pub fn audioDevices(self: *Client) !std.json.Parsed(std.json.Value) {
        return self.requestJson(.GET, "/v1/audio/devices", null);
    }

    // --- inference ---
    pub fn inferAsr(self: *Client, wav: []const u8, language: []const u8) !std.json.Parsed(std.json.Value) {
        const enc = try urlEncodeSegment(self.alloc, language);
        defer self.alloc.free(enc);
        const path = try std.fmt.allocPrint(self.alloc, "/v1/infer?task=asr&language={s}", .{enc});
        defer self.alloc.free(path);
        var res = try self.request(.POST, path, wav, "audio/wav");
        errdefer res.deinit(self.alloc);
        const parsed = std.json.parseFromSlice(std.json.Value, self.alloc, res.body, .{}) catch |err| {
            self.setError(self.last_status, "unparsable server response");
            return err;
        };
        res.deinit(self.alloc);
        return parsed;
    }
    pub fn inferVad(self: *Client, wav: []const u8) !std.json.Parsed(std.json.Value) {
        var res = try self.request(.POST, "/v1/infer?task=vad", wav, "audio/wav");
        errdefer res.deinit(self.alloc);
        const parsed = std.json.parseFromSlice(std.json.Value, self.alloc, res.body, .{}) catch |err| {
            self.setError(self.last_status, "unparsable server response");
            return err;
        };
        res.deinit(self.alloc);
        return parsed;
    }
    /// TTS: raw WAV bytes. 503 tts_unavailable when the model does
    /// not fit in RAM (error.SandoHttp).
    pub fn inferTts(self: *Client, text: []const u8, language: []const u8) !Response {
        const enc = try urlEncodeSegment(self.alloc, language);
        defer self.alloc.free(enc);
        const path = try std.fmt.allocPrint(self.alloc, "/v1/infer?task=tts&language={s}", .{enc});
        defer self.alloc.free(path);
        const esc = try jsonEscape(self.alloc, text);
        defer self.alloc.free(esc);
        const body = try self.jsonBody("{{\"text\":\"{s}\"}}", .{esc});
        defer self.alloc.free(body);
        return self.request(.POST, path, body, "application/json");
    }
    /// Streaming ASR: raw NDJSON bytes; split with NdjsonLines.
    /// Moonshine emits no partials, so the first event is the
    /// final transcript after the full inference time.
    pub fn inferAsrStreaming(self: *Client, wav: []const u8, language: []const u8) !Response {
        const enc = try urlEncodeSegment(self.alloc, language);
        defer self.alloc.free(enc);
        const path = try std.fmt.allocPrint(self.alloc, "/v1/infer?task=asr&mode=streaming&language={s}", .{enc});
        defer self.alloc.free(path);
        return self.request(.POST, path, wav, "audio/wav");
    }
    /// Streaming TTS: raw PCM16 bytes (s16le, 24 kHz mono).
    /// Qwen3-TTS is a final-result backend, so the audio arrives
    /// as one block.
    pub fn inferTtsStreaming(self: *Client, text: []const u8, language: []const u8) !Response {
        const enc = try urlEncodeSegment(self.alloc, language);
        defer self.alloc.free(enc);
        const path = try std.fmt.allocPrint(self.alloc, "/v1/infer?task=tts&mode=streaming&language={s}", .{enc});
        defer self.alloc.free(path);
        const esc = try jsonEscape(self.alloc, text);
        defer self.alloc.free(esc);
        const body = try self.jsonBody("{{\"text\":\"{s}\"}}", .{esc});
        defer self.alloc.free(body);
        return self.request(.POST, path, body, "application/json");
    }

    // --- ModelHub ---
    pub fn installModel(self: *Client, path: []const u8, name: ?[]const u8, kind: []const u8) !std.json.Parsed(std.json.Value) {
        const ep = try jsonEscape(self.alloc, path);
        defer self.alloc.free(ep);
        const ek = try jsonEscape(self.alloc, kind);
        defer self.alloc.free(ek);
        var body: []u8 = undefined;
        if (name) |n| {
            const en = try jsonEscape(self.alloc, n);
            defer self.alloc.free(en);
            body = try self.jsonBody("{{\"path\":\"{s}\",\"name\":\"{s}\",\"kind\":\"{s}\"}}", .{ ep, en, ek });
        } else {
            body = try self.jsonBody("{{\"path\":\"{s}\",\"name\":null,\"kind\":\"{s}\"}}", .{ ep, ek });
        }
        defer self.alloc.free(body);
        return self.requestJson(.POST, "/v1/models/install", body);
    }
    pub fn removeModel(self: *Client, name: []const u8) !std.json.Parsed(std.json.Value) {
        const enc = try urlEncodeSegment(self.alloc, name);
        defer self.alloc.free(enc);
        const path = try std.fmt.allocPrint(self.alloc, "/v1/models/{s}", .{enc});
        defer self.alloc.free(path);
        return self.requestJson(.DELETE, path, null);
    }

    /// Full-duplex WebSocket (GET /v1/stream). Unlike a browser
    /// WebSocket, this CAN set the Authorization header, so it
    /// works with a keyed server too.
    pub fn connectStream(self: *Client) !Stream {
        return Stream.connect(self);
    }
};

/// WebSocket frame header, parsed from the first 2 (+ext) bytes.
/// Pure — unit-tested below.
pub const FrameHeader = struct {
    fin: bool,
    opcode: u4,
    len: u64,
    masked: bool,
    header_len: usize,

    pub fn parse(bytes: []const u8) ?FrameHeader {
        if (bytes.len < 2) return null;
        const fin = bytes[0] & 0x80 != 0;
        const opcode: u4 = @intCast(bytes[0] & 0x0F);
        const masked = bytes[1] & 0x80 != 0;
        var len: u64 = bytes[1] & 0x7F;
        var header_len: usize = 2;
        if (len == 126) {
            if (bytes.len < 4) return null;
            len = (@as(u64, bytes[2]) << 8) | bytes[3];
            header_len = 4;
        } else if (len == 127) {
            if (bytes.len < 10) return null;
            len = 0;
            for (bytes[2..10]) |b| len = (len << 8) | b;
            header_len = 10;
        }
        return .{ .fin = fin, .opcode = opcode, .len = len, .masked = masked, .header_len = header_len };
    }
};

/// Encode one client frame header (always masked, FIN set).
/// Pure — unit-tested below.
pub fn encodeFrameHeader(alloc: std.mem.Allocator, opcode: u4, len: u64, mask: [4]u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.append(alloc, 0x80 | @as(u8, opcode));
    if (len < 126) {
        try out.append(alloc, 0x80 | @as(u8, @intCast(len)));
    } else if (len < 65536) {
        try out.append(alloc, 0x80 | 126);
        try out.append(alloc, @intCast(len >> 8));
        try out.append(alloc, @intCast(len & 0xFF));
    } else {
        try out.append(alloc, 0x80 | 127);
        for (0..8) |i| try out.append(alloc, @intCast((len >> @intCast(56 - 8 * i)) & 0xFF));
    }
    try out.appendSlice(alloc, &mask);
    return out.toOwnedSlice(alloc);
}

/// The Sec-WebSocket-Accept value for a key (RFC 6455 §4.2.2).
/// Pure — unit-tested against the RFC's example vector.
pub fn wsAcceptKey(alloc: std.mem.Allocator, key: []const u8) ![]u8 {
    const guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    var h = std.crypto.hash.Sha1.init(.{});
    h.update(key);
    h.update(guid);
    var digest: [std.crypto.hash.Sha1.digest_length]u8 = undefined;
    h.final(&digest);
    const enc_len = std.base64.standard.Encoder.calcSize(digest.len);
    const out = try alloc.alloc(u8, enc_len);
    _ = std.base64.standard.Encoder.encode(out, &digest);
    return out;
}

pub const StreamEvent = union(enum) {
    json: std.json.Parsed(std.json.Value),
    audio: []u8,
    close: void,

    pub fn deinit(self: *StreamEvent, alloc: std.mem.Allocator) void {
        switch (self.*) {
            .json => |*p| p.deinit(),
            .audio => |b| alloc.free(b),
            .close => {},
        }
        self.* = undefined;
    }
};

/// Minimal raw-socket WebSocket client for GET /v1/stream.
/// Server messages: {"type": "ready", "conversation_id"},
/// {"type": "partial"|"final", "text"}, {"type": "reply", ...},
/// {"type": "interrupted", "discarded"},
/// {"type": "error", "message"}; binary frames are s16 PCM
/// (24 kHz mono, 10 ms = 480 bytes). The client sends binary PCM
/// audio and JSON controls.
pub const Stream = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    client: *Client,
    stream: std.Io.net.Stream,
    reader: std.Io.net.Stream.Reader,
    reader_buf: []u8,
    writer: std.Io.net.Stream.Writer,
    writer_buf: []u8,
    frag: std.ArrayList(u8) = .empty,
    frag_opcode: u4 = 0,
    closed: bool = false,

    pub fn connect(client: *Client) !Stream {
        const alloc = client.alloc;
        const uri = try std.Uri.parse(client.base_url);
        var host_buf: [std.Io.net.HostName.max_len]u8 = undefined;
        const host = try std.Io.net.HostName.fromUri(uri, &host_buf);
        const port = uri.port orelse 80;
        const host_owned = try alloc.dupe(u8, host.bytes);
        defer alloc.free(host_owned);
        const addr = try std.Io.net.IpAddress.resolve(client.io, host_owned, port);
        const stream = try addr.connect(client.io, .{ .mode = .stream });
        errdefer stream.close(client.io);

        var key_raw: [16]u8 = undefined;
        client.io.random(&key_raw);
        const key_len = std.base64.standard.Encoder.calcSize(key_raw.len);
        const key = try alloc.alloc(u8, key_len);
        defer alloc.free(key);
        _ = std.base64.standard.Encoder.encode(key, &key_raw);

        var req: std.ArrayList(u8) = .empty;
        defer req.deinit(alloc);
        {
            const head = try std.fmt.allocPrint(alloc,
                "GET /v1/stream HTTP/1.1\r\nHost: {s}:{d}\r\n" ++
                    "Upgrade: websocket\r\nConnection: Upgrade\r\n" ++
                    "Sec-WebSocket-Key: {s}\r\nSec-WebSocket-Version: 13\r\n",
                .{ host_owned, port, key });
            defer alloc.free(head);
            try req.appendSlice(alloc, head);
        }
        if (client.api_key) |k| {
            const auth = try std.fmt.allocPrint(alloc, "Authorization: Bearer {s}\r\n", .{k});
            defer alloc.free(auth);
            try req.appendSlice(alloc, auth);
        }
        try req.appendSlice(alloc, "\r\n");

        const reader_buf = try alloc.alloc(u8, 8192);
        errdefer alloc.free(reader_buf);
        const writer_buf = try alloc.alloc(u8, 8192);
        errdefer alloc.free(writer_buf);
        var reader = stream.reader(client.io, reader_buf);
        var writer = stream.writer(client.io, writer_buf);
        try writer.interface.writeAll(req.items);
        try writer.interface.flush();

        // Read headers up to the blank line.
        var head: std.ArrayList(u8) = .empty;
        defer head.deinit(alloc);
        while (true) {
            // takeDelimiterExclusive leaves the delimiter itself
            // buffered — toss it, or the next call returns an
            // empty line and the loop ends after the status line.
            const line = try reader.interface.takeDelimiterExclusive('\n');
            reader.interface.toss(1);
            try head.appendSlice(alloc, line);
            try head.append(alloc, '\n');
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (trimmed.len == 0) break;
            if (head.items.len > 16384) return error.WebsocketFailed;
        }
        const head_text = head.items;
        if (!std.mem.startsWith(u8, head_text, "HTTP/1.1 101") and
            !std.mem.startsWith(u8, head_text, "HTTP/1.0 101"))
            return error.WebsocketFailed;
        const expect = try wsAcceptKey(alloc, key);
        defer alloc.free(expect);
        var accept_ok = false;
        var lines = std.mem.splitScalar(u8, head_text, '\n');
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (std.ascii.startsWithIgnoreCase(trimmed, "sec-websocket-accept:")) {
                const value = std.mem.trim(u8, trimmed["sec-websocket-accept:".len..], " \t\r");
                if (std.mem.eql(u8, value, expect)) accept_ok = true;
            }
        }
        if (!accept_ok) return error.WebsocketFailed;

        return .{
            .alloc = alloc,
            .io = client.io,
            .client = client,
            .stream = stream,
            .reader = reader,
            .reader_buf = reader_buf,
            .writer = writer,
            .writer_buf = writer_buf,
        };
    }

    pub fn deinit(self: *Stream) void {
        self.close();
        self.frag.deinit(self.alloc);
        self.alloc.free(self.reader_buf);
        self.alloc.free(self.writer_buf);
        self.* = undefined;
    }

    fn sendFrame(self: *Stream, opcode: u4, payload: []const u8) !void {
        var mask: [4]u8 = undefined;
        self.io.random(&mask);
        const head = try encodeFrameHeader(self.alloc, opcode, payload.len, mask);
        defer self.alloc.free(head);
        try self.writer.interface.writeAll(head);
        // Mask in 4 KB pieces so a long audio frame needs no copy.
        var off: usize = 0;
        var buf: [4096]u8 = undefined;
        while (off < payload.len) {
            const take = @min(payload.len - off, buf.len);
            for (buf[0..take], 0..) |*b, i| b.* = payload[off + i] ^ mask[(off + i) % 4];
            try self.writer.interface.writeAll(buf[0..take]);
            off += take;
        }
        try self.writer.interface.flush();
    }

    /// Send s16le 24 kHz mono audio, in <= 4 KB frames.
    pub fn sendAudio(self: *Stream, pcm: []const i16) !void {
        if (self.closed) return error.WebsocketFailed;
        const bytes = std.mem.sliceAsBytes(pcm);
        var off: usize = 0;
        while (off < bytes.len) {
            const take = @min(bytes.len - off, 4096);
            try self.sendFrame(0x2, bytes[off .. off + take]);
            off += take;
        }
    }

    pub fn sendText(self: *Stream, text: []const u8) !void {
        if (self.closed) return error.WebsocketFailed;
        const esc = try jsonEscape(self.alloc, text);
        defer self.alloc.free(esc);
        const msg = try std.fmt.allocPrint(self.alloc, "{{\"type\": \"text\", \"text\": \"{s}\"}}", .{esc});
        defer self.alloc.free(msg);
        try self.sendFrame(0x1, msg);
    }

    pub fn interrupt(self: *Stream) !void {
        if (self.closed) return error.WebsocketFailed;
        try self.sendFrame(0x1, "{\"type\": \"interrupt\"}");
    }

    pub fn close(self: *Stream) void {
        if (self.closed) return;
        self.closed = true;
        self.sendFrame(0x8, "") catch {};
        self.stream.close(self.io);
    }

    fn deliver(self: *Stream, opcode: u4, payload: []u8) !StreamEvent {
        switch (opcode) {
            0x1 => {
                const parsed = std.json.parseFromSlice(std.json.Value, self.alloc, payload, .{}) catch {
                    self.alloc.free(payload);
                    const msg = try std.fmt.allocPrint(
                        self.alloc,
                        "{{\"type\": \"error\", \"message\": \"unparsable server message\"}}",
                        .{},
                    );
                    const p2 = try std.json.parseFromSlice(std.json.Value, self.alloc, msg, .{});
                    self.alloc.free(msg);
                    return .{ .json = p2 };
                };
                self.alloc.free(payload);
                return .{ .json = parsed };
            },
            0x2 => return .{ .audio = payload },
            else => {
                self.alloc.free(payload);
                const msg = try std.fmt.allocPrint(
                    self.alloc,
                    "{{\"type\": \"error\", \"message\": \"unknown opcode {d}\"}}",
                    .{opcode},
                );
                const parsed = try std.json.parseFromSlice(std.json.Value, self.alloc, msg, .{});
                self.alloc.free(msg);
                return .{ .json = parsed };
            },
        }
    }

    /// Block for one server message. Server pings are answered
    /// with a pong automatically.
    pub fn recv(self: *Stream) !StreamEvent {
        if (self.closed) return .{ .close = {} };
        while (true) {
            const first = try self.reader.interface.takeArray(2);
            const b0 = first[0];
            const b1 = first[1];
            const fin = b0 & 0x80 != 0;
            const opcode: u4 = @intCast(b0 & 0x0F);
            const masked = b1 & 0x80 != 0;
            var len: u64 = b1 & 0x7F;
            if (len == 126) {
                const ext = try self.reader.interface.takeArray(2);
                len = (@as(u64, ext[0]) << 8) | ext[1];
            } else if (len == 127) {
                const ext = try self.reader.interface.takeArray(8);
                len = 0;
                for (ext) |b| len = (len << 8) | b;
            }
            var payload: []u8 = undefined;
            if (masked) {
                const mask = try self.reader.interface.takeArray(4);
                const m = [4]u8{ mask[0], mask[1], mask[2], mask[3] };
                payload = try self.reader.interface.readAllocAll(self.alloc, @intCast(len));
                for (payload, 0..) |*b, i| b.* ^= m[i % 4];
            } else {
                payload = try self.reader.interface.readAllocAll(self.alloc, @intCast(len));
            }
            if (opcode == 0x9) { // ping -> pong
                try self.sendFrame(0xA, payload);
                self.alloc.free(payload);
                continue;
            }
            if (opcode == 0x8) { // close
                self.alloc.free(payload);
                self.closed = true;
                return .{ .close = {} };
            }
            if (opcode == 0x0) { // continuation
                try self.frag.appendSlice(self.alloc, payload);
                self.alloc.free(payload);
                if (!fin) continue;
                const data = try self.frag.toOwnedSlice(self.alloc);
                const op = self.frag_opcode;
                return self.deliver(op, data);
            }
            if (!fin) {
                self.frag.clearRetainingCapacity();
                try self.frag.appendSlice(self.alloc, payload);
                self.frag_opcode = opcode;
                self.alloc.free(payload);
                continue;
            }
            return self.deliver(opcode, payload);
        }
    }
};

test "client: joinUrl trims the base slash" {
    const alloc = std.testing.allocator;
    const u = try joinUrl(alloc, "http://127.0.0.1:8080/", "/v1/health");
    defer alloc.free(u);
    try std.testing.expectEqualStrings("http://127.0.0.1:8080/v1/health", u);
}

test "client: urlEncodeSegment" {
    const alloc = std.testing.allocator;
    const e = try urlEncodeSegment(alloc, "a/b c?d");
    defer alloc.free(e);
    try std.testing.expectEqualStrings("a%2Fb%20c%3Fd", e);
}

test "client: jsonEscape" {
    const alloc = std.testing.allocator;
    const e = try jsonEscape(alloc, "say \"hi\"\nbye\\");
    defer alloc.free(e);
    try std.testing.expectEqualStrings("say \\\"hi\\\"\\nbye\\\\", e);
}

test "client: ErrorInfo.parse" {
    const alloc = std.testing.allocator;
    var info = ErrorInfo.parse("{\"error\": {\"code\": \"session_not_found\", \"message\": \"unknown conversation\"}}", alloc);
    defer info.deinit(alloc);
    try std.testing.expectEqualStrings("session_not_found", info.code);
    try std.testing.expectEqualStrings("unknown conversation", info.message);
    const text = try info.format(alloc, 404);
    defer alloc.free(text);
    try std.testing.expectEqualStrings("404 session_not_found: unknown conversation", text);
    var bare = ErrorInfo.parse("not json", alloc);
    defer bare.deinit(alloc);
    try std.testing.expectEqualStrings("not json", bare.message);
}

test "client: NdjsonLines skips blanks" {
    var it = NdjsonLines.init("{\"type\":\"partial\"}\n\n{\"type\":\"final\",\"text\":\"hi\"}\n");
    try std.testing.expectEqualStrings("{\"type\":\"partial\"}", it.next().?);
    try std.testing.expectEqualStrings("{\"type\":\"final\",\"text\":\"hi\"}", it.next().?);
    try std.testing.expect(it.next() == null);
    var it2 = NdjsonLines.init("");
    try std.testing.expect(it2.next() == null);
}

test "client: FrameHeader.parse short and extended" {
    const h1 = FrameHeader.parse(&.{ 0x81, 0x05 }).?;
    try std.testing.expect(h1.fin and h1.opcode == 0x1 and h1.len == 5 and !h1.masked and h1.header_len == 2);
    const h2 = FrameHeader.parse(&.{ 0x82, 0xFE, 0x10, 0x00 }).?;
    try std.testing.expect(h2.opcode == 0x2 and h2.len == 0x1000 and h2.header_len == 4);
    const h3 = FrameHeader.parse(&.{ 0x81, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0x2A }).?;
    try std.testing.expect(h3.len == 42 and h3.header_len == 10);
    try std.testing.expect(FrameHeader.parse(&.{0x81}) == null);
}

test "client: encodeFrameHeader round-trips through parse" {
    const alloc = std.testing.allocator;
    const mask = [4]u8{ 1, 2, 3, 4 };
    const head = try encodeFrameHeader(alloc, 0x2, 70000, mask);
    defer alloc.free(head);
    const parsed = FrameHeader.parse(head).?;
    try std.testing.expect(parsed.fin and parsed.opcode == 0x2 and parsed.len == 70000 and parsed.masked);
    try std.testing.expectEqualSlices(u8, &mask, head[head.len - 4 ..]);
}

test "client: wsAcceptKey matches the RFC 6455 example" {
    // RFC 6455 §1.3: key "dGhlIHNhbXBsZSBub25jZQ==" accepts as
    // "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=".
    const alloc = std.testing.allocator;
    const accept = try wsAcceptKey(alloc, "dGhlIHNhbXBsZSBub25jZQ==");
    defer alloc.free(accept);
    try std.testing.expectEqualStrings("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", accept);
}

test "client: init rejects https and bad urls" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    try std.testing.expectError(error.TlsUnsupported, Client.init(alloc, io, "https://127.0.0.1:8080", null));
    try std.testing.expectError(error.BadUrl, Client.init(alloc, io, "not a url", null));
}
