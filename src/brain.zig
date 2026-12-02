//! BrainLink: one interface any LLM or AI agent plugs into.
//!
//! The conversation engine never knows which brain is behind the
//! interface — local LLM, cloud LLM over HTTP, or a custom in-process
//! agent all speak the same `Brain` vtable: a prompt in, streamed
//! reply chunks out (via `on_chunk`), full reply text returned.
//!
//! Transports:
//! - `MockBrain` — scripted replies for tests and demos. No network.
//! - `HttpBrain` — OpenAI-compatible chat completions (`POST
//!   /v1/chat/completions`, `stream: true`, SSE `data:` deltas).
//!   The HTTP sender is pluggable (`Sender`): the real one is
//!   `StdHttpSender` (std.http over a real socket); tests use
//!   `TestSender` (canned bytes) or a real loopback server. The
//!   brain key is environment-only (`SANDO_BRAIN_API_KEY`, read by
//!   `oneapi.readBrainApiKey`): when set, `HttpBrain` sends
//!   `Authorization: Bearer <key>`; when unset, no header is sent
//!   and it only talks to a local or otherwise unauthenticated
//!   OpenAI-compatible endpoint. The key never appears in a config
//!   file (the parser rejects `api_key` under `[brain]`), a CLI
//!   flag, a log line, or an error message.
//! - `AgentBrain` — an in-process host callback. The host owns
//!   cancellation and streaming: it may call `on_chunk` as it
//!   produces text and returns the full reply.
//!
//! Cancellation: `reply` takes an optional atomic flag. A brain
//! checks it between chunks and returns `error.Cancelled` when
//! set — that is how a barge-in stops a reply mid-stream. Atomic
//! so any thread can set it while the brain streams (Fix 6).
//! The caller owns the returned reply slice (allocated with the
//! `alloc` passed to `reply`).

const std = @import("std");
const persona = @import("persona.zig");

/// One streamed reply chunk. The chunk is borrowed: a handler that
/// keeps it must copy it before returning.
pub const ChunkFn = *const fn (ctx: *anyopaque, chunk: []const u8) anyerror!void;

/// Raw response bytes, delivered incrementally as they arrive from
/// the transport. Used by `Sender` so the SSE parser sees the body
/// in network-sized pieces, not one buffered blob.
pub const BytesFn = *const fn (ctx: *anyopaque, bytes: []const u8) anyerror!void;

/// A brain: any LLM or agent behind one interface.
pub const Brain = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// Stream the reply for `prompt`. Chunks arrive via
        /// `on_chunk` as they are produced; the full reply text is
        /// returned (owned by the caller, allocated with `alloc`).
        /// `system_prompt`, when non-null, is the resolved system
        /// prompt for this turn (the session override, else the
        /// built-in Sando persona) — passed separately from the
        /// prompt so a structured brain can send it as a real
        /// `system` message instead of text baked into the user
        /// turn. Text brains (mock, agent) re-prepend it, so what
        /// they see is byte-identical to the old flat prompt.
        /// `cancel`, when non-null, is an atomic flag polled
        /// between chunks: when it becomes true the brain stops
        /// and returns `error.Cancelled`. Atomic so any thread —
        /// the TTS worker, the server's interrupt path — can set
        /// it while the brain streams (Fix 6).
        reply: *const fn (
            ptr: *anyopaque,
            alloc: std.mem.Allocator,
            io: std.Io,
            prompt: []const u8,
            system_prompt: ?[]const u8,
            cancel: ?*const std.atomic.Value(bool),
            chunk_ctx: *anyopaque,
            on_chunk: ChunkFn,
        ) anyerror![]const u8,
        name: *const fn (ptr: *anyopaque) []const u8,
        /// Free internal allocations only — never the brain struct
        /// itself (the caller owns it).
        deinit: *const fn (ptr: *anyopaque, alloc: std.mem.Allocator) void,
    };

    pub fn reply(
        self: Brain,
        alloc: std.mem.Allocator,
        io: std.Io,
        prompt: []const u8,
        system_prompt: ?[]const u8,
        cancel: ?*const std.atomic.Value(bool),
        chunk_ctx: *anyopaque,
        on_chunk: ChunkFn,
    ) anyerror![]const u8 {
        return self.vtable.reply(self.ptr, alloc, io, prompt, system_prompt, cancel, chunk_ctx, on_chunk);
    }

    pub fn brainName(self: Brain) []const u8 {
        return self.vtable.name(self.ptr);
    }

    pub fn deinit(self: Brain, alloc: std.mem.Allocator) void {
        self.vtable.deinit(self.ptr, alloc);
    }
};

/// Accumulates streamed chunks into one owned reply while forwarding
/// each chunk to the outer callback. Used by brains whose transport
/// delivers chunks but whose caller also wants the full text.
pub const Collector = struct {
    alloc: std.mem.Allocator,
    list: std.ArrayList(u8) = .empty,
    outer_ctx: ?*anyopaque = null,
    outer_fn: ?ChunkFn = null,

    pub fn init(alloc: std.mem.Allocator, outer_ctx: ?*anyopaque, outer_fn: ?ChunkFn) Collector {
        return .{ .alloc = alloc, .outer_ctx = outer_ctx, .outer_fn = outer_fn };
    }

    pub fn deinit(self: *Collector) void {
        self.list.deinit(self.alloc);
        self.* = undefined;
    }

    pub fn collect(self: *Collector, chunk: []const u8) !void {
        try self.list.appendSlice(self.alloc, chunk);
        if (self.outer_fn) |f| try f(self.outer_ctx.?, chunk);
    }

    pub fn toOwned(self: *Collector) ![]const u8 {
        return self.list.toOwnedSlice(self.alloc);
    }
};

/// `Collector.collect` as a `ChunkFn`.
pub fn collectorChunk(ctx: *anyopaque, chunk: []const u8) anyerror!void {
    const c: *Collector = @ptrCast(@alignCast(ctx));
    try c.collect(chunk);
}

// ---------------------------------------------------------------------------
// MockBrain — scripted replies, no network.
// ---------------------------------------------------------------------------

/// Scripted replies for tests and demos. Keyword matching runs
/// against the LAST user turn in the prompt (history never hijacks
/// the match). Replies stream word by word so the streaming path is
/// exercised exactly like a real brain's.
///
/// The replies follow the Sando persona (persona.zig): natural,
/// free-flowing, a real person talking — never stiff
/// assistant-speak. The Koloqua replies below are VERBATIM dataset
/// sentences and stay exactly as attested.
pub const MockBrain = struct {
    rules: []const Rule = &default_rules,
    default_reply: []const u8 = default_reply_text,

    pub const Rule = struct { needle: []const u8, reply: []const u8 };

    pub const default_reply_text = "I hear you. So what's on your mind?";

    pub const default_rules = [_]Rule{
        .{ .needle = "joke", .reply = "Why did the developer go broke? Because he used up all his cache." },
        .{ .needle = "what can you do", .reply = "Oh, plenty. I listen, I talk back, I speak English and I'm picking up Koloqua. Try me, ask me anything." },
        .{ .needle = "hello", .reply = "Hey! Good to hear you. What's going on?" },
        .{ .needle = "thank", .reply = "Anytime. You know where to find me." },
        // Koloqua replies (Phase 4): each reply is a VERBATIM
        // dataset response, cited by id. The mock brain has no
        // Koloqua generative ability — outside these scripted
        // replies it answers in English. Rules are checked in
        // order, after the English rules above.
        .{ .needle = "de go", .reply = "I de go." }, // koloqua_00043
        .{ .needle = "fini", .reply = "They fini fool we pekin them." }, // koloqua_00005
        .{ .needle = "give me", .reply = "Give me, yah." }, // koloqua_00110
        .{ .needle = "that man", .reply = "That man na come o." }, // koloqua_00109
        .{ .needle = "proverb", .reply = "Your house won't sell you, the street can't buy you." }, // koloqua_00150
    };

    pub fn asBrain(self: *MockBrain) Brain {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable = Brain.VTable{
        .reply = replyImpl,
        .name = nameImpl,
        .deinit = deinitImpl,
    };

    fn nameImpl(_: *anyopaque) []const u8 {
        return "mock";
    }

    fn deinitImpl(_: *anyopaque, _: std.mem.Allocator) void {}

    fn replyImpl(
        ptr: *anyopaque,
        alloc: std.mem.Allocator,
        io: std.Io,
        prompt: []const u8,
        system_prompt: ?[]const u8,
        cancel: ?*const std.atomic.Value(bool),
        chunk_ctx: *anyopaque,
        on_chunk: ChunkFn,
    ) anyerror![]const u8 {
        _ = io;
        const self: *MockBrain = @ptrCast(@alignCast(ptr));
        // A text brain sees one flat prompt: the system prompt
        // rides at the top, exactly as renderPrompt wrote it
        // before the split — so the mock's replies are
        // byte-identical to before, whatever the caller passes.
        const full: []const u8 = if (system_prompt) |sp| try std.fmt.allocPrint(alloc, "{s}\n{s}", .{ sp, prompt }) else prompt;
        defer if (system_prompt != null) alloc.free(full);
        const reply = self.pickReply(alloc, full) catch |err| return err;
        defer alloc.free(reply);
        // Stream word by word; the joined chunks equal the reply.
        var it = std.mem.splitScalar(u8, reply, ' ');
        var first = true;
        while (it.next()) |word| {
            if (cancel) |c| {
                if (c.load(.acquire)) return error.Cancelled;
            }
            if (first) {
                try on_chunk(chunk_ctx, word);
                first = false;
            } else {
                // The space belongs to the chunk that follows it, so
                // concatenating every chunk reproduces the reply.
                const piece = try std.fmt.allocPrint(alloc, " {s}", .{word});
                defer alloc.free(piece);
                try on_chunk(chunk_ctx, piece);
            }
        }
        return try alloc.dupe(u8, reply);
    }

    /// Pick the reply for a prompt: first rule whose needle appears
    /// (case-insensitive) in the last user turn, else the default.
    fn pickReply(self: *const MockBrain, alloc: std.mem.Allocator, prompt: []const u8) ![]const u8 {
        const last_user = lastUserTurn(prompt);
        const lower = try std.ascii.allocLowerString(alloc, last_user);
        defer alloc.free(lower);
        for (self.rules) |rule| {
            if (std.mem.indexOf(u8, lower, rule.needle) != null) {
                return try alloc.dupe(u8, rule.reply);
            }
        }
        return try alloc.dupe(u8, self.default_reply);
    }
};

/// The text of the last "User: ..." line in a rendered prompt
/// (everything after the final "User: " marker, up to the next
/// newline). Falls back to the whole prompt when there is no marker
/// (a bare prompt is one user turn).
fn lastUserTurn(prompt: []const u8) []const u8 {
    var last: ?usize = null;
    var i: usize = 0;
    while (i + 6 <= prompt.len) : (i += 1) {
        if (std.mem.eql(u8, prompt[i .. i + 6], "User: ")) last = i + 6;
    }
    const start = last orelse return prompt;
    const rest = prompt[start..];
    const end = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
    return rest[0..end];
}

// ---------------------------------------------------------------------------
// AgentBrain — an in-process host callback.
// ---------------------------------------------------------------------------

/// Host callback: produce the reply for `prompt`. It may stream by
/// calling `on_chunk` as it produces text (the chunks it emits are
/// what the conversation speaks sentence by sentence); it returns
/// the full reply (owned by the caller, allocated with `alloc`).
/// Host callback: produce the reply for `prompt`. `cancel` is
/// the same atomic flag the brain interface carries (Fix 6): the
/// host polls it between chunks and stops with `error.Cancelled`
/// when it becomes true, so an interruption can stop a host brain
/// mid-stream instead of waiting for the whole reply.
pub const AgentCallback = *const fn (
    ctx: *anyopaque,
    alloc: std.mem.Allocator,
    prompt: []const u8,
    cancel: ?*const std.atomic.Value(bool),
    chunk_ctx: *anyopaque,
    on_chunk: ChunkFn,
) anyerror![]const u8;

pub const AgentBrain = struct {
    ctx: *anyopaque,
    callback: AgentCallback,
    label: []const u8 = "agent",

    pub fn asBrain(self: *AgentBrain) Brain {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable = Brain.VTable{
        .reply = replyImpl,
        .name = nameImpl,
        .deinit = deinitImpl,
    };

    fn nameImpl(ptr: *anyopaque) []const u8 {
        const self: *AgentBrain = @ptrCast(@alignCast(ptr));
        return self.label;
    }

    fn deinitImpl(_: *anyopaque, _: std.mem.Allocator) void {}

    fn replyImpl(
        ptr: *anyopaque,
        alloc: std.mem.Allocator,
        io: std.Io,
        prompt: []const u8,
        system_prompt: ?[]const u8,
        cancel: ?*const std.atomic.Value(bool),
        chunk_ctx: *anyopaque,
        on_chunk: ChunkFn,
    ) anyerror![]const u8 {
        _ = io;
        const self: *AgentBrain = @ptrCast(@alignCast(ptr));
        // The host callback takes one flat prompt, so the system
        // prompt rides at the top exactly as before the split —
        // the host sees byte-identical text to the old call.
        const full: []const u8 = if (system_prompt) |sp| try std.fmt.allocPrint(alloc, "{s}\n{s}", .{ sp, prompt }) else prompt;
        defer if (system_prompt != null) alloc.free(full);
        return self.callback(self.ctx, alloc, full, cancel, chunk_ctx, on_chunk);
    }
};

// ---------------------------------------------------------------------------
// HttpBrain — OpenAI-compatible chat completions over HTTP, SSE.
// ---------------------------------------------------------------------------

/// A transport for `HttpBrain`: POST `body` to `url` and deliver the
/// response body incrementally through `on_bytes`. The real one is
/// `StdHttpSender`; tests use `TestSender` or a loopback server.
pub const Sender = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        send: *const fn (
            ptr: *anyopaque,
            alloc: std.mem.Allocator,
            io: std.Io,
            url: []const u8,
            body: []const u8,
            api_key: ?[]const u8,
            bytes_ctx: *anyopaque,
            on_bytes: BytesFn,
        ) anyerror!void,
    };

    pub fn send(
        self: Sender,
        alloc: std.mem.Allocator,
        io: std.Io,
        url: []const u8,
        body: []const u8,
        api_key: ?[]const u8,
        bytes_ctx: *anyopaque,
        on_bytes: BytesFn,
    ) anyerror!void {
        return self.vtable.send(self.ptr, alloc, io, url, body, api_key, bytes_ctx, on_bytes);
    }
};

/// The real HTTP sender: `std.http.Client`, one POST, response body
/// streamed through `on_bytes` as it arrives. When `api_key` is
/// set, it sends `Authorization: Bearer <key>`; when null, no
/// Authorization header is sent — this talks only to a local or
/// otherwise unauthenticated OpenAI-compatible endpoint.
pub const StdHttpSender = struct {
    pub fn asSender(self: *StdHttpSender) Sender {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable = Sender.VTable{ .send = sendImpl };

    fn sendImpl(
        _: *anyopaque,
        alloc: std.mem.Allocator,
        io: std.Io,
        url: []const u8,
        body: []const u8,
        api_key: ?[]const u8,
        bytes_ctx: *anyopaque,
        on_bytes: BytesFn,
    ) anyerror!void {
        const uri = try std.Uri.parse(url);
        var client = std.http.Client{ .allocator = alloc, .io = io };
        defer client.deinit();
        // The header list is built at runtime so the Authorization
        // header only exists when a key is set — never an empty
        // `Bearer ` value, and the key is never logged.
        var headers_buf: [3]std.http.Header = undefined;
        headers_buf[0] = .{ .name = "Content-Type", .value = "application/json" };
        headers_buf[1] = .{ .name = "Accept", .value = "text/event-stream" };
        var n_headers: usize = 2;
        var auth_buf: ?[]const u8 = null;
        if (api_key) |k| {
            auth_buf = try std.fmt.allocPrint(alloc, "Bearer {s}", .{k});
            headers_buf[2] = .{ .name = "Authorization", .value = auth_buf.? };
            n_headers = 3;
        }
        defer if (auth_buf) |a| alloc.free(a);
        var req = try client.request(.POST, uri, .{
            .extra_headers = headers_buf[0..n_headers],
        });
        defer req.deinit();
        req.transfer_encoding = .{ .content_length = body.len };
        var body_w = try req.sendBodyUnflushed(&.{});
        try body_w.writer.writeAll(body);
        try body_w.end();
        try req.connection.?.flush();
        var redirect_buf: [8192]u8 = undefined;
        var response = try req.receiveHead(&redirect_buf);
        if (response.head.status != .ok) return error.BrainHttpError;
        var transfer_buf: [64]u8 = undefined;
        const body_reader = response.reader(&transfer_buf);
        var chunk_buf: [4096]u8 = undefined;
        var vecs = [_][]u8{&chunk_buf};
        while (true) {
            const n = body_reader.readVec(&vecs) catch |err| switch (err) {
                error.EndOfStream => break,
                else => |e| return e,
            };
            if (n == 0) break;
            try on_bytes(bytes_ctx, chunk_buf[0..n]);
        }
    }
};

/// One chat-completions choice, streaming (`delta`) or not
/// (`message`). Unknown fields are ignored so provider extensions
/// do not break parsing.
const SseChoice = struct {
    delta: ?struct { content: ?[]const u8 = null } = null,
    message: ?struct { content: ?[]const u8 = null } = null,
};

const SseChunkJson = struct {
    choices: []SseChoice = &.{},
};

/// Incremental SSE parser. Feed it raw body bytes in any chunking;
/// complete `data:` lines are parsed as JSON and their content
/// delivered via `on_chunk`. Handles lines split across feeds,
/// `data: [DONE]`, `:ping` keepalives, and a plain (non-streaming)
/// JSON completion body (a line starting with `{`).
pub const SseParser = struct {
    alloc: std.mem.Allocator,
    line_buf: std.ArrayList(u8) = .empty,
    done: bool = false,

    pub fn init(alloc: std.mem.Allocator) SseParser {
        return .{ .alloc = alloc };
    }

    pub fn deinit(self: *SseParser) void {
        self.line_buf.deinit(self.alloc);
        self.* = undefined;
    }

    pub fn feed(self: *SseParser, bytes: []const u8, chunk_ctx: *anyopaque, on_chunk: ChunkFn) !void {
        for (bytes) |b| {
            if (self.done) return;
            if (b == '\n') {
                const line = self.line_buf.items;
                try self.handleLine(line, chunk_ctx, on_chunk);
                self.line_buf.clearRetainingCapacity();
            } else if (b != '\r') {
                try self.line_buf.append(self.alloc, b);
            }
        }
    }

    /// Flush a final line that had no trailing newline.
    pub fn finish(self: *SseParser, chunk_ctx: *anyopaque, on_chunk: ChunkFn) !void {
        if (self.done) return;
        if (self.line_buf.items.len > 0) {
            try self.handleLine(self.line_buf.items, chunk_ctx, on_chunk);
            self.line_buf.clearRetainingCapacity();
        }
    }

    fn handleLine(self: *SseParser, line: []const u8, chunk_ctx: *anyopaque, on_chunk: ChunkFn) !void {
        if (line.len == 0) return;
        if (std.mem.startsWith(u8, line, "data:")) {
            const payload = std.mem.trim(u8, line["data:".len..], " ");
            if (payload.len == 0) return;
            if (std.mem.eql(u8, payload, "[DONE]")) {
                self.done = true;
                return;
            }
            try self.emitJson(payload, chunk_ctx, on_chunk);
        } else if (line[0] == '{') {
            try self.emitJson(line, chunk_ctx, on_chunk);
        }
        // Anything else (":ping", "event:", ...) is ignored.
    }

    fn emitJson(self: *SseParser, json_text: []const u8, chunk_ctx: *anyopaque, on_chunk: ChunkFn) !void {
        const parsed = std.json.parseFromSlice(SseChunkJson, self.alloc, json_text, .{ .ignore_unknown_fields = true }) catch return error.InvalidSseData;
        defer parsed.deinit();
        const content: ?[]const u8 = blk: {
            if (parsed.value.choices.len == 0) break :blk null;
            const c = parsed.value.choices[0];
            if (c.delta) |d| {
                if (d.content) |t| break :blk t;
            }
            if (c.message) |m| {
                if (m.content) |t| break :blk t;
            }
            break :blk null;
        };
        if (content) |t| {
            if (t.len == 0) return;
            // The parsed content may borrow from the parse result's
            // arena: copy it before deinit so the chunk is safe to use.
            const owned = try self.alloc.dupe(u8, t);
            defer self.alloc.free(owned);
            try on_chunk(chunk_ctx, owned);
        }
    }
};

const ChatMessage = struct { role: []const u8, content: []const u8 };

/// Build the OpenAI-compatible chat-completions request body.
/// `system_prompt`, when present, goes first as a real
/// `{"role":"system",...}` message and the turn is the `user`
/// message; when null there is only the user message.
/// `temperature` is always sent; `max_tokens` is sent only when
/// set, so an unset value leaves the server default in place
/// (an explicit null would not). The model and message strings
/// are JSON-escaped via std.json, so quotes and newlines in the
/// prompt stay valid JSON.
pub fn buildChatRequest(
    alloc: std.mem.Allocator,
    model: []const u8,
    system_prompt: ?[]const u8,
    prompt: []const u8,
    temperature: f32,
    max_tokens: ?u32,
) ![]const u8 {
    var messages = std.ArrayList(ChatMessage).empty;
    defer messages.deinit(alloc);
    if (system_prompt) |sp| try messages.append(alloc, .{ .role = "system", .content = sp });
    try messages.append(alloc, .{ .role = "user", .content = prompt });
    const model_json = try std.json.Stringify.valueAlloc(alloc, model, .{});
    defer alloc.free(model_json);
    const messages_json = try std.json.Stringify.valueAlloc(alloc, messages.items, .{});
    defer alloc.free(messages_json);
    if (max_tokens) |mt| {
        return std.fmt.allocPrint(alloc, "{{\"model\":{s},\"messages\":{s},\"stream\":true,\"temperature\":{d},\"max_tokens\":{d}}}", .{ model_json, messages_json, temperature, mt });
    }
    return std.fmt.allocPrint(alloc, "{{\"model\":{s},\"messages\":{s},\"stream\":true,\"temperature\":{d}}}", .{ model_json, messages_json, temperature });
}

/// OpenAI-compatible chat-completions brain over `sender`.
/// `url` and `model` are borrowed (caller-owned). `api_key` is the
/// brain key from the environment only (`SANDO_BRAIN_API_KEY`);
/// when set, the sender sends `Authorization: Bearer <key>`, and
/// when null no Authorization header is sent. The key is never
/// logged, never put in a config file, and never appears in an
/// error message. `temperature` (default 0.7) and `max_tokens`
/// (null = omit, server default) come from `[brain]` in the
/// config, with the --brain-temperature / --brain-max-tokens
/// flags overriding for one run.
pub const HttpBrain = struct {
    url: []const u8,
    model: []const u8,
    api_key: ?[]const u8 = null,
    temperature: f32 = 0.7,
    max_tokens: ?u32 = null,
    sender: Sender,

    pub fn init(url: []const u8, model: []const u8, api_key: ?[]const u8, temperature: f32, max_tokens: ?u32, sender: Sender) HttpBrain {
        return .{ .url = url, .model = model, .api_key = api_key, .temperature = temperature, .max_tokens = max_tokens, .sender = sender };
    }

    pub fn asBrain(self: *HttpBrain) Brain {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable = Brain.VTable{
        .reply = replyImpl,
        .name = nameImpl,
        .deinit = deinitImpl,
    };

    fn nameImpl(_: *anyopaque) []const u8 {
        return "http";
    }

    fn deinitImpl(_: *anyopaque, _: std.mem.Allocator) void {}

    fn replyImpl(
        ptr: *anyopaque,
        alloc: std.mem.Allocator,
        io: std.Io,
        prompt: []const u8,
        system_prompt: ?[]const u8,
        cancel: ?*const std.atomic.Value(bool),
        chunk_ctx: *anyopaque,
        on_chunk: ChunkFn,
    ) anyerror![]const u8 {
        const self: *HttpBrain = @ptrCast(@alignCast(ptr));
        if (cancel) |c| {
            if (c.load(.acquire)) return error.Cancelled;
        }
        const body = try buildChatRequest(alloc, self.model, system_prompt, prompt, self.temperature, self.max_tokens);
        defer alloc.free(body);
        var collector = Collector.init(alloc, chunk_ctx, on_chunk);
        defer collector.deinit();
        var parser = SseParser.init(alloc);
        defer parser.deinit();
        var ctx = SendCtx{ .parser = &parser, .collector = &collector, .cancel = cancel };
        try self.sender.send(alloc, io, self.url, body, self.api_key, &ctx, httpBytesChunk);
        try parser.finish(&collector, collectorChunk);
        return collector.toOwned();
    }
};

const SendCtx = struct {
    parser: *SseParser,
    collector: *Collector,
    cancel: ?*const std.atomic.Value(bool),
};

/// `Sender` byte callback: check the cancel flag, then feed the SSE
/// parser (which forwards content chunks to the collector).
fn httpBytesChunk(ctx: *anyopaque, bytes: []const u8) anyerror!void {
    const c: *SendCtx = @ptrCast(@alignCast(ctx));
    if (c.cancel) |flag| {
        if (flag.load(.acquire)) return error.Cancelled;
    }
    try c.parser.feed(bytes, c.collector, collectorChunk);
}

// ---------------------------------------------------------------------------
// TestSender — canned bytes for tests (no network).
// ---------------------------------------------------------------------------

/// A sender that replays canned response bytes in order and records
/// the request it received. Test-only.
pub const TestSender = struct {
    chunks: []const []const u8,
    url_seen: ?[]const u8 = null,
    body_seen: ?[]const u8 = null,
    body_alloc: ?std.mem.Allocator = null,
    /// The brain API key the brain passed through (null = no key).
    key_seen: ?[]const u8 = null,

    pub fn asSender(self: *TestSender) Sender {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable = Sender.VTable{ .send = sendImpl };

    fn sendImpl(
        ptr: *anyopaque,
        alloc: std.mem.Allocator,
        io: std.Io,
        url: []const u8,
        body: []const u8,
        api_key: ?[]const u8,
        bytes_ctx: *anyopaque,
        on_bytes: BytesFn,
    ) anyerror!void {
        _ = io;
        const self: *TestSender = @ptrCast(@alignCast(ptr));
        self.url_seen = url;
        self.body_seen = try alloc.dupe(u8, body);
        self.body_alloc = alloc;
        self.key_seen = api_key;
        for (self.chunks) |c| try on_bytes(bytes_ctx, c);
    }

    /// Free the recorded request body (call at the end of the test).
    pub fn deinit(self: *TestSender) void {
        if (self.body_seen) |b| {
            if (self.body_alloc) |a| a.free(b);
        }
        self.body_seen = null;
        self.body_alloc = null;
    }
};

test "mock brain streams scripted replies word by word" {
    const alloc = std.testing.allocator;
    var mock = MockBrain{};
    const b = mock.asBrain();
    try std.testing.expectEqualStrings("mock", b.brainName());

    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    const reply = try b.reply(alloc, std.testing.io, "User: tell me a joke\nAssistant:", null, null, &collector, collectorChunk);
    defer alloc.free(reply);
    try std.testing.expect(std.mem.indexOf(u8, reply, "cache") != null);
    // The joined chunks equal the reply exactly.
    try std.testing.expectEqualStrings(reply, collector.list.items);

    // Default reply for an unmatched prompt.
    var collector2 = Collector.init(alloc, null, null);
    defer collector2.deinit();
    const reply2 = try b.reply(alloc, std.testing.io, "User: zqxj vbnm\nAssistant:", null, null, &collector2, collectorChunk);
    defer alloc.free(reply2);
    try std.testing.expectEqualStrings(MockBrain.default_reply_text, reply2);
}

test "mock brain matches the last user turn, not history" {
    const alloc = std.testing.allocator;
    var mock = MockBrain{};
    const b = mock.asBrain();
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    // History mentions a joke; the current turn does not.
    const prompt = "You are Sando.\nUser: tell me a joke\nAssistant: Why did the developer go broke? Because he used up all his cache.\nUser: what can you do\nAssistant:";
    const reply = try b.reply(alloc, std.testing.io, prompt, null, null, &collector, collectorChunk);
    defer alloc.free(reply);
    try std.testing.expect(std.mem.indexOf(u8, reply, "picking up Koloqua") != null);
}

test "mock brain replies never say the stiff lines" {
    // Every scripted reply follows the persona: no banned phrase.
    try std.testing.expect(!persona.containsBannedPhrase(MockBrain.default_reply_text));
    for (MockBrain.default_rules) |rule| {
        try std.testing.expect(!persona.containsBannedPhrase(rule.reply));
    }
}

test "mock brain stops on cancel" {
    const alloc = std.testing.allocator;
    var mock = MockBrain{};
    const b = mock.asBrain();
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    var cancelled = std.atomic.Value(bool).init(true);
    try std.testing.expectError(error.Cancelled, b.reply(alloc, std.testing.io, "User: hello\nAssistant:", null, &cancelled, &collector, collectorChunk));
}

test "cancel set from another thread stops a streaming brain" {
    const alloc = std.testing.allocator;
    // A long reply (20,000 words) so the brain streams long enough
    // for a second thread to set the flag mid-stream. With a plain
    // bool this is a data race; the atomic makes it safe.
    const long = try alloc.alloc(u8, 20_000 * 5);
    defer alloc.free(long);
    for (0..20_000) |i| @memcpy(long[i * 5 ..][0..5], "word ");
    var mock = MockBrain{ .default_reply = long };
    const b = mock.asBrain();
    var cancelled = std.atomic.Value(bool).init(false);
    const Setter = struct {
        fn run(flag: *std.atomic.Value(bool)) void {
            std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake) catch {};
            flag.store(true, .release);
        }
    };
    const setter = try std.Thread.spawn(.{}, Setter.run, .{&cancelled});
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    // "xyzzy" matches no rule, so the brain streams default_reply
    // (the 20,000-word text) instead of a short scripted reply.
    const result = b.reply(alloc, std.testing.io, "User: xyzzy\nAssistant:", null, &cancelled, &collector, collectorChunk);
    setter.join();
    try std.testing.expectError(error.Cancelled, result);
}

test "sse parser handles split feeds, done marker and keepalives" {
    const alloc = std.testing.allocator;
    var parser = SseParser.init(alloc);
    defer parser.deinit();
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();

    // One event split mid-JSON across two feeds, a keepalive, then [DONE].
    try parser.feed("data: {\"choices\":[{\"delta\":{\"con", &collector, collectorChunk);
    try parser.feed("tent\":\"Hel", &collector, collectorChunk);
    try parser.feed("lo\"}}]}\n\n:ping\n\ndata: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\ndata: [DONE]\n\n", &collector, collectorChunk);
    try parser.finish(&collector, collectorChunk);
    try std.testing.expectEqualStrings("Hello world", collector.list.items);
    try std.testing.expect(parser.done);
}

test "sse parser accepts a plain json completion body" {
    const alloc = std.testing.allocator;
    var parser = SseParser.init(alloc);
    defer parser.deinit();
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    try parser.feed("{\"choices\":[{\"message\":{\"content\":\"plain reply\"}}]}", &collector, collectorChunk);
    try parser.finish(&collector, collectorChunk);
    try std.testing.expectEqualStrings("plain reply", collector.list.items);
}

test "sse parser rejects a malformed data line" {
    const alloc = std.testing.allocator;
    var parser = SseParser.init(alloc);
    defer parser.deinit();
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    try std.testing.expectError(error.InvalidSseData, parser.feed("data: not json at all\n", &collector, collectorChunk));
}

test "http brain sends an openai-compatible request and streams the reply" {
    const alloc = std.testing.allocator;
    var sender = TestSender{
        .chunks = &.{
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\ndata: [DONE]\n\n",
        },
    };
    defer sender.deinit();
    var http = HttpBrain.init("http://127.0.0.1:18099/v1/chat/completions", "local-model", null, 0.7, null, sender.asSender());
    const b = http.asBrain();
    try std.testing.expectEqualStrings("http", b.brainName());

    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    const reply = try b.reply(alloc, std.testing.io, "User: hello\nAssistant:", null, null, &collector, collectorChunk);
    defer alloc.free(reply);
    try std.testing.expectEqualStrings("Hello", reply);
    try std.testing.expectEqualStrings("Hello", collector.list.items);

    // The request it sent is OpenAI-compatible JSON.
    try std.testing.expectEqualStrings("http://127.0.0.1:18099/v1/chat/completions", sender.url_seen.?);
    const body = sender.body_seen.?;
    try std.testing.expect(std.mem.indexOf(u8, body, "\"model\":\"local-model\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"stream\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"role\":\"user\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "hello") != null);
}

test "http brain sends bearer key when set, omits it when unset" {
    const alloc = std.testing.allocator;
    const sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: [DONE]\n\n";

    var sender = TestSender{ .chunks = &.{sse} };
    defer sender.deinit();
    var http = HttpBrain.init("http://127.0.0.1:18099/v1/chat/completions", "local-model", "test-key-123", 0.7, null, sender.asSender());
    const b = http.asBrain();
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    const reply = try b.reply(alloc, std.testing.io, "User: hello\nAssistant:", null, null, &collector, collectorChunk);
    defer alloc.free(reply);
    try std.testing.expectEqualStrings("Hi", reply);
    // The key reached the transport — and only the key, never
    // anything else about it.
    try std.testing.expectEqualStrings("test-key-123", sender.key_seen.?);

    // No key: the transport sees null, so no Authorization header
    // is sent and local Ollama keeps working.
    var sender2 = TestSender{ .chunks = &.{sse} };
    defer sender2.deinit();
    var http2 = HttpBrain.init("http://127.0.0.1:18099/v1/chat/completions", "local-model", null, 0.7, null, sender2.asSender());
    const b2 = http2.asBrain();
    var collector2 = Collector.init(alloc, null, null);
    defer collector2.deinit();
    const reply2 = try b2.reply(alloc, std.testing.io, "User: hello\nAssistant:", null, null, &collector2, collectorChunk);
    defer alloc.free(reply2);
    try std.testing.expectEqualStrings("Hi", reply2);
    try std.testing.expect(sender2.key_seen == null);
}

test "buildChatRequest puts the system prompt first, then the user turn" {
    const alloc = std.testing.allocator;
    // System message first, temperature and max_tokens present.
    const body = try buildChatRequest(alloc, "gpt-4o-mini", "You are Sando.", "User: hello\nAssistant:", 0.3, 50);
    defer alloc.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"model\":\"gpt-4o-mini\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"role\":\"system\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"content\":\"You are Sando.\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"role\":\"user\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"temperature\":0.3") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"max_tokens\":50") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"stream\":true") != null);
    // The system message comes before the user message.
    try std.testing.expect(std.mem.indexOf(u8, body, "\"role\":\"system\"").? < std.mem.indexOf(u8, body, "\"role\":\"user\"").?);
    // The body is valid JSON with the messages in order.
    const ChatBody = struct {
        model: []const u8,
        messages: []struct { role: []const u8, content: []const u8 },
        stream: bool,
        temperature: f32,
        max_tokens: ?u32 = null,
    };
    var parsed = try std.json.parseFromSlice(ChatBody, alloc, body, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("system", parsed.value.messages[0].role);
    try std.testing.expectEqualStrings("user", parsed.value.messages[1].role);
    try std.testing.expectEqual(@as(f32, 0.3), parsed.value.temperature);
    try std.testing.expectEqual(@as(?u32, 50), parsed.value.max_tokens);

    // No system prompt, no max_tokens: only the user message, and
    // max_tokens is omitted entirely (not null) so the server
    // default applies.
    const body2 = try buildChatRequest(alloc, "local-model", null, "User: hello\nAssistant:", 0.7, null);
    defer alloc.free(body2);
    try std.testing.expect(std.mem.indexOf(u8, body2, "\"role\":\"system\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, body2, "\"temperature\":0.7") != null);
    try std.testing.expect(std.mem.indexOf(u8, body2, "max_tokens") == null);
    var parsed2 = try std.json.parseFromSlice(ChatBody, alloc, body2, .{});
    defer parsed2.deinit();
    try std.testing.expectEqual(@as(usize, 1), parsed2.value.messages.len);
    try std.testing.expect(parsed2.value.max_tokens == null);

    // Quotes and newlines in the prompt stay valid JSON.
    const body3 = try buildChatRequest(alloc, "local-model", "Say \"hi\".", "User: he said \"yo\"\nAssistant:", 1, null);
    defer alloc.free(body3);
    var parsed3 = try std.json.parseFromSlice(ChatBody, alloc, body3, .{});
    defer parsed3.deinit();
    try std.testing.expectEqualStrings("Say \"hi\".", parsed3.value.messages[0].content);
    try std.testing.expectEqualStrings("User: he said \"yo\"\nAssistant:", parsed3.value.messages[1].content);
}

test "http brain request body carries system message, temperature, max_tokens" {
    const alloc = std.testing.allocator;
    const sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: [DONE]\n\n";

    var sender = TestSender{ .chunks = &.{sse} };
    defer sender.deinit();
    var http = HttpBrain.init("http://127.0.0.1:18099/v1/chat/completions", "gpt-4o-mini", null, 0.3, 50, sender.asSender());
    const b = http.asBrain();
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    const reply = try b.reply(alloc, std.testing.io, "User: hello\nAssistant:", "You are a pirate.", null, &collector, collectorChunk);
    defer alloc.free(reply);
    try std.testing.expectEqualStrings("Hi", reply);
    const body = sender.body_seen.?;
    try std.testing.expect(std.mem.indexOf(u8, body, "\"role\":\"system\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"content\":\"You are a pirate.\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"temperature\":0.3") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"max_tokens\":50") != null);

    // Defaults: temperature 0.7, no max_tokens, no system message.
    var sender2 = TestSender{ .chunks = &.{sse} };
    defer sender2.deinit();
    var http2 = HttpBrain.init("http://127.0.0.1:18099/v1/chat/completions", "local-model", null, 0.7, null, sender2.asSender());
    const b2 = http2.asBrain();
    var collector2 = Collector.init(alloc, null, null);
    defer collector2.deinit();
    const reply2 = try b2.reply(alloc, std.testing.io, "User: hello\nAssistant:", null, null, &collector2, collectorChunk);
    defer alloc.free(reply2);
    const body2 = sender2.body_seen.?;
    try std.testing.expect(std.mem.indexOf(u8, body2, "\"temperature\":0.7") != null);
    try std.testing.expect(std.mem.indexOf(u8, body2, "max_tokens") == null);
    try std.testing.expect(std.mem.indexOf(u8, body2, "\"role\":\"system\"") == null);
}

test "mock brain behaves the same with the system prompt split out" {
    const alloc = std.testing.allocator;
    var mock = MockBrain{};
    const b = mock.asBrain();
    // The same turn, with and without the system prompt passed
    // separately, answers identically — the mock re-prepends it.
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    const reply = try b.reply(alloc, std.testing.io, "User: tell me a joke\nAssistant:", "You are a pirate. Answer like a pirate.", null, &collector, collectorChunk);
    defer alloc.free(reply);
    try std.testing.expectEqualStrings("Why did the developer go broke? Because he used up all his cache.", reply);
    var collector2 = Collector.init(alloc, null, null);
    defer collector2.deinit();
    const reply2 = try b.reply(alloc, std.testing.io, "User: tell me a joke\nAssistant:", null, null, &collector2, collectorChunk);
    defer alloc.free(reply2);
    try std.testing.expectEqualStrings(reply, reply2);
}

test "agent brain passes the host the full prompt, system prompt included" {
    const alloc = std.testing.allocator;
    const Ctx = struct {
        fn cb(ctx: *anyopaque, cb_alloc: std.mem.Allocator, prompt: []const u8, cancel: ?*const std.atomic.Value(bool), chunk_ctx: *anyopaque, on_chunk: ChunkFn) anyerror![]const u8 {
            _ = cancel;
            _ = ctx;
            // The host sees the system prompt at the top, exactly
            // as the old flat prompt wrote it.
            try std.testing.expect(std.mem.startsWith(u8, prompt, "You are a pirate.\nUser: hello\nAssistant:"));
            try on_chunk(chunk_ctx, "host reply");
            return try cb_alloc.dupe(u8, "host reply");
        }
    };
    var ctx: u8 = 0;
    var agent = AgentBrain{ .ctx = &ctx, .callback = Ctx.cb };
    const b = agent.asBrain();
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    const reply = try b.reply(alloc, std.testing.io, "User: hello\nAssistant:", "You are a pirate.", null, &collector, collectorChunk);
    defer alloc.free(reply);
    try std.testing.expectEqualStrings("host reply", reply);
}

test "agent brain calls the host callback" {
    const alloc = std.testing.allocator;
    const Ctx = struct {
        fn cb(ctx: *anyopaque, cb_alloc: std.mem.Allocator, prompt: []const u8, cancel: ?*const std.atomic.Value(bool), chunk_ctx: *anyopaque, on_chunk: ChunkFn) anyerror![]const u8 {
            _ = cancel;
            _ = ctx;
            try std.testing.expect(std.mem.indexOf(u8, prompt, "hello") != null);
            try on_chunk(chunk_ctx, "host ");
            try on_chunk(chunk_ctx, "reply");
            return try cb_alloc.dupe(u8, "host reply");
        }
    };
    var ctx: u8 = 0;
    var agent = AgentBrain{ .ctx = &ctx, .callback = Ctx.cb };
    const b = agent.asBrain();
    try std.testing.expectEqualStrings("agent", b.brainName());
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    const reply = try b.reply(alloc, std.testing.io, "User: hello\nAssistant:", null, null, &collector, collectorChunk);
    defer alloc.free(reply);
    try std.testing.expectEqualStrings("host reply", reply);
    try std.testing.expectEqualStrings("host reply", collector.list.items);
}

// ---------------------------------------------------------------------------
// Loopback test: the real StdHttpSender against a real local server.
// ---------------------------------------------------------------------------

const LoopbackState = struct {
    port: std.atomic.Value(u16) = std.atomic.Value(u16).init(0),
    ready: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// The Authorization header the client sent, if any (copied
    /// out of the request head so the test can assert on it).
    auth_buf: [512]u8 = undefined,
    auth_len: usize = 0,
    auth_seen: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
};

fn loopbackServerThread(state: *LoopbackState, io: std.Io) void {
    // Bind a fixed port in a small range (no getsockname API for an
    // ephemeral port in this Zig version).
    var port: u16 = 18131;
    var server: std.Io.net.Server = undefined;
    while (port < 18145) : (port += 1) {
        const addr = std.Io.net.IpAddress.parse("127.0.0.1", port) catch continue;
        server = std.Io.net.IpAddress.listen(&addr, io, .{}) catch continue;
        break;
    } else return;
    state.port.store(port, .release);
    state.ready.store(true, .release);

    var stream = server.accept(io) catch return;
    defer stream.close(io);
    var in_buf: [8192]u8 = undefined;
    var out_buf: [8192]u8 = undefined;
    var reader = stream.reader(io, &in_buf);
    var writer = stream.writer(io, &out_buf);
    var http_server = std.http.Server.init(&reader.interface, &writer.interface);
    var req = http_server.receiveHead() catch return;
    // Record the Authorization header (if any) before responding —
    // the value is borrowed from the head buffer, so copy it.
    var hit = req.iterateHeaders();
    while (hit.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "authorization")) {
            const n = @min(h.value.len, state.auth_buf.len);
            @memcpy(state.auth_buf[0..n], h.value[0..n]);
            state.auth_len = n;
            state.auth_seen.store(true, .release);
        }
    }
    // `respond` discards the request body itself when the
    // connection is reused — no manual drain needed.
    const sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\ndata: [DONE]\n\n";
    req.respond(sse, .{ .status = .ok, .extra_headers = &.{.{ .name = "Content-Type", .value = "text/event-stream" }} }) catch return;
}

test "http brain streams from a real local server" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var state = LoopbackState{};
    const t = try std.Thread.spawn(.{}, loopbackServerThread, .{ &state, io });
    // Do not join: if the client never connects the thread stays
    // blocked in accept() and the process exit ends it. The test
    // itself waits for the ready flag below.
    _ = t;

    // Wait for the server to be listening. The server thread binds in
    // milliseconds; a plain spin with a generous bound is enough here.
    var waited: u32 = 0;
    while (!state.ready.load(.acquire)) : (waited += 1) {
        if (waited > 50_000_000) return error.TestFailed;
    }
    const port = state.port.load(.acquire);
    const url = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}/v1/chat/completions", .{port});
    defer alloc.free(url);

    var sender = StdHttpSender{};
    var http = HttpBrain.init(url, "local-model", null, 0.7, null, sender.asSender());
    const b = http.asBrain();
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    const reply = try b.reply(alloc, io, "User: hello\nAssistant:", null, null, &collector, collectorChunk);
    defer alloc.free(reply);
    try std.testing.expectEqualStrings("Hello", reply);
    // No key set: no Authorization header reached the server.
    try std.testing.expect(!state.auth_seen.load(.acquire));
}

test "http brain sends bearer header over the real sender" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var state = LoopbackState{};
    const t = try std.Thread.spawn(.{}, loopbackServerThread, .{ &state, io });
    _ = t;

    var waited: u32 = 0;
    while (!state.ready.load(.acquire)) : (waited += 1) {
        if (waited > 50_000_000) return error.TestFailed;
    }
    const port = state.port.load(.acquire);
    const url = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}/v1/chat/completions", .{port});
    defer alloc.free(url);

    var sender = StdHttpSender{};
    var http = HttpBrain.init(url, "local-model", "test-key-abc", 0.7, null, sender.asSender());
    const b = http.asBrain();
    var collector = Collector.init(alloc, null, null);
    defer collector.deinit();
    const reply = try b.reply(alloc, io, "User: hello\nAssistant:", null, null, &collector, collectorChunk);
    defer alloc.free(reply);
    try std.testing.expectEqualStrings("Hello", reply);
    // The real sender put the key on the wire as a Bearer header —
    // and nothing else about the key leaks into the reply.
    try std.testing.expect(state.auth_seen.load(.acquire));
    try std.testing.expectEqualStrings("Bearer test-key-abc", state.auth_buf[0..state.auth_len]);
}
