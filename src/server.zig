//! OneAPI REST server (Phase 5): `sando-audio serve`.
//!
//! A Zig HTTP server over `std.http` (the same transport the HTTP
//! brain already uses — no new framework) exposing the OneAPI over
//! JSON on 127.0.0.1 by default. Single-threaded, sequential accept
//! loop: one request at a time, which is honest about what this
//! machine can do (ASR inference takes seconds; concurrent
//! inference would OOM it anyway).
//!
//! Security, enforced here, not in docs:
//!   - binds 127.0.0.1 by default; 0.0.0.0 only with an explicit
//!     `--host 0.0.0.0` and a loud warning,
//!   - API key from the environment only (`SANDO_API_KEY`, see
//!     oneapi.zig); missing/wrong key on any /v1/* route = 401,
//!   - request bodies size-capped (JSON 64 KiB, WAV 8 MiB by
//!     default); over-cap = 413,
//!   - no key is ever logged or written to a file,
//!   - TTS and Koloqua ASR report as unavailable, never simulated.
//!
//! The engine is optional: a server started without one still
//! serves health, version, languages, text conversations (mock
//! brain), and metrics. Inference (`/v1/infer`) and model
//! management need the engine and answer 503 without it.

const std = @import("std");
const root = @import("root.zig");
const oneapi = @import("oneapi.zig");
const engine = @import("engine.zig");
const runtime = @import("runtime.zig");
const config = @import("config.zig");
const models = @import("models.zig");
const audio = @import("audio.zig");
const live_audio = @import("live_audio.zig");
const brain = @import("brain.zig");
const conversation = @import("conversation.zig");
const pulse = @import("pulse.zig");
const language = @import("language.zig");
const vocabulary = @import("vocabulary.zig");
const pronunciation = @import("pronunciation.zig");
const adaptive_ear = @import("adaptive_ear.zig");
const vad = @import("vad.zig");
const memory = @import("memory.zig");
const cache = @import("cache.zig");
const streaming = @import("streaming.zig");

pub const default_port: u16 = 8080;
pub const default_max_sessions: usize = 32;
/// Most connections that may wait for a worker (Fix 7). Must be a
/// power of two (the ring underneath requires it).
pub const max_queue_connections: usize = 128;
pub const default_max_body_bytes: usize = 8 << 20;
pub const max_json_bytes: usize = 64 << 10;

pub const ServerOptions = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = default_port,
    max_sessions: usize = default_max_sessions,
    max_body_bytes: usize = default_max_body_bytes,
    config_path: []const u8 = engine.default_config_path,
    models_dir: []const u8 = "models",
    /// Worker threads for the connection pool (Fix 2). 0 = auto:
    /// min(cpu cores, 4), at least 1.
    max_workers: usize = 0,
    /// Borrowed (process environment). Null = open dev mode.
    api_key: ?[]const u8 = null,
};

/// One live conversation session: a heap-allocated MockBrain (the
/// Conversation's brain vtable points at it, so it must outlive the
/// Conversation) plus the Conversation itself. When the server has
/// an engine and the operator pointed at a real brain endpoint
/// (see `config.BrainConfig.wantsHttp`), the session ALSO owns a
/// heap-allocated HttpBrain, which becomes the Conversation's
/// primary brain while the mock stays as its fallback — so a
/// failed HTTP brain still completes the turn, honestly, with
/// the brain leg `.unavailable` and a `brain_note`. The HTTP
/// sender is stateless but its vtable borrows its address, so it
/// lives on the entry too (never a stack local). The Pulse client
/// also lives here: it borrows the entry's own sender and the
/// engine config's Pulse URL, and the Conversation borrows the
/// client — all three outlive the session because the entry is
/// heap-allocated and stable until eviction or deletion.
const SessionEntry = struct {
    mock: *brain.MockBrain,
    http_brain: ?*brain.HttpBrain = null,
    http_sender: brain.StdHttpSender = .{},
    conv: conversation.Conversation,
    created_ms: i64,
    pulse_sender: pulse.StdHttpSender,
    pulse_client: pulse.PulseClient,
    /// Serializes asks against this conversation (Fix 2): a
    /// Conversation is not thread-safe, and two workers must never
    /// run processText on the same entry at once. Eviction and
    /// deletion take this lock before deinit, so an entry is never
    /// destroyed under a running ask.
    mu: std.Io.Mutex = .init,

    fn deinit(self: *SessionEntry, alloc: std.mem.Allocator) void {
        self.conv.deinit();
        if (self.http_brain) |hb| {
            hb.asBrain().deinit(alloc);
            alloc.destroy(hb);
        }
        alloc.destroy(self.mock);
        self.* = undefined;
    }
};

/// JSON shapes for the OneAPI responses. Named so they can be
/// collected in typed lists and serialized with valueAlloc.
const ModelEntryJson = struct {
    name: []const u8,
    kind: []const u8,
    file: []const u8,
    loaded: bool,
    size_bytes: u64,
};

const LanguageEntryJson = struct {
    code: []const u8,
    name: []const u8,
    status: []const u8,
    script: []const u8,
    asr_model: ?[]const u8,
    tts_available: bool,
};

const VocabMatchJson = struct {
    id: []const u8,
    side: []const u8,
    input: []const u8,
    response: []const u8,
    standard_english: []const u8,
    source: []const u8,
};

const SessionSummaryJson = struct {
    id: []const u8,
    language: []const u8,
    voice: []const u8,
    turns: usize,
};

const VadSegmentJson = struct {
    start_s: f64,
    end_s: f64,
};

const RouteCountJson = struct {
    route: []const u8,
    count: u64,
};

pub const Server = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    opts: ServerOptions,
    /// Null when started without an engine (health/version/text
    /// conversation still work; inference answers 503).
    eng: ?engine.Engine,
    vocab: ?vocabulary.Vocabulary,
    listener: std.Io.net.Server,
    metrics: oneapi.Metrics,
    sessions: std.StringHashMap(*SessionEntry),
    /// Guards sessions + session_order (Fix 2). Lock order:
    /// sessions_mu is taken before a SessionEntry.mu, never the
    /// other way round; asks take sessions_mu only for the lookup,
    /// then the entry's mu.
    sessions_mu: std.Io.Mutex = .init,
    /// Session ids in creation order (oldest first) for eviction.
    session_order: std.ArrayList([]const u8),
    /// Guards the shared ASR session (Fix 2). Held across
    /// ensureAsr + run: audio.cpp handles are not thread-safe, so
    /// two workers must never run the same session at once, and a
    /// failed run must not drop the session under a running one.
    asr_mu: std.Io.Mutex = .init,
    /// Same as asr_mu, for the shared TTS session + reference clip.
    tts_mu: std.Io.Mutex = .init,
    /// Pending connections for the worker pool (Fix 2), bounded
    /// (Fix 7): at most max_queue_connections wait for a worker.
    /// The accept thread blocks while the queue is full — TCP
    /// backpressure (the kernel backlog fills) instead of
    /// unbounded growth under a connection flood.
    queue: memory.BoundedQueue(std.Io.net.Stream) = undefined,
    asr: ?runtime.Session = null,
    asr_failed: bool = false,
    asr_error: []const u8 = "",
    tts: ?runtime.Session = null,
    tts_failed: bool = false,
    tts_error: []const u8 = "",
    /// Decoded speaker reference clip, loaded once with the TTS
    /// session instead of re-read from disk on every request.
    tts_ref_wav: ?audio.WavData = null,
    /// Full TTS loads performed (model + session + reference clip).
    /// A second request reuses them, so this stays 1.
    tts_loads: u64 = 0,
    /// Shared inference cache (Feature 7): 64 MiB of recent ASR
    /// transcripts and TTS audio, consulted by /v1/infer before
    /// any model load and shared with conversations (each entry's
    /// conv.cache borrows this — it outlives every session, so it
    /// is freed only after the session loop in deinit).
    cache: cache.SmartCache,
    listener_open: bool = true,
    stop: std.atomic.Value(bool) = .init(false),

    pub fn init(
        alloc: std.mem.Allocator,
        io: std.Io,
        opts: ServerOptions,
        eng: ?engine.Engine,
        vocab: ?vocabulary.Vocabulary,
    ) !Server {
        const addr = try std.Io.net.IpAddress.parse(opts.host, opts.port);
        var listener = try addr.listen(io, .{ .reuse_address = true });
        errdefer listener.deinit(io);
        var queue = try memory.BoundedQueue(std.Io.net.Stream).init(alloc, io, max_queue_connections);
        errdefer queue.deinit(alloc);
        return .{
            .alloc = alloc,
            .io = io,
            .opts = opts,
            .eng = eng,
            .vocab = vocab,
            .listener = listener,
            .metrics = oneapi.Metrics.init(alloc, io, models.nowMs(io)),
            .sessions = std.StringHashMap(*SessionEntry).init(alloc),
            .session_order = std.ArrayList([]const u8).empty,
            .queue = queue,
            .cache = cache.SmartCache.init(alloc, io, 64 * 1024 * 1024),
        };
    }

    pub fn deinit(self: *Server) void {
        self.stop.store(true, .release);
        if (self.listener_open) {
            self.listener.deinit(self.io);
            self.listener_open = false;
        }
        var it = self.sessions.valueIterator();
        while (it.next()) |entry| {
            entry.*.deinit(self.alloc);
            self.alloc.destroy(entry.*);
        }
        self.sessions.deinit();
        self.session_order.deinit(self.alloc);
        // Sessions borrow the cache (Feature 7), so it is freed
        // only after every session is destroyed.
        self.cache.deinit();
        // Workers have joined by now (run() joins before it
        // returns); the queue holds only unhandled connections.
        // close() first so no waiter is left behind (deinit on a
        // queue with waiters would strand them).
        self.queue.close();
        self.queue.deinit(self.alloc);
        if (self.asr) |*s| s.deinit(self.alloc);
        if (self.tts) |*s| s.deinit(self.alloc);
        if (self.tts_ref_wav) |*w| w.deinit(self.alloc);
        if (self.vocab) |*v| v.deinit();
        if (self.eng) |*e| e.deinit();
        self.metrics.deinit();
        self.* = undefined;
    }

    /// Bound port (useful when started on port 0 in tests).
    pub fn boundPort(self: *const Server) u16 {
        return self.listener.socket.address.getPort();
    }

    /// Ask the accept loop to stop. Safe to call from another
    /// thread: closing the listener unblocks a pending accept.
    pub fn shutdown(self: *Server) void {
        self.stop.store(true, .release);
        // Wake the accept thread if it is blocked pushing onto a
        // full queue, and workers blocked popping an empty one
        // (Fix 7): close() wakes every waiter. The dummy connection
        // below wakes a thread blocked in accept() instead.
        self.queue.close();
        // Wake the accept loop with a loopback connection: closing
        // the listener from another thread does NOT unblock a
        // blocked accept() on Linux, so this dummy connection is
        // what makes accept return (the loop sees the stop flag and
        // exits without answering it). The listener itself is closed
        // by deinit, after the accept thread has joined.
        if (self.listener_open) {
            if (std.Io.net.IpAddress.parse(self.opts.host, self.boundPort())) |addr| {
                if (addr.connect(self.io, .{ .mode = .stream })) |s| {
                    var stream = s;
                    stream.close(self.io);
                } else |_| {}
            } else |_| {}
        }
    }

    /// Worker count for this server: explicit max_workers, else
    /// min(cpu cores, 4), at least 1.
    fn resolveWorkers(self: *const Server) usize {
        if (self.opts.max_workers > 0) return self.opts.max_workers;
        const cores = std.Thread.getCpuCount() catch 4;
        return @max(1, @min(cores, 4));
    }

    /// One pool worker: take connections off the queue and handle
    /// them. Exits when the queue is closed and drained (shutdown).
    /// Queued connections left at shutdown are closed by run().
    /// Each worker owns one arena, reset per connection (Fix 7,
    /// the Fix 4 deferred item): no per-connection arena alloc,
    /// and the buffers are reused across connections. The arena
    /// only ever holds per-request temporaries — conversations and
    /// sessions are allocated from the server's long-lived
    /// allocator, never from it.
    fn workerLoop(self: *Server) void {
        var arena = std.heap.ArenaAllocator.init(self.alloc);
        defer arena.deinit();
        while (self.queue.pop()) |stream| {
            _ = arena.reset(.retain_capacity);
            self.handleConnection(stream, arena.allocator()) catch {};
            stream.close(self.io);
        }
    }

    /// Accept loop. Returns when `shutdown` is called or the
    /// listener dies. One request per connection, then close.
    /// Connections are handled by a bounded worker pool (Fix 2):
    /// the accept thread only enqueues, workers do the work, so a
    /// slow inference no longer blocks health checks. When no
    /// worker could be spawned, handling falls back to inline (the
    /// old sequential behavior) rather than refusing connections.
    pub fn run(self: *Server) void {
        const n = self.resolveWorkers();
        const workers_alloc = self.alloc.alloc(std.Thread, n) catch null;
        defer if (workers_alloc) |w| self.alloc.free(w);
        var empty: [0]std.Thread = .{};
        const workers = workers_alloc orelse empty[0..];
        var started: usize = 0;
        for (workers) |*w| {
            w.* = std.Thread.spawn(.{}, workerLoop, .{self}) catch break;
            started += 1;
        }
        defer {
            // Close the queue (wakes workers blocked in pop), join
            // them, then close any connection still queued at
            // shutdown. shutdown() already closed the queue; close
            // is idempotent, so this also covers a run() that
            // exits on its own (listener died).
            self.queue.close();
            for (workers[0..started]) |*w| w.join();
            while (self.queue.tryPop()) |*st| st.close(self.io);
        }
        // Arena for the inline fallback (started == 0), reset per
        // connection like the workers' arenas.
        var inline_arena = std.heap.ArenaAllocator.init(self.alloc);
        defer inline_arena.deinit();
        while (!self.stop.load(.acquire)) {
            const stream = self.listener.accept(self.io) catch |err| {
                if (err == error.SocketNotListening) break;
                if (self.stop.load(.acquire)) break;
                continue;
            };
            if (self.stop.load(.acquire)) {
                stream.close(self.io);
                break;
            }
            if (started == 0) {
                // No worker could be spawned: handle inline with
                // the reused arena (the old sequential behavior)
                // rather than refusing connections.
                _ = inline_arena.reset(.retain_capacity);
                self.handleConnection(stream, inline_arena.allocator()) catch {};
                stream.close(self.io);
            } else {
                // Blocks while the queue is full (Fix 7): TCP
                // backpressure instead of unbounded growth. Fails
                // only once the queue is closed (shutdown).
                self.queue.push(stream) catch {
                    stream.close(self.io);
                    continue;
                };
            }
        }
    }

    /// One connection: read the request head and route it.
    /// `alloc` is the caller's per-worker arena (Fix 7), reset
    /// after each connection — only per-request temporaries live
    /// in it, so nothing here may outlive the connection.
    fn handleConnection(self: *Server, stream: std.Io.net.Stream, alloc: std.mem.Allocator) !void {
        var in_buf: [8192]u8 = undefined;
        var out_buf: [8192]u8 = undefined;
        var reader = stream.reader(self.io, &in_buf);
        var writer = stream.writer(self.io, &out_buf);
        var http = std.http.Server.init(&reader.interface, &writer.interface);
        var req = http.receiveHead() catch return;
        self.handleRequest(alloc, &req) catch {
            // Last-resort: the handler already tried to answer.
            return;
        };
    }

    /// Route one request. `alloc` is a per-connection arena.
    fn handleRequest(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        const method = req.head.method;
        const raw_target = try alloc.dupe(u8, req.head.target);
        const target = splitQuery(raw_target);
        const auth_header = try self.authHeader(alloc, req);
        self.metrics.record(routePattern(method, target));

        // The WebUI is public (it has its own key box); every /v1/*
        // route requires the key when one is configured.
        if (std.mem.startsWith(u8, target, "/v1/")) {
            if (!oneapi.checkAuth(self.opts.api_key, auth_header)) {
                return self.respondError(alloc, req, .unauthorized, "missing or wrong API key (Authorization: Bearer <key>)");
            }
        }

        switch (method) {
            .GET => {
                if (std.mem.eql(u8, target, "/")) return self.respondWebUi(req);
                if (std.mem.eql(u8, target, "/v1/health")) return self.handleHealth(alloc, req);
                if (std.mem.eql(u8, target, "/v1/version")) return self.handleVersion(alloc, req);
                if (std.mem.eql(u8, target, "/v1/models")) return self.handleModelsList(alloc, req);
                if (std.mem.eql(u8, target, "/v1/languages")) return self.handleLanguages(alloc, req);
                if (std.mem.eql(u8, target, "/v1/conversations")) return self.handleConversationsList(alloc, req);
                if (std.mem.eql(u8, target, "/v1/metrics")) return self.handleMetrics(alloc, req);
                if (std.mem.eql(u8, target, "/v1/audio/devices")) return self.handleAudioDevices(alloc, req);
                if (std.mem.eql(u8, target, "/v1/stream")) return self.handleStream(alloc, req);
                if (std.mem.startsWith(u8, target, "/v1/conversation/")) {
                    const id = target["/v1/conversation/".len..];
                    if (std.mem.indexOfScalar(u8, id, '/') == null and id.len > 0) {
                        return self.handleConversationGet(alloc, req, id);
                    }
                }
                return self.respondError(alloc, req, .not_found, "unknown route");
            },
            .POST => {
                if (std.mem.eql(u8, target, "/v1/language/identify")) return self.handleIdentify(alloc, req);
                if (std.mem.eql(u8, target, "/v1/language/vocab")) return self.handleVocab(alloc, req);
                if (std.mem.eql(u8, target, "/v1/language/pronounce")) return self.handlePronounce(alloc, req);
                if (std.mem.eql(u8, target, "/v1/language/route")) return self.handleRoute(alloc, req);
                if (std.mem.eql(u8, target, "/v1/conversation")) return self.handleConversationCreate(alloc, req);
                if (std.mem.eql(u8, target, "/v1/models/install")) return self.handleModelInstall(alloc, req);
                if (std.mem.eql(u8, target, "/v1/infer")) return self.handleInfer(alloc, req, raw_target);
                if (std.mem.startsWith(u8, target, "/v1/conversation/") and std.mem.endsWith(u8, target, "/ask")) {
                    const id = target["/v1/conversation/".len .. target.len - "/ask".len];
                    if (id.len > 0) return self.handleConversationAsk(alloc, req, id);
                }
                if (std.mem.startsWith(u8, target, "/v1/conversation/") and std.mem.endsWith(u8, target, "/interrupt")) {
                    const id = target["/v1/conversation/".len .. target.len - "/interrupt".len];
                    if (id.len > 0) return self.handleConversationInterrupt(alloc, req, id);
                }
                return self.respondError(alloc, req, .not_found, "unknown route");
            },
            .DELETE => {
                if (std.mem.startsWith(u8, target, "/v1/models/")) {
                    const name = target["/v1/models/".len..];
                    if (name.len > 0) return self.handleModelRemove(alloc, req, name);
                }
                if (std.mem.startsWith(u8, target, "/v1/conversation/")) {
                    const id = target["/v1/conversation/".len..];
                    if (std.mem.indexOfScalar(u8, id, '/') == null and id.len > 0) {
                        return self.handleConversationDelete(alloc, req, id);
                    }
                }
                return self.respondError(alloc, req, .not_found, "unknown route");
            },
            else => return self.respondError(alloc, req, .method_not_allowed, "method not supported by this API"),
        }
    }

    /// Route pattern for metrics (ids collapsed, so cardinality
    /// stays bounded).
    fn routePattern(method: std.http.Method, target: []const u8) []const u8 {
        if (std.mem.startsWith(u8, target, "/v1/conversation/")) {
            if (std.mem.endsWith(u8, target, "/ask")) return switch (method) {
                .POST => "POST /v1/conversation/:id/ask",
                else => "OTHER /v1/conversation/:id/ask",
            };
            if (std.mem.endsWith(u8, target, "/interrupt")) return switch (method) {
                .POST => "POST /v1/conversation/:id/interrupt",
                else => "OTHER /v1/conversation/:id/interrupt",
            };
            return switch (method) {
                .GET => "GET /v1/conversation/:id",
                .DELETE => "DELETE /v1/conversation/:id",
                else => "OTHER /v1/conversation/:id",
            };
        }
        if (std.mem.startsWith(u8, target, "/v1/models/")) return "DELETE /v1/models/:name";
        return switch (method) {
            .GET => switch (target.len) {
                else => blk: {
                    if (std.mem.eql(u8, target, "/")) break :blk "GET /";
                    if (std.mem.eql(u8, target, "/v1/health")) break :blk "GET /v1/health";
                    if (std.mem.eql(u8, target, "/v1/version")) break :blk "GET /v1/version";
                    if (std.mem.eql(u8, target, "/v1/models")) break :blk "GET /v1/models";
                    if (std.mem.eql(u8, target, "/v1/languages")) break :blk "GET /v1/languages";
                    if (std.mem.eql(u8, target, "/v1/conversations")) break :blk "GET /v1/conversations";
                    if (std.mem.eql(u8, target, "/v1/stream")) break :blk "GET /v1/stream";
                    if (std.mem.eql(u8, target, "/v1/metrics")) break :blk "GET /v1/metrics";
                    if (std.mem.eql(u8, target, "/v1/audio/devices")) break :blk "GET /v1/audio/devices";
                    break :blk "GET unknown";
                },
            },
            .POST => blk: {
                if (std.mem.eql(u8, target, "/v1/language/identify")) break :blk "POST /v1/language/identify";
                if (std.mem.eql(u8, target, "/v1/language/vocab")) break :blk "POST /v1/language/vocab";
                if (std.mem.eql(u8, target, "/v1/language/pronounce")) break :blk "POST /v1/language/pronounce";
                if (std.mem.eql(u8, target, "/v1/language/route")) break :blk "POST /v1/language/route";
                if (std.mem.eql(u8, target, "/v1/conversation")) break :blk "POST /v1/conversation";
                if (std.mem.eql(u8, target, "/v1/models/install")) break :blk "POST /v1/models/install";
                if (std.mem.eql(u8, target, "/v1/infer")) break :blk "POST /v1/infer";
                break :blk "POST unknown";
            },
            else => "OTHER unknown",
        };
    }

    fn splitQuery(target: []const u8) []const u8 {
        if (std.mem.indexOfScalar(u8, target, '?')) |i| return target[0..i];
        return target;
    }

    fn queryValue(target: []const u8, key: []const u8) ?[]const u8 {
        const q = std.mem.indexOfScalar(u8, target, '?') orelse return null;
        var pairs = std.mem.splitScalar(u8, target[q + 1 ..], '&');
        while (pairs.next()) |pair| {
            if (std.mem.indexOfScalar(u8, pair, '=')) |eq| {
                if (std.mem.eql(u8, pair[0..eq], key)) return pair[eq + 1 ..];
            }
        }
        return null;
    }

    /// The Authorization header value, if present. Case-insensitive
    /// name match; the value is copied (head strings are invalidated
    /// once the body is read).
    fn authHeader(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !?[]const u8 {
        _ = self;
        var it = req.iterateHeaders();
        while (it.next()) |h| {
            if (std.ascii.eqlIgnoreCase(h.name, "authorization")) {
                return try alloc.dupe(u8, h.value);
            }
        }
        return null;
    }

    /// Read the request body, capped. Returns null when there is no
    /// body. Over-cap returns error.TooLarge (the caller answers
    /// 413). Expects a Content-Length; chunked bodies are read the
    /// same way through the body reader.
    fn readBody(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request, cap: usize) !?[]u8 {
        _ = self;
        const len = req.head.content_length orelse return null;
        if (len == 0) return null;
        if (len > cap) return error.TooLarge;
        var buf: [4096]u8 = undefined;
        const body_reader = req.readerExpectContinue(&buf) catch |err| switch (err) {
            error.HttpExpectationFailed => return error.BadExpectation,
            else => |e| return e,
        };
        const body = try body_reader.readAllocShort(alloc, cap);
        return body;
    }

    fn respondJson(self: *Server, req: *std.http.Server.Request, status: std.http.Status, body: []const u8) !void {
        _ = self;
        try req.respond(body, .{
            .status = status,
            .keep_alive = false,
            .extra_headers = &.{.{ .name = "content-type", .value = "application/json" }},
        });
    }

    fn respondError(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request, err_code: oneapi.ApiErrorCode, message: []const u8) !void {
        self.metrics.setLastError(err_code.code());
        const body = try oneapi.errorJson(alloc, err_code, message);
        return self.respondJson(req, err_code.httpStatus(), body);
    }

    /// Serialize `value` to JSON and answer with it.
    fn json(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request, status: std.http.Status, value: anytype) !void {
        const body = try std.json.Stringify.valueAlloc(alloc, value, .{});
        return self.respondJson(req, status, body);
    }

    // --- handlers ---

    fn handleHealth(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        const body = try std.fmt.allocPrint(alloc, "{{\"status\":\"ok\",\"version\":\"{s}\",\"phase\":5,\"auth\":{s}}}", .{
            root.version,
            if (self.opts.api_key != null) "true" else "false",
        });
        return self.respondJson(req, .ok, body);
    }

    /// Live audio devices: what the audio layer found on this
    /// machine, probed at request time (a device can appear or
    /// vanish between boots). Needs no engine and no model.
    fn handleAudioDevices(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        const kind = live_audio.probe();
        const body = try std.fmt.allocPrint(alloc, "{{\"device\":\"{s}\",\"has_alsa\":{s},\"sample_rate\":{d},\"channels\":{d},\"frame_ms\":{d},\"target_latency_ms\":{d}}}", .{
            @tagName(kind),
            if (live_audio.has_alsa) "true" else "false",
            live_audio.sample_rate,
            live_audio.channels,
            live_audio.frame_len * 1000 / live_audio.sample_rate,
            live_audio.target_latency_ms,
        });
        return self.respondJson(req, .ok, body);
    }

    fn handleVersion(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        var tasks = std.ArrayList([]const u8).empty;
        if (self.eng) |*e| {
            const n = e.rt.taskCount();
            var i: usize = 0;
            while (i < n) : (i += 1) {
                try tasks.append(alloc, e.rt.taskName(i) orelse "?");
            }
        }
        const linked = self.eng != null and self.eng.?.isLinked();
        return self.json(alloc, req, .ok, .{
            .version = root.version,
            .audio_cpp_linked = linked,
            .tasks = tasks.items,
        });
    }

    fn handleModelsList(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        var list = std.ArrayList(ModelEntryJson).empty;
        if (self.eng) |*e| {
            for (e.cfg.models) |m| {
                const rec = e.registry.lookup(m.name);
                try list.append(alloc, .{
                    .name = m.name,
                    .kind = @tagName(m.kind),
                    .file = m.file,
                    .loaded = rec != null and rec.?.loaded,
                    .size_bytes = if (rec) |r| r.size_bytes else models.fileSize(self.io, m.file) catch 0,
                });
            }
        }
        return self.json(alloc, req, .ok, .{ .models = list.items });
    }

    fn handleLanguages(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        var list = std.ArrayList(LanguageEntryJson).empty;
        for (&language.registry) |l| {
            try list.append(alloc, .{
                .code = l.code,
                .name = l.name,
                .status = @tagName(l.status),
                .script = l.script,
                .asr_model = l.asr_model,
                .tts_available = l.tts_available,
            });
        }
        return self.json(alloc, req, .ok, .{ .languages = list.items });
    }

    fn handleIdentify(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        const body = try self.readJsonBody(alloc, req) orelse return self.respondError(alloc, req, .bad_request, "missing or empty JSON body");
        var parsed = oneapi.parseJsonBody(oneapi.IdentifyRequest, alloc, body) orelse
            return self.respondError(alloc, req, .bad_request, "body is not a valid identify request ({\"text\": \"...\"})");
        defer parsed.deinit();
        const text = parsed.value.text orelse
            return self.respondError(alloc, req, .bad_request, "identify needs a \"text\" field");
        const vptr: ?*const vocabulary.Vocabulary = if (self.vocab) |*v| v else null;
        const id = language.identify(alloc, text, vptr) catch |err|
            return self.respondError(alloc, req, .internal, @errorName(err));
        const lang_name = if (language.find(id.language)) |l| l.name else "Unknown";
        return self.json(alloc, req, .ok, .{
            .language = id.language,
            .name = lang_name,
            .confidence = id.confidence,
            .scored = id.scored,
            .tokens = id.tokens,
            .scores = id.scores,
        });
    }

    fn handleVocab(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        const body = try self.readJsonBody(alloc, req) orelse return self.respondError(alloc, req, .bad_request, "missing or empty JSON body");
        var parsed = oneapi.parseJsonBody(oneapi.VocabRequest, alloc, body) orelse
            return self.respondError(alloc, req, .bad_request, "body is not a valid vocab request ({\"word\": \"...\"})");
        defer parsed.deinit();
        const word = parsed.value.word orelse
            return self.respondError(alloc, req, .bad_request, "vocab needs a \"word\" field");
        const code = parsed.value.language orelse "kq";
        const vocab = self.vocab orelse
            return self.respondError(alloc, req, .asr_unavailable, "no dataset loaded — start the server with --data-dir <datasets>");
        const ds = vocab.dataset(code) orelse
            return self.respondError(alloc, req, .not_found, "no dataset for that language");
        const matches = ds.lookup(alloc, word, 8) catch |err|
            return self.respondError(alloc, req, .internal, @errorName(err));
        var list = std.ArrayList(VocabMatchJson).empty;
        for (matches) |m| {
            const e = m.entry;
            try list.append(alloc, .{
                .id = e.id,
                .side = m.side,
                .input = e.input,
                .response = e.response,
                .standard_english = e.standard_english,
                .source = e.source,
            });
        }
        return self.json(alloc, req, .ok, .{ .word = word, .language = code, .matches = list.items });
    }

    fn handlePronounce(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        const body = try self.readJsonBody(alloc, req) orelse return self.respondError(alloc, req, .bad_request, "missing or empty JSON body");
        var parsed = oneapi.parseJsonBody(oneapi.VocabRequest, alloc, body) orelse
            return self.respondError(alloc, req, .bad_request, "body is not a valid pronounce request ({\"word\": \"...\"})");
        defer parsed.deinit();
        const word = parsed.value.word orelse
            return self.respondError(alloc, req, .bad_request, "pronounce needs a \"word\" field");
        const code = parsed.value.language orelse "kq";
        const vocab = self.vocab orelse
            return self.respondError(alloc, req, .asr_unavailable, "no dataset loaded — start the server with --data-dir <datasets>");
        const ds = vocab.dataset(code) orelse
            return self.respondError(alloc, req, .not_found, "no dataset for that language");
        const pron = pronunciation.lookup(alloc, ds, word) catch |err|
            return self.respondError(alloc, req, .internal, @errorName(err));
        if (pron == null) {
            return self.respondError(alloc, req, .not_found, "no attested pronunciation for that word");
        }
        const p = pron.?;
        return self.json(alloc, req, .ok, .{
            .word = word,
            .language = code,
            .form = p.attested_form,
            .meaning = p.meaning,
            .id = p.id,
            .syllables = p.syllables,
            .heuristic = p.syllables_heuristic,
            .source = p.source,
        });
    }

    fn handleRoute(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        const body = try self.readJsonBody(alloc, req) orelse return self.respondError(alloc, req, .bad_request, "missing or empty JSON body");
        var parsed = oneapi.parseJsonBody(oneapi.RouteRequest, alloc, body) orelse
            return self.respondError(alloc, req, .bad_request, "body is not a valid route request ({\"text\": \"...\"})");
        defer parsed.deinit();
        const text = parsed.value.text orelse
            return self.respondError(alloc, req, .bad_request, "route needs a \"text\" field");
        const vptr: ?*const vocabulary.Vocabulary = if (self.vocab) |*v| v else null;
        const id = language.identify(alloc, text, vptr) catch |err|
            return self.respondError(alloc, req, .internal, @errorName(err));
        const route = adaptive_ear.routeFor(id.language);
        const report = try adaptive_ear.report(alloc, &route);
        return self.json(alloc, req, .ok, .{
            .language = id.language,
            .confidence = id.confidence,
            .asr = route.model orelse "none",
            .report = report,
        });
    }

    /// Read a JSON request body (capped at max_json_bytes). Answers
    /// 413 itself when over cap; returns null when there is no body.
    fn readJsonBody(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !?[]u8 {
        const body = self.readBody(alloc, req, max_json_bytes) catch |err| switch (err) {
            error.TooLarge => {
                try self.respondError(alloc, req, .too_large, "JSON body over the 64 KiB cap");
                return null;
            },
            error.BadExpectation => {
                try self.respondError(alloc, req, .bad_request, "unsupported Expect header (only 100-continue)");
                return null;
            },
            else => {
                try self.respondError(alloc, req, .bad_request, "could not read the request body");
                return null;
            },
        };
        return body;
    }

    fn handleConversationCreate(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        var lang_code: []const u8 = "en";
        var voice: []const u8 = "v1";
        if (try self.readJsonBody(alloc, req)) |body| {
            if (oneapi.parseJsonBody(oneapi.ConversationCreateRequest, alloc, body)) |parsed| {
                defer parsed.deinit();
                if (parsed.value.language) |l| lang_code = l;
                if (parsed.value.voice) |v| voice = v;
            }
        }
        // "en" is the legacy code for Liberian English ("en-lr").
        lang_code = language.normalizeCode(lang_code) orelse
            return self.respondError(alloc, req, .bad_request, "unknown language code");
        const entry = self.createConversationEntry(voice, lang_code) catch |err|
            return self.respondError(alloc, req, .internal, @errorName(err));
        const id = entry.conv.session.id;
        const body = try std.fmt.allocPrint(alloc, "{{\"id\":\"{s}\",\"language\":\"{s}\",\"voice\":\"{s}\",\"turns\":0}}", .{ id, lang_code, voice });
        return self.respondJson(req, .created, body);
    }

    /// Create a conversation entry and register it (evicting the
    /// oldest when at the cap). Shared by POST /v1/conversation and
    /// the duplex endpoint (Feature 3), which registers its own
    /// conversation so the HTTP interrupt endpoint can target it
    /// too. Returns the entry (owned by the server's sessions map;
    /// it stays registered after a duplex connection closes, like
    /// any conversation, and is evicted at the cap).
    fn createConversationEntry(self: *Server, voice: []const u8, lang_code: []const u8) !*SessionEntry {
        // Evict the oldest session when at the cap. Removed from
        // the map under sessions_mu, then deinit'd under its own
        // mu — an in-flight ask may still hold it (Fix 2). No
        // unlock after deinit: deinit poisons the entry (including
        // mu) and it is destroyed next; the entry is out of the map
        // and no worker can hold or wait on it (see the acquisition
        // protocol in handleConversationAsk).
        var evicted: ?*SessionEntry = null;
        self.sessions_mu.lockUncancelable(self.io);
        if (self.sessions.count() >= self.opts.max_sessions) {
            if (self.session_order.items.len > 0) {
                const oldest = self.session_order.orderedRemove(0);
                if (self.sessions.fetchRemove(oldest)) |kv| {
                    evicted = kv.value;
                }
            }
        }
        self.sessions_mu.unlock(self.io);
        if (evicted) |e| {
            e.mu.lockUncancelable(self.io);
            e.deinit(self.alloc);
            self.alloc.destroy(e);
        }
        const mock = try self.alloc.create(brain.MockBrain);
        mock.* = .{};
        errdefer self.alloc.destroy(mock);
        const conv = conversation.Conversation.init(self.alloc, self.io, mock.asBrain(), voice, lang_code) catch |err|
            return err;
        var conv_mut = conv;
        // Operator persona override from the server config;
        // otherwise the built-in Sando persona is the default.
        if (self.eng) |*eng| {
            if (eng.cfg.persona_prompt) |p| conv_mut.session.system_prompt = p;
        }
        const entry = try self.alloc.create(SessionEntry);
        entry.* = .{
            .mock = mock,
            .conv = conv_mut,
            .created_ms = models.nowMs(self.io),
            .pulse_sender = .{},
            // Set below, once the entry exists: the client borrows
            // the entry's own sender.
            .pulse_client = undefined,
        };
        // Pulse knowledge for this session: the [pulse] config
        // section when the server has an engine, off otherwise
        // (health/version/text conversation still work without
        // one). The client is disabled by default here and only
        // enabled from the config, so a server started without an
        // engine never tries to reach Pulse.
        entry.pulse_client = pulse.PulseClient.init("http://127.0.0.1:9000", false, entry.pulse_sender.asSender());
        if (self.eng) |*eng| {
            entry.pulse_client = pulse.PulseClient.init(eng.cfg.pulse.url, eng.cfg.pulse.enabled, entry.pulse_sender.asSender());
        }
        // The brain for this session: the configured HTTP brain
        // when the server has an engine and the operator pointed
        // at a real endpoint — a key in the environment
        // (SANDO_BRAIN_API_KEY, read here, at session creation)
        // or a [brain] url that differs from the local-Ollama
        // default (see config.BrainConfig.wantsHttp). The HTTP
        // brain becomes the Conversation's primary brain and the
        // mock stays as its fallback, so /ask and /v1/stream
        // both get the same behaviour from the same code path.
        // No engine, or neither signal: the mock, exactly as
        // before. The HTTP brain borrows the engine config's
        // url/model (the engine outlives every session: Server
        // deinit destroys sessions before the engine) and the
        // process environment's key.
        if (self.eng) |*eng| {
            const brain_key = oneapi.readBrainApiKey();
            if (eng.cfg.brain.wantsHttp(brain_key)) {
                const hb = try self.alloc.create(brain.HttpBrain);
                errdefer self.alloc.destroy(hb);
                hb.* = brain.HttpBrain.init(eng.cfg.brain.url, eng.cfg.brain.model, brain_key, eng.cfg.brain.temperature, eng.cfg.brain.max_tokens, entry.http_sender.asSender());
                entry.http_brain = hb;
                entry.conv.brain = hb.asBrain();
                entry.conv.fallback_brain = mock.asBrain();
            }
        }
        entry.conv.pulse = &entry.pulse_client;
        // Feature 7: conversations share the server cache, so a
        // repeated sentence speaks from cache without a model.
        entry.conv.cache = &self.cache;
        const id = entry.conv.session.id;
        self.sessions_mu.lockUncancelable(self.io);
        try self.sessions.put(id, entry);
        try self.session_order.append(self.alloc, id);
        self.sessions_mu.unlock(self.io);
        return entry;
    }

    fn handleConversationsList(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        var list = std.ArrayList(SessionSummaryJson).empty;
        // sessions_mu is held across the iteration so entries
        // cannot be evicted under it; each entry's mu is taken
        // briefly to read its summary (Fix 2).
        self.sessions_mu.lockUncancelable(self.io);
        defer self.sessions_mu.unlock(self.io);
        for (self.session_order.items) |id| {
            const entry = self.sessions.get(id) orelse continue;
            entry.mu.lockUncancelable(self.io);
            const summary = SessionSummaryJson{
                .id = id,
                .language = entry.conv.session.language,
                .voice = entry.conv.session.voice,
                .turns = entry.conv.session.turnCount(),
            };
            entry.mu.unlock(self.io);
            try list.append(alloc, summary);
        }
        return self.json(alloc, req, .ok, .{ .sessions = list.items });
    }

    fn handleConversationGet(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request, id: []const u8) !void {
        // Acquisition protocol (Fix 2): lock sessions_mu, get the
        // entry, lock its mu, THEN release sessions_mu. The entry
        // can never be evicted under a worker that holds its mu.
        self.sessions_mu.lockUncancelable(self.io);
        const entry = self.sessions.get(id) orelse {
            self.sessions_mu.unlock(self.io);
            return self.respondError(alloc, req, .session_not_found, "no conversation with that id");
        };
        entry.mu.lockUncancelable(self.io);
        self.sessions_mu.unlock(self.io);
        const body = try self.conversationJson(alloc, entry);
        entry.mu.unlock(self.io);
        return self.respondJson(req, .ok, body);
    }

    fn conversationJson(self: *Server, alloc: std.mem.Allocator, entry: *SessionEntry) ![]u8 {
        _ = self;
        const conv = &entry.conv;
        return std.json.Stringify.valueAlloc(alloc, .{
            .id = conv.session.id,
            .language = conv.session.language,
            .voice = conv.session.voice,
            .turns = conv.session.history.items,
        }, .{});
    }

    /// Cancel a conversation's running turn from outside it
    /// (Fix 6). Sets the conversation's atomic cancel flag without
    /// taking the entry's mu, so it can stop a turn in flight even
    /// while an ask holds that mu across processText. Returns
    /// false when no conversation with that id exists. This is the
    /// hook Feature 4's interrupt endpoint (POST
    /// /v1/conversation/:id/interrupt) will call; a client
    /// disconnect mid-turn is only visible at the response write,
    /// after the turn is over, so there is no disconnect detector
    /// here — the interrupt endpoint is the real consumer.
    pub fn cancelConversation(self: *Server, id: []const u8) bool {
        self.sessions_mu.lockUncancelable(self.io);
        defer self.sessions_mu.unlock(self.io);
        const entry = self.sessions.get(id) orelse return false;
        entry.conv.cancel_requested.store(true, .release);
        return true;
    }

    /// Interrupt a conversation (Feature 4): stop its turn in
    /// flight and discard the queued output audio so the speaker
    /// stops at once. Sets the atomic cancel flag (see
    /// cancelConversation) and drains the engine's output ring back
    /// to the pool. Returns null when no conversation with that id
    /// exists (the ring is left alone — a failed request must not
    /// discard audio); otherwise the number of frames discarded.
    /// The duplex endpoint (Feature 3) will call this too when an
    /// interrupt control message arrives on /v1/stream.
    pub fn interruptConversation(self: *Server, id: []const u8) ?usize {
        if (!self.cancelConversation(id)) return null;
        if (self.eng) |*eng| return eng.discardOutput();
        return 0;
    }

    /// Interrupt a conversation (Feature 4): POST
    /// /v1/conversation/:id/interrupt. Stops the turn in flight
    /// (the atomic cancel flag) and discards the queued output
    /// audio so the speaker stops at once. The partial reply is
    /// already preserved in history by processText (it appends the
    /// partial assistant turn when the brain stream is cancelled);
    /// the ask response carries partial_reply. No body is needed.
    fn handleConversationInterrupt(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request, id: []const u8) !void {
        const discarded = self.interruptConversation(id) orelse
            return self.respondError(alloc, req, .session_not_found, "no conversation with that id");
        return self.json(alloc, req, .ok, .{
            .id = id,
            .interrupted = true,
            .discarded = discarded,
        });
    }

    // --- Full-duplex audio (Feature 3) ---
    //
    // GET /v1/stream upgrades to a WebSocket (RFC 6455, std.http).
    // Protocol:
    //   client -> server, binary: s16 PCM, 24 kHz, mono,
    //     little-endian, frames <= 4 KB (10-80 ms each). Fed to the
    //     streaming ASR pump; partial/final transcripts come back
    //     as JSON. A 600 ms pause ends the turn (the VAD endpoint)
    //     and the brain answers it.
    //   client -> server, text (JSON):
    //     {"type":"text","text":"..."} — a text turn (the same
    //       reply as POST /v1/conversation/:id/ask, over the
    //       socket).
    //     {"type":"interrupt"} — stop the turn in flight (Feature
    //       4: the atomic cancel + the streaming TTS streamReset +
    //       the output-ring flush) and ack.
    //     {"type":"close"} — clean close.
    //   server -> client, text (JSON):
    //     {"type":"ready","conversation_id":"..."}
    //     {"type":"partial","text":"..."} — only when the backend
    //       emits one (Moonshine does not).
    //     {"type":"final","text":"...","language":"..."} — the
    //       turn's ASR text, before the reply.
    //     {"type":"reply","transcript":"...","reply":"...","asr":..,
    //       "brain":..,"tts":..,"barged_in":..,"partial_reply":..}
    //     {"type":"interrupted","discarded":N}
    //     {"type":"error","message":"..."}
    //   server -> client, binary: s16 PCM, 24 kHz, mono — one
    //     frame per 10 ms of TTS audio, as each chunk is spoken.
    //
    // Two threads per connection (the plan's duplex runner):
    //   uplink (the worker thread): reads the socket, feeds the
    //     ASR pump + VAD, queues turns.
    //   downlink (one thread per connection): pops turn jobs and
    //     runs them (brain + streaming TTS) while the uplink keeps
    //     listening. The TTS worker (Fix 1) is a third thread
    //     during a turn. All socket writes go through one mutex.
    // The duplex conversation stays registered in the server's
    // sessions map after the connection closes (like any
    // conversation), so the HTTP interrupt endpoint can target it
    // too — and so a turn in flight never uses a freed entry.

    const DuplexTurn = struct {
        kind: enum { audio, text },
        audio: []const f32 = &.{},
        text: []const u8 = "",
    };

    const DuplexState = struct {
        server: *Server,
        alloc: std.mem.Allocator,
        io: std.Io,
        ws: std.http.Server.WebSocket,
        write_mu: std.Io.Mutex = .init,
        closed: std.atomic.Value(bool) = .init(false),
        conv_id: []const u8,
        asr_stream: runtime.Session,
        asr_turn: runtime.Session,
        tts_stream: ?runtime.Session,
        live: streaming.LiveStream,
        energy: vad.EnergyVad,
        pending: std.ArrayList(f32),
        segments_at_turn_start: usize = 0,
        turn_queue: memory.BoundedQueue(DuplexTurn),
        scratch: std.ArrayList(f32),

        fn sendJson(self: *DuplexState, body: []const u8) !void {
            if (self.closed.load(.acquire)) return error.Cancelled;
            self.write_mu.lockUncancelable(self.io);
            defer self.write_mu.unlock(self.io);
            if (self.closed.load(.acquire)) return error.Cancelled;
            try self.ws.writeMessage(body, .text);
        }

        fn sendBinary(self: *DuplexState, pcm: []const u8) !void {
            if (self.closed.load(.acquire)) return error.Cancelled;
            self.write_mu.lockUncancelable(self.io);
            defer self.write_mu.unlock(self.io);
            if (self.closed.load(.acquire)) return error.Cancelled;
            try self.ws.writeMessage(pcm, .binary);
        }

        fn sendPong(self: *DuplexState) !void {
            if (self.closed.load(.acquire)) return error.Cancelled;
            self.write_mu.lockUncancelable(self.io);
            defer self.write_mu.unlock(self.io);
            if (self.closed.load(.acquire)) return error.Cancelled;
            try self.ws.writeMessage(&.{}, .pong);
        }
    };

    // JSON shapes for the duplex protocol (stringified with
    // std.json.Stringify, like the HTTP handlers).
    const DuplexReadyJson = struct { @"type": []const u8 = "ready", conversation_id: []const u8 };
    const DuplexPartialJson = struct { @"type": []const u8 = "partial", text: []const u8 };
    const DuplexFinalJson = struct { @"type": []const u8 = "final", text: []const u8, language: []const u8 };
    const DuplexReplyJson = struct {
        @"type": []const u8 = "reply",
        transcript: []const u8,
        reply: []const u8,
        asr: []const u8,
        brain: []const u8,
        brain_note: ?[]const u8 = null,
        tts: []const u8,
        barged_in: bool,
        partial_reply: ?[]const u8,
    };
    const DuplexInterruptedJson = struct { @"type": []const u8 = "interrupted", discarded: usize };
    const DuplexErrorJson = struct { @"type": []const u8 = "error", message: []const u8 };
    const DuplexControl = struct {
        @"type": []const u8,
        text: ?[]const u8 = null,
    };

    /// TTS delivery for the duplex (Conversation.on_tts_audio):
    /// each chunk becomes 10 ms binary frames on the socket. Runs
    /// in the TTS worker thread (Fix 1) during a turn; the write
    /// mutex serializes it with the uplink's JSON writes. A closed
    /// connection returns an error the caller counts (Fix 8).
    fn duplexTtsDeliver(ctx: *anyopaque, sentence: []const u8, samples: []const f32, sample_rate: u32, channels: u8) anyerror!void {
        _ = sentence;
        _ = sample_rate;
        _ = channels;
        const state: *DuplexState = @ptrCast(@alignCast(ctx));
        var i: usize = 0;
        while (i < samples.len) {
            const n = @min(240, samples.len - i);
            var pcm: [480]u8 = undefined;
            for (samples[i .. i + n], 0..) |s, j| {
                const v: i16 = @intFromFloat(@round(@max(-1, @min(1, s)) * 32767));
                const uv: u16 = @bitCast(v);
                pcm[j * 2] = @intCast(uv & 0xff);
                pcm[j * 2 + 1] = @intCast(uv >> 8);
            }
            // A short last chunk is padded with silence so every
            // frame is a whole 10 ms.
            for (n..240) |j| {
                pcm[j * 2] = 0;
                pcm[j * 2 + 1] = 0;
            }
            try state.sendBinary(pcm[0 .. 240 * 2]);
            i += n;
        }
    }

    /// The downlink thread: pops turn jobs and runs them (brain +
    /// streaming TTS) while the uplink keeps listening. One thread
    /// per connection, joined when the connection closes.
    fn duplexDownlink(state: *DuplexState) void {
        while (true) {
            const job = state.turn_queue.pop() orelse break; // null: closed and drained
            if (state.closed.load(.acquire)) continue; // drop it, keep draining
            // Fix 2 acquisition protocol: look the conversation up
            // and hold its mu across the turn, so two turns for one
            // conversation serialize and it cannot be evicted
            // under the worker.
            state.server.sessions_mu.lockUncancelable(state.io);
            const entry = state.server.sessions.get(state.conv_id) orelse {
                state.server.sessions_mu.unlock(state.io);
                const err_json = std.json.Stringify.valueAlloc(state.alloc, DuplexErrorJson{ .message = "conversation gone" }, .{}) catch continue;
                state.sendJson(err_json) catch {};
                continue;
            };
            entry.mu.lockUncancelable(state.io);
            state.server.sessions_mu.unlock(state.io);
            defer entry.mu.unlock(state.io);
            // The turn's sessions: the duplex's own offline ASR
            // (the turn transcript) and streaming TTS (chunked
            // audio into the socket).
            entry.conv.asr = &state.asr_turn;
            if (state.tts_stream) |*s| entry.conv.tts = s;
            var result = switch (job.kind) {
                .audio => entry.conv.processAudio(job.audio, live_audio.sample_rate, 1) catch |err| {
                    const msg = std.fmt.allocPrint(state.alloc, "turn failed: {t}", .{err}) catch continue;
                    const err_json = std.json.Stringify.valueAlloc(state.alloc, DuplexErrorJson{ .message = msg }, .{}) catch continue;
                    state.sendJson(err_json) catch {};
                    continue;
                },
                .text => entry.conv.processText(job.text) catch |err| {
                    const msg = std.fmt.allocPrint(state.alloc, "turn failed: {t}", .{err}) catch continue;
                    const err_json = std.json.Stringify.valueAlloc(state.alloc, DuplexErrorJson{ .message = msg }, .{}) catch continue;
                    state.sendJson(err_json) catch {};
                    continue;
                },
            };
            defer result.deinit(state.server.alloc);
            // The final ASR text first, then the turn reply.
            const final_json = std.json.Stringify.valueAlloc(state.alloc, DuplexFinalJson{
                .text = result.transcript,
                .language = entry.conv.session.language,
            }, .{}) catch continue;
            state.sendJson(final_json) catch {};
            const reply_json = std.json.Stringify.valueAlloc(state.alloc, DuplexReplyJson{
                .transcript = result.transcript,
                .reply = result.reply,
                .asr = @tagName(result.asr),
                .brain = @tagName(result.brain),
                .brain_note = result.brain_note,
                .tts = @tagName(result.tts),
                .barged_in = result.barged_in,
                .partial_reply = result.partial_reply,
            }, .{}) catch continue;
            state.sendJson(reply_json) catch {};
        }
    }

    /// One binary audio frame from the client: s16 PCM into the
    /// ASR pump + energy VAD, and a turn when the endpoint fires.
    fn duplexOnAudio(self: *Server, state: *DuplexState, data: []const u8) !void {
        _ = self;
        // s16 PCM, 24 kHz, mono, little-endian. An odd trailing
        // byte is dropped (a whole sample is needed).
        const n_samples = data.len / 2;
        if (n_samples == 0) return;
        state.scratch.clearRetainingCapacity();
        try state.scratch.ensureTotalCapacity(state.alloc, n_samples);
        for (0..n_samples) |i| {
            const uv: u16 = @as(u16, data[i * 2]) | (@as(u16, data[i * 2 + 1]) << 8);
            const v: i16 = @bitCast(uv);
            state.scratch.appendAssumeCapacity(@as(f32, @floatFromInt(v)) / 32768.0);
        }
        // Feed the pump (it batches to the family's chunk) and the
        // energy VAD (Moonshine emits no VAD events until finish,
        // so the tracker would never see a segment without it).
        const events = try state.live.pushMic(state.scratch.items, live_audio.sample_rate, 1);
        defer {
            for (events) |*ev| ev.deinit(state.alloc);
            state.alloc.free(events);
        }
        for (events) |ev| {
            if (ev.text) |t| {
                const partial = std.json.Stringify.valueAlloc(state.alloc, DuplexPartialJson{ .text = t }, .{}) catch continue;
                state.sendJson(partial) catch {};
            }
        }
        if (state.energy.feed(state.scratch.items)) |act| try state.live.tracker.feed(act);
        // Collect the turn's audio (the downlink transcribes it
        // with the offline session when the endpoint fires).
        try state.pending.appendSlice(state.alloc, state.scratch.items);
        const new_speech = state.live.tracker.segmentCount() > state.segments_at_turn_start;
        if (new_speech and state.live.endpointDetected(state.live.pushed_samples)) {
            const turn_audio = try state.alloc.dupe(f32, state.pending.items);
            if (!state.turn_queue.tryPush(.{ .kind = .audio, .audio = turn_audio })) {
                state.alloc.free(turn_audio);
                const err_json = std.json.Stringify.valueAlloc(state.alloc, DuplexErrorJson{ .message = "turn queue full" }, .{}) catch return;
                try state.sendJson(err_json);
            }
            state.pending.clearRetainingCapacity();
            state.segments_at_turn_start = state.live.tracker.segmentCount();
        }
    }

    /// One text control message from the client. Returns true when
    /// the connection should close (a "close" control).
    fn duplexOnControl(self: *Server, state: *DuplexState, data: []const u8) !bool {
        const parsed = oneapi.parseJsonBody(DuplexControl, state.alloc, data) orelse {
            const err_json = std.json.Stringify.valueAlloc(state.alloc, DuplexErrorJson{ .message = "bad control message (expected {\"type\":\"text\"|\"interrupt\"|\"close\"})" }, .{}) catch return false;
            try state.sendJson(err_json);
            return false;
        };
        defer parsed.deinit();
        const kind = parsed.value.@"type";
        if (std.mem.eql(u8, kind, "text")) {
            const text = parsed.value.text orelse {
                const err_json = std.json.Stringify.valueAlloc(state.alloc, DuplexErrorJson{ .message = "a text control needs a \"text\" field" }, .{}) catch return false;
                try state.sendJson(err_json);
                return false;
            };
            const owned = try state.alloc.dupe(u8, text);
            if (!state.turn_queue.tryPush(.{ .kind = .text, .text = owned })) {
                state.alloc.free(owned);
                const err_json = std.json.Stringify.valueAlloc(state.alloc, DuplexErrorJson{ .message = "turn queue full" }, .{}) catch return false;
                try state.sendJson(err_json);
            }
            return false;
        } else if (std.mem.eql(u8, kind, "interrupt")) {
            // Feature 4 over the socket: stop the turn (the atomic
            // cancel), reset the streaming TTS session (a fresh
            // synthesis starts clean), flush the output ring.
            const discarded = self.interruptConversation(state.conv_id) orelse 0;
            state.live.stopSpeaking() catch {};
            const ack = std.json.Stringify.valueAlloc(state.alloc, DuplexInterruptedJson{ .discarded = discarded }, .{}) catch return false;
            try state.sendJson(ack);
            return false;
        } else if (std.mem.eql(u8, kind, "close")) {
            state.closed.store(true, .release);
            return true;
        } else {
            const err_json = std.json.Stringify.valueAlloc(state.alloc, DuplexErrorJson{ .message = "unknown control type (expected \"text\"|\"interrupt\"|\"close\")" }, .{}) catch return false;
            try state.sendJson(err_json);
            return false;
        }
    }

    /// The uplink: read WebSocket frames until the client goes
    /// away. Runs in the worker thread.
    fn duplexReadLoop(self: *Server, state: *DuplexState) void {
        const ready_json = std.json.Stringify.valueAlloc(state.alloc, DuplexReadyJson{ .conversation_id = state.conv_id }, .{}) catch return;
        state.sendJson(ready_json) catch return;
        while (!state.closed.load(.acquire)) {
            const msg = state.ws.readSmallMessage() catch break;
            switch (msg.opcode) {
                .binary => self.duplexOnAudio(state, msg.data) catch |err| {
                    const err_json = std.json.Stringify.valueAlloc(state.alloc, DuplexErrorJson{ .message = @errorName(err) }, .{}) catch break;
                    state.sendJson(err_json) catch break;
                },
                .text => {
                    if (self.duplexOnControl(state, msg.data) catch false) break;
                },
                .ping => state.sendPong() catch break,
                else => {},
            }
        }
    }

    /// Full-duplex audio (Feature 3): GET /v1/stream upgrades to
    /// a WebSocket. The ASR model must load before the upgrade (a
    /// missing model is a 503 while the connection is still HTTP);
    /// the TTS model is optional (a machine too small for it still
    /// gets transcripts + text replies, with tts unavailable).
    fn handleStream(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        const upgrade = std.http.Server.Request.upgradeRequested(req);
        const key = switch (upgrade) {
            .websocket => |k| k orelse return self.respondError(alloc, req, .bad_request, "websocket upgrade needs a sec-websocket-key header"),
            else => return self.respondError(alloc, req, .bad_request, "this endpoint needs a websocket upgrade (GET /v1/stream with Upgrade: websocket)"),
        };
        if (self.eng == null)
            return self.respondError(alloc, req, .engine_unavailable, "no engine configured (this server has no models)");
        const eng = &self.eng.?;
        // Load the ASR model + create the sessions before the
        // upgrade, so a failure here is still an HTTP error.
        eng.loadModelsForTask(.asr) catch |err|
            return self.respondError(alloc, req, .asr_unavailable, @errorName(err));
        const asr_model = pickAsrModel(&eng.cfg) orelse
            return self.respondError(alloc, req, .asr_unavailable, "no asr model in config");
        const state = try alloc.create(DuplexState);
        state.* = .{
            .server = self,
            .alloc = alloc,
            .io = self.io,
            .ws = undefined,
            .conv_id = undefined,
            .asr_stream = undefined,
            .asr_turn = undefined,
            .tts_stream = null,
            .live = undefined,
            .energy = vad.EnergyVad.init(live_audio.sample_rate),
            .pending = .empty,
            .turn_queue = try memory.BoundedQueue(DuplexTurn).init(alloc, self.io, 4),
            .scratch = .empty,
        };
        errdefer {
            state.turn_queue.deinit(alloc);
            state.pending.deinit(alloc);
            state.scratch.deinit(alloc);
            alloc.destroy(state);
        }
        state.asr_stream = eng.createSession(asr_model.name, .asr, .streaming) catch |err|
            return self.respondError(alloc, req, .asr_unavailable, @errorName(err));
        errdefer state.asr_stream.deinit(self.alloc);
        state.asr_turn = eng.createSession(asr_model.name, .asr, .offline) catch |err|
            return self.respondError(alloc, req, .asr_unavailable, @errorName(err));
        errdefer state.asr_turn.deinit(self.alloc);
        // The TTS session is optional: a machine too small for the
        // model still gets transcripts + text replies.
        if (pickModel(&eng.cfg, null, .tts)) |tts_model| {
            const fits = if (std.Io.Dir.cwd().statFile(self.io, tts_model.file, .{})) |st| switch (oneapi.FitCheck.check(self.alloc, self.io, st.size)) {
                .fits => true,
                else => false,
            } else |_| false;
            if (fits) {
                eng.loadModelsForTask(.tts) catch {};
                if (eng.createSession(tts_model.name, .tts, .streaming)) |s| {
                    state.tts_stream = s;
                } else |_| {}
            }
        }
        errdefer if (state.tts_stream) |*s| s.deinit(self.alloc);
        // The LiveStream pump (over the streaming ASR session).
        state.live = streaming.LiveStream.init(alloc, &state.asr_stream, if (state.tts_stream) |*s| s else null, live_audio.sample_rate);
        errdefer state.live.deinit();
        state.asr_stream.streamStart(alloc, null) catch |err|
            return self.respondError(alloc, req, .asr_unavailable, @errorName(err));
        state.live.configureChunking() catch {};
        // Register the conversation (so the HTTP interrupt endpoint
        // can target it too) and wire the duplex sessions into it.
        const entry = self.createConversationEntry("v1", "en") catch |err|
            return self.respondError(alloc, req, .internal, @errorName(err));
        state.conv_id = entry.conv.session.id;
        if (pickModel(&eng.cfg, null, .tts)) |tts_model| {
            entry.conv.session.reference_wav = tts_model.reference_wav;
            entry.conv.session.reference_text = tts_model.reference_text;
        }
        entry.conv.asr = &state.asr_turn;
        if (state.tts_stream) |*s| entry.conv.tts = s;
        entry.conv.on_tts_audio = duplexTtsDeliver;
        entry.conv.tts_audio_ctx = state;
        // Upgrade (the 101) — everything is ready.
        state.ws = req.respondWebSocket(.{ .key = key }) catch |err| return err;
        // The downlink runs turns while the uplink reads.
        const downlink = std.Thread.spawn(.{}, duplexDownlink, .{state}) catch |err| {
            // No downlink thread: the uplink cannot run turns, so
            // close the connection rather than serve a half-duplex
            // socket that silently drops turns.
            state.closed.store(true, .release);
            state.turn_queue.close();
            if (state.tts_stream) |*s| s.deinit(self.alloc);
            state.asr_turn.deinit(self.alloc);
            state.asr_stream.deinit(self.alloc);
            state.live.deinit();
            state.turn_queue.deinit(alloc);
            state.pending.deinit(alloc);
            state.scratch.deinit(alloc);
            alloc.destroy(state);
            return err;
        };
        self.duplexReadLoop(state);
        // The client is gone: stop the downlink, join it, clean up.
        state.closed.store(true, .release);
        state.turn_queue.close();
        downlink.join();
        if (state.tts_stream) |*s| s.deinit(self.alloc);
        state.asr_turn.deinit(self.alloc);
        state.asr_stream.deinit(self.alloc);
        state.live.deinit();
        state.turn_queue.deinit(alloc);
        state.pending.deinit(alloc);
        state.scratch.deinit(alloc);
        alloc.destroy(state);
    }

    fn handleConversationAsk(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request, id: []const u8) !void {
        // Acquisition protocol (Fix 2): see handleConversationGet.
        // The entry's mu is held across processText, so two asks
        // for the same conversation serialize.
        self.sessions_mu.lockUncancelable(self.io);
        const entry = self.sessions.get(id) orelse {
            self.sessions_mu.unlock(self.io);
            return self.respondError(alloc, req, .session_not_found, "no conversation with that id");
        };
        entry.mu.lockUncancelable(self.io);
        self.sessions_mu.unlock(self.io);
        defer entry.mu.unlock(self.io);
        const body = try self.readJsonBody(alloc, req) orelse return self.respondError(alloc, req, .bad_request, "missing or empty JSON body");
        var parsed = oneapi.parseJsonBody(oneapi.AskRequest, alloc, body) orelse
            return self.respondError(alloc, req, .bad_request, "body is not a valid ask request ({\"text\": \"...\"})");
        defer parsed.deinit();
        const text = parsed.value.text orelse
            return self.respondError(alloc, req, .bad_request, "ask needs a \"text\" field");
        var result = entry.conv.processText(text) catch |err|
            return self.respondError(alloc, req, .internal, @errorName(err));
        defer result.deinit(self.alloc);
        return self.json(alloc, req, .ok, .{
            .id = id,
            .transcript = result.transcript,
            .reply = result.reply,
            .asr = @tagName(result.asr),
            .brain = @tagName(result.brain),
            .brain_note = result.brain_note,
            .tts = @tagName(result.tts),
            .pulse = @tagName(result.pulse),
            .pulse_note = result.pulse_note,
            .pulse_context = result.pulse_context,
            .barged_in = result.barged_in,
            .turns = entry.conv.session.turnCount(),
            .partial_reply = result.partial_reply,
            .interrupt_text = result.interrupt_text,
        });
    }

    fn handleConversationDelete(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request, id: []const u8) !void {
        self.sessions_mu.lockUncancelable(self.io);
        const kv = self.sessions.fetchRemove(id) orelse {
            self.sessions_mu.unlock(self.io);
            return self.respondError(alloc, req, .session_not_found, "no conversation with that id");
        };
        // Remove from the eviction order too.
        for (self.session_order.items, 0..) |oid, i| {
            if (std.mem.eql(u8, oid, id)) {
                _ = self.session_order.orderedRemove(i);
                break;
            }
        }
        self.sessions_mu.unlock(self.io);
        // Deinit under the entry's mu (see the eviction comment in
        // handleConversationCreate): an in-flight ask finishes
        // first, and the entry is already out of the map.
        kv.value.mu.lockUncancelable(self.io);
        kv.value.deinit(self.alloc);
        self.alloc.destroy(kv.value);
        return self.respondJson(req, .ok, "{\"deleted\":true}");
    }

    fn handleModelInstall(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        if (self.eng == null)
            return self.respondError(alloc, req, .engine_unavailable, "no engine configured — start the server with a config file");
        const eng = &self.eng.?;
        const body = try self.readJsonBody(alloc, req) orelse return self.respondError(alloc, req, .bad_request, "missing or empty JSON body");
        var parsed = oneapi.parseJsonBody(oneapi.ModelInstallRequest, alloc, body) orelse
            return self.respondError(alloc, req, .bad_request, "body is not a valid install request ({\"path\": \"...\", \"name\": \"...\", \"kind\": \"stt|tts|vad\"})");
        defer parsed.deinit();
        const src_path = parsed.value.path orelse
            return self.respondError(alloc, req, .bad_request, "install needs a \"path\" field (local file — the engine never downloads weights)");
        const name = parsed.value.name orelse std.Io.Dir.path.basename(src_path);
        const kind_name = parsed.value.kind orelse "stt";
        const kind = config.ModelKind.fromName(kind_name) orelse
            return self.respondError(alloc, req, .bad_request, "kind must be one of stt, tts, vad");
        const rec = models.installModel(alloc, self.io, &eng.registry, src_path, name, kind, self.opts.models_dir) catch |err| switch (err) {
            error.InvalidExtension => return self.respondError(alloc, req, .bad_request, "model file must end .gguf or .onnx"),
            error.ModelKindMismatch => return self.respondError(alloc, req, .bad_request, "kind does not match the file extension (.onnx is vad only, .gguf is stt/tts)"),
            error.ModelLoaded => return self.respondError(alloc, req, .model_loaded, "a loaded model with that name already exists"),
            error.RegistryFull => return self.respondError(alloc, req, .registry_full, "model registry is full"),
            error.FileNotFound => return self.respondError(alloc, req, .model_not_found, "no such file at the given path"),
            else => return self.respondError(alloc, req, .internal, @errorName(err)),
        };
        const body_out = try std.fmt.allocPrint(alloc, "{{\"name\":\"{s}\",\"kind\":\"{s}\",\"file\":\"{s}\",\"size_bytes\":{d},\"loaded\":false}}", .{
            try oneapi.jsonEscape(alloc, rec.name),
            @tagName(rec.kind),
            try oneapi.jsonEscape(alloc, rec.path),
            rec.size_bytes,
        });
        return self.respondJson(req, .created, body_out);
    }

    fn handleModelRemove(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request, name: []const u8) !void {
        if (self.eng == null)
            return self.respondError(alloc, req, .engine_unavailable, "no engine configured — start the server with a config file");
        const eng = &self.eng.?;
        models.removeModel(alloc, self.io, &eng.registry, name, self.opts.models_dir) catch |err| switch (err) {
            error.ModelNotFound => return self.respondError(alloc, req, .model_not_found, "no model with that name"),
            error.ModelLoaded => return self.respondError(alloc, req, .model_loaded, "refusing to remove a loaded model — unload it via the runtime first"),
            else => return self.respondError(alloc, req, .internal, @errorName(err)),
        };
        return self.respondJson(req, .ok, "{\"deleted\":true}");
    }

    /// Load the ASR model + session on first use. The failure is
    /// sticky: a model that cannot load will not load on retry, so
    /// the error is recorded once and returned as 503 afterwards.
    /// Locking wrapper for ensureAsrLocked (tests and one-shot
    /// callers). Request handlers use ensureAsrLocked directly
    /// under asr_mu, held across the run.
    fn ensureAsr(self: *Server) !*runtime.Session {
        self.asr_mu.lockUncancelable(self.io);
        defer self.asr_mu.unlock(self.io);
        return self.ensureAsrLocked();
    }

    /// Create (once) and return the shared ASR session. Caller
    /// holds asr_mu: the check, the load, and the store must be
    /// atomic, and the session must not be dropped under a running
    /// inference (Fix 2).
    fn ensureAsrLocked(self: *Server) !*runtime.Session {
        if (self.asr) |*s| return s;
        if (self.asr_failed) return error.AsrUnavailable;
        if (self.eng == null) {
            self.asr_failed = true;
            self.asr_error = "no engine configured";
            return error.AsrUnavailable;
        }
        const eng = &self.eng.?;
        eng.loadModelsForTask(.asr) catch |err| {
            self.asr_failed = true;
            self.asr_error = @errorName(err);
            return error.AsrUnavailable;
        };
        const model = pickAsrModel(&eng.cfg) orelse {
            self.asr_failed = true;
            self.asr_error = "no asr model in config";
            return error.AsrUnavailable;
        };
        // Session creation is transient (Fix 8): a failed session
        // must not poison the server — only the error string is
        // recorded, not the sticky flag, so the next request
        // retries session creation. A failed model LOAD (above)
        // stays sticky: the file will not appear mid-run.
        const session = eng.createSession(model.name, .asr, .offline) catch |err| {
            self.asr_error = @errorName(err);
            return err;
        };
        self.asr = session;
        return &self.asr.?;
    }

    /// Drop the cached ASR session so the next request recreates a
    /// fresh one. The loaded model stays loaded — only the session
    /// goes (Fix 8). Caller holds asr_mu, or no worker can run
    /// (deinit).
    fn dropAsrSessionLocked(self: *Server) void {
        if (self.asr) |*s| s.deinit(self.alloc);
        self.asr = null;
    }

    /// Drop the cached TTS session (same as dropAsrSessionLocked).
    /// The decoded reference clip is independent of the session and
    /// stays cached. Caller holds tts_mu, or no worker can run.
    fn dropTtsSessionLocked(self: *Server) void {
        if (self.tts) |*s| s.deinit(self.alloc);
        self.tts = null;
    }

    /// Locking wrapper for ensureTtsLocked (tests and one-shot
    /// callers). Request handlers use ensureTtsLocked directly
    /// under tts_mu, held across the run.
    fn ensureTts(self: *Server) !*runtime.Session {
        self.tts_mu.lockUncancelable(self.io);
        defer self.tts_mu.unlock(self.io);
        return self.ensureTtsLocked();
    }

    /// TTS twin of ensureAsrLocked: the model, its session, and the decoded
    /// speaker reference clip are loaded once and kept alive across
    /// requests. Before this, handleInferTts re-loaded the 1.9 GB
    /// model, created a session, and re-read the reference WAV on
    /// every single request. Caller holds tts_mu (Fix 2).
    fn ensureTtsLocked(self: *Server) !*runtime.Session {
        if (self.tts) |*s| return s;
        if (self.tts_failed) return error.TtsUnavailable;
        if (self.eng == null) {
            self.tts_failed = true;
            self.tts_error = "no engine configured";
            return error.TtsUnavailable;
        }
        const eng = &self.eng.?;
        eng.loadModelsForTask(.tts) catch |err| {
            self.tts_failed = true;
            self.tts_error = @errorName(err);
            return error.TtsUnavailable;
        };
        const model = pickModel(&eng.cfg, null, .tts) orelse {
            self.tts_failed = true;
            self.tts_error = "no tts model in config";
            return error.TtsUnavailable;
        };
        // Session creation is transient (Fix 8): see ensureAsr.
        const session = eng.createSession(model.name, .tts, .offline) catch |err| {
            self.tts_error = @errorName(err);
            return err;
        };
        self.tts = session;
        self.tts_ref_wav = runtime.loadReferenceWav(self.alloc, self.io, model.reference_wav);
        self.tts_loads += 1;
        return &self.tts.?;
    }

    /// What `warmup` did (Feature 7). Notes are static strings:
    /// "ok", "skipped: <reason>", or "failed: <reason>". Warmup
    /// never fails startup — a leg that cannot warm reports it
    /// here and the server still serves (that leg answers 503 per
    /// request, as before).
    pub const WarmupResult = struct {
        asr_warmed: bool,
        asr_note: []const u8,
        tts_warmed: bool,
        tts_note: []const u8,
    };

    /// One warmup leg: whether it warmed, and the note for the log.
    const WarmupLeg = struct {
        warmed: bool,
        note: []const u8,
    };

    /// Model warm-up (Feature 7): page the weights in before the
    /// first request, so the first ASR call costs ~1 s instead of
    /// ~6 s cold. ASR: load the model, create the session, run
    /// 100 ms of silence through it. TTS: only when the model fits
    /// this machine (FitCheck); then load it and run a one-word
    /// synthesis. The legs are independent — a failed ASR leg never
    /// skips the TTS leg. Called once at startup, before workers
    /// spawn; the locks are taken for protocol consistency.
    pub fn warmup(self: *Server) WarmupResult {
        if (self.eng == null) return .{
            .asr_warmed = false,
            .asr_note = "skipped: no engine configured",
            .tts_warmed = false,
            .tts_note = "skipped: no engine configured",
        };
        const asr = self.warmupAsr();
        const tts = self.warmupTts();
        return .{
            .asr_warmed = asr.warmed,
            .asr_note = asr.note,
            .tts_warmed = tts.warmed,
            .tts_note = tts.note,
        };
    }

    fn warmupAsr(self: *Server) WarmupLeg {
        if (self.eng == null)
            return .{ .warmed = false, .note = "skipped: no engine configured" };
        self.asr_mu.lockUncancelable(self.io);
        defer self.asr_mu.unlock(self.io);
        const asr = self.ensureAsrLocked() catch {
            return .{ .warmed = false, .note = "failed: asr model or session unavailable" };
        };
        // 100 ms of silence at 24 kHz: enough to run the graph once
        // (proven: offline ASR accepts it and returns, see the
        // warmup test), cheap enough to be startup noise.
        const silence = std.mem.zeroes([2400]f32);
        const request = runtime.Request{
            .task = .asr,
            .mode = .offline,
            .audio = &silence,
            .sample_rate = 24000,
            .channels = 1,
            .language = "en",
        };
        var resp = asr.run(self.io, self.alloc, request) catch |err| {
            // A failed warmup run may leave the session in a bad
            // state: drop it so the first request recreates a
            // fresh one (Fix 8).
            self.dropAsrSessionLocked();
            self.asr_error = @errorName(err);
            return .{ .warmed = false, .note = "failed: asr warmup run failed" };
        };
        defer resp.deinit();
        return .{ .warmed = true, .note = "ok" };
    }

    fn warmupTts(self: *Server) WarmupLeg {
        if (self.eng == null)
            return .{ .warmed = false, .note = "skipped: no engine configured" };
        const eng = &self.eng.?;
        const tts_model = pickModel(&eng.cfg, null, .tts) orelse
            return .{ .warmed = false, .note = "skipped: no tts model configured" };
        const size = models.fileSize(self.io, tts_model.file) catch 0;
        switch (oneapi.FitCheck.check(self.alloc, self.io, size)) {
            .too_big => return .{ .warmed = false, .note = "skipped: tts model does not fit in free memory" },
            .unknown, .fits => {},
        }
        self.tts_mu.lockUncancelable(self.io);
        defer self.tts_mu.unlock(self.io);
        const tts_session = self.ensureTtsLocked() catch {
            return .{ .warmed = false, .note = "failed: tts model or session unavailable" };
        };
        const ref_wav = self.tts_ref_wav;
        const request = runtime.Request{
            .task = .tts,
            .mode = .offline,
            .text = "hello",
            .language = "en",
            .voice = tts_model.voice,
            .reference_audio = if (ref_wav) |w| w.samples else null,
            .reference_rate = if (ref_wav) |w| w.sample_rate else 24000,
            .reference_channels = if (ref_wav) |w| w.channels else 1,
            .reference_text = tts_model.reference_text,
        };
        var resp = tts_session.run(self.io, self.alloc, request) catch |err| {
            self.dropTtsSessionLocked();
            self.tts_error = @errorName(err);
            return .{ .warmed = false, .note = "failed: tts warmup run failed" };
        };
        defer resp.deinit();
        return .{ .warmed = true, .note = "ok" };
    }

    fn handleInfer(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request, raw_target: []const u8) !void {
        const task = queryValue(raw_target, "task") orelse "asr";
        if (std.mem.eql(u8, task, "vad")) return self.handleInferVad(alloc, req);
        if (std.mem.eql(u8, task, "tts")) {
            if (std.mem.eql(u8, queryValue(raw_target, "mode") orelse "offline", "streaming"))
                return self.handleInferTtsStreaming(alloc, req, raw_target);
            return self.handleInferTts(alloc, req, raw_target);
        }
        if (!std.mem.eql(u8, task, "asr")) {
            return self.respondError(alloc, req, .bad_request, "task must be one of asr, tts, vad");
        }
        if (std.mem.eql(u8, queryValue(raw_target, "mode") orelse "offline", "streaming"))
            return self.handleInferAsrStreaming(alloc, req, raw_target);
        if (self.eng == null)
            return self.respondError(alloc, req, .engine_unavailable, "no engine configured — start the server with a config file");
        const body = self.readBody(alloc, req, self.opts.max_body_bytes) catch |err| switch (err) {
            error.TooLarge => return self.respondError(alloc, req, .too_large, "WAV body over the 8 MiB cap"),
            error.BadExpectation => return self.respondError(alloc, req, .bad_request, "unsupported Expect header (only 100-continue)"),
            else => return self.respondError(alloc, req, .internal, @errorName(err)),
        } orelse return self.respondError(alloc, req, .bad_request, "infer needs a WAV body");
        var wav = audio.parseWav(alloc, body) catch
            return self.respondError(alloc, req, .bad_request, "body is not a valid WAV file");
        defer wav.deinit(alloc);
        const lang = queryValue(raw_target, "language") orelse "en";
        const started_ms = models.nowMs(self.io);
        // Feature 7: serve a cached transcript without loading the
        // model or running inference. The borrowed text is duped
        // immediately — another worker's put may invalidate it.
        if (self.cache.getAsr(lang, wav.samples) catch null) |cached| {
            const text = try alloc.dupe(u8, cached);
            const latency_ms: f64 = @floatFromInt(models.nowMs(self.io) - started_ms);
            var model_name: []const u8 = "asr";
            if (self.eng) |*e| {
                if (pickAsrModel(&e.cfg)) |m| model_name = m.name;
            }
            return self.json(alloc, req, .ok, .{
                .task = "asr",
                .model = model_name,
                .text = text,
                .language = lang,
                .latency_ms = latency_ms,
                .cached = true,
            });
        }
        // asr_mu is held across ensure + run (Fix 2): the session
        // is not thread-safe, and a failed run must not drop it
        // under another worker's run. The lock is released before
        // the response is written.
        self.asr_mu.lockUncancelable(self.io);
        const asr = self.ensureAsrLocked() catch {
            self.asr_mu.unlock(self.io);
            const msg = try std.fmt.allocPrint(alloc, "ASR unavailable: {s}", .{self.asr_error});
            return self.respondError(alloc, req, .asr_unavailable, msg);
        };
        // The family name borrows from the C++ session object, so
        // it is copied under the lock: another worker may drop the
        // session after unlock, and the response below runs after.
        const family = alloc.dupe(u8, asr.family()) catch |err| {
            self.asr_mu.unlock(self.io);
            return err;
        };
        const request = runtime.Request{
            .task = .asr,
            .mode = .offline,
            .audio = wav.samples,
            .sample_rate = wav.sample_rate,
            .channels = wav.channels,
            .language = lang,
        };
        var resp = asr.run(self.io, alloc, request) catch |err| {
            // A failed run may leave the session in bad state: drop
            // it so the next request recreates a fresh one (Fix 8).
            self.dropAsrSessionLocked();
            self.asr_mu.unlock(self.io);
            return self.respondError(alloc, req, .internal, @errorName(err));
        };
        self.asr_mu.unlock(self.io);
        defer resp.deinit();
        const text = resp.text() catch |err|
            return self.respondError(alloc, req, .internal, @errorName(err));
        // Feature 7: cache the transcript for the next identical
        // request. Best-effort: a cache failure never fails the
        // response (the cache dupes the text, so resp may free).
        self.cache.putAsr(lang, wav.samples, text.text) catch {};
        const latency_ms: f64 = @floatFromInt(models.nowMs(self.io) - started_ms);
        self.metrics.recordAsrLatency(latency_ms);
        return self.json(alloc, req, .ok, .{
            .task = "asr",
            .model = family,
            .text = text.text,
            .language = text.language,
            .latency_ms = latency_ms,
            .cached = false,
        });
    }

    /// Time-to-first-result state for one streaming request
    /// (Feature 1): t0 is set when the first chunk is pushed, and
    /// the first text-bearing event records the elapsed time once.
    const StreamTtfr = struct {
        metrics: *oneapi.Metrics,
        t0_ms: i64,
        recorded: bool = false,

        fn record(self: *StreamTtfr, io: std.Io) void {
            if (self.recorded) return;
            self.recorded = true;
            self.metrics.recordAsrTtfr(@floatFromInt(models.nowMs(io) - self.t0_ms));
        }
    };

    /// Write one batch of drained pump events as NDJSON lines, and
    /// record time-to-first-result on the first text-bearing event.
    fn writeStreamEvents(self: *Server, bw: *std.http.BodyWriter, ttfr: *StreamTtfr, events: []const streaming.PumpedEvent) !void {
        for (events) |ev| {
            for (ev.vad) |act| {
                try std.json.Stringify.value(.{
                    .type = "vad",
                    .kind = @tagName(act.kind),
                    .sample = act.sample,
                    .probability = act.probability,
                }, .{}, &bw.writer);
                try bw.writer.writeAll("\n");
            }
            if (ev.text) |t| {
                try std.json.Stringify.value(.{
                    .type = "partial",
                    .text = t,
                    .final = ev.is_final,
                }, .{}, &bw.writer);
                try bw.writer.writeAll("\n");
                ttfr.record(self.io);
            }
        }
        try bw.flush();
    }

    /// The streaming body: feed the WAV through the live stream in
    /// 10 ms frames (LiveStream batches to the family chunk), write
    /// NDJSON events as the pump drains them, then finish and write
    /// the final line. Returns the first backend error, if any — the
    /// caller turns it into an NDJSON error line (the headers are
    /// already sent, so no 500 is possible anymore).
    fn streamAsrBody(
        self: *Server,
        alloc: std.mem.Allocator,
        bw: *std.http.BodyWriter,
        live: *streaming.LiveStream,
        session: *runtime.Session,
        samples: []const f32,
        sample_rate: u32,
        channels: u8,
        frame_len: usize,
        ttfr: *StreamTtfr,
    ) !void {
        var offset: usize = 0;
        while (offset < samples.len) {
            const end = @min(offset + frame_len * channels, samples.len);
            const chunk = samples[offset..end];
            const events = try live.pushMic(chunk, sample_rate, channels);
            defer {
                for (events) |*ev| ev.deinit(alloc);
                alloc.free(events);
            }
            try self.writeStreamEvents(bw, ttfr, events);
            offset = end;
        }
        // Flush the tail (< one chunk) so the last audio reaches
        // the backend before streamFinish (Fix 5).
        {
            const events = try live.flush();
            defer {
                for (events) |*ev| ev.deinit(alloc);
                alloc.free(events);
            }
            try self.writeStreamEvents(bw, ttfr, events);
        }
        var resp = try session.streamFinish();
        defer resp.deinit();
        const t = try resp.text();
        try std.json.Stringify.value(.{
            .type = "final",
            .text = t.text,
            .language = t.language,
        }, .{}, &bw.writer);
        try bw.writer.writeAll("\n");
        ttfr.record(self.io);
    }

    /// Streaming ASR (Feature 1): POST /v1/infer?task=asr&mode=streaming.
    /// The request body is a complete WAV (same caps as the offline
    /// path); the RESPONSE streams NDJSON lines as the pump drains
    /// events. Moonshine via audio.cpp 0.9.5 emits no partial
    /// transcripts (verified on 6.4 s and 19 s clips), so in practice
    /// the only text line is the final one — the protocol is in
    /// place and partials will flow if a future backend emits them.
    /// A fresh streaming session is created per request (the model
    /// stays loaded, Fix 3) and dropped at the end, so no re-arm
    /// state can go stale. The session is its own handle, so the run
    /// does not hold asr_mu (separate handles may run concurrently
    /// per the audio.cpp header); creation is serialized inside the
    /// engine (rt_mu, Fix 2). The request body is read whole before
    /// streaming starts: true incremental upload (processing a
    /// chunked request body as it arrives) is a later step — the
    /// response already streams.
    fn handleInferAsrStreaming(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request, raw_target: []const u8) !void {
        if (self.eng == null)
            return self.respondError(alloc, req, .engine_unavailable, "no engine configured — start the server with a config file");
        const eng = &self.eng.?;
        const body = self.readBody(alloc, req, self.opts.max_body_bytes) catch |err| switch (err) {
            error.TooLarge => return self.respondError(alloc, req, .too_large, "WAV body over the 8 MiB cap"),
            error.BadExpectation => return self.respondError(alloc, req, .bad_request, "unsupported Expect header (only 100-continue)"),
            else => return self.respondError(alloc, req, .internal, @errorName(err)),
        } orelse return self.respondError(alloc, req, .bad_request, "infer needs a WAV body");
        var wav = audio.parseWav(alloc, body) catch
            return self.respondError(alloc, req, .bad_request, "body is not a valid WAV file");
        defer wav.deinit(alloc);
        // The language comes from the final transcript, not the query.
        _ = raw_target;
        eng.loadModelsForTask(.asr) catch |err| {
            const msg = try std.fmt.allocPrint(alloc, "ASR unavailable: {t}", .{err});
            return self.respondError(alloc, req, .asr_unavailable, msg);
        };
        const model = pickAsrModel(&eng.cfg) orelse
            return self.respondError(alloc, req, .asr_unavailable, "no asr model in config");
        var session = eng.createSession(model.name, .asr, .streaming) catch |err| {
            const msg = try std.fmt.allocPrint(alloc, "ASR unavailable: {t}", .{err});
            return self.respondError(alloc, req, .asr_unavailable, msg);
        };
        // Deinit with the SERVER allocator, not the request arena:
        // the session was created from the runtime's allocator
        // (rt.alloc == self.alloc), and the arena's free is a
        // no-op — deiniting with the arena leaks the 4-byte backend
        // name copy on every streaming request.
        defer session.deinit(self.alloc);
        session.streamStart(alloc, null) catch |err| {
            const msg = try std.fmt.allocPrint(alloc, "ASR stream failed to start ({t})", .{err});
            return self.respondError(alloc, req, .internal, msg);
        };
        var live = streaming.LiveStream.init(alloc, &session, null, wav.sample_rate);
        defer live.deinit();
        // Adopt the family's preferred chunk size; a failure leaves
        // the LiveStream default (80 ms).
        live.configureChunking() catch {};
        var buf: [4096]u8 = undefined;
        var bw = try req.respondStreaming(&buf, .{
            .respond_options = .{
                .status = .ok,
                .keep_alive = false,
                .extra_headers = &.{.{ .name = "content-type", .value = "application/x-ndjson" }},
            },
        });
        var ttfr = StreamTtfr{ .metrics = &self.metrics, .t0_ms = models.nowMs(self.io) };
        self.streamAsrBody(alloc, &bw, &live, &session, wav.samples, wav.sample_rate, wav.channels, eng.frameLen(), &ttfr) catch |err| {
            // The headers are already sent: report the failure as
            // an NDJSON error line, not a 500.
            std.json.Stringify.value(.{ .type = "error", .message = @errorName(err) }, .{}, &bw.writer) catch {};
            bw.writer.writeAll("\n") catch {};
        };
        try bw.end();
    }

    fn handleInferVad(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        const body = self.readBody(alloc, req, self.opts.max_body_bytes) catch |err| switch (err) {
            error.TooLarge => return self.respondError(alloc, req, .too_large, "WAV body over the 8 MiB cap"),
            error.BadExpectation => return self.respondError(alloc, req, .bad_request, "unsupported Expect header (only 100-continue)"),
            else => return self.respondError(alloc, req, .internal, @errorName(err)),
        } orelse return self.respondError(alloc, req, .bad_request, "infer needs a WAV body");
        var wav = audio.parseWav(alloc, body) catch
            return self.respondError(alloc, req, .bad_request, "body is not a valid WAV file");
        defer wav.deinit(alloc);
        // Energy VAD (no model weights): feed in 20 ms frames and
        // turn start/end activity into segments.
        var detector = vad.EnergyVad.init(wav.sample_rate);
        var segments = std.ArrayList(VadSegmentJson).empty;
        const frame: usize = @max(1, wav.sample_rate / 50);
        var i: usize = 0;
        var open: ?i64 = null;
        while (i < wav.samples.len) : (i += frame) {
            const end = @min(i + frame, wav.samples.len);
            if (detector.feed(wav.samples[i..end])) |act| {
                switch (act.kind) {
                    .speech_start => open = act.sample,
                    .speech_end => {
                        if (open) |start| {
                            try segments.append(alloc, .{
                                .start_s = @as(f64, @floatFromInt(start)) / @as(f64, @floatFromInt(wav.sample_rate)),
                                .end_s = @as(f64, @floatFromInt(act.sample)) / @as(f64, @floatFromInt(wav.sample_rate)),
                            });
                            open = null;
                        }
                    },
                    .speech_segment => {},
                }
            }
        }
        if (open) |start| {
            try segments.append(alloc, .{
                .start_s = @as(f64, @floatFromInt(start)) / @as(f64, @floatFromInt(wav.sample_rate)),
                .end_s = wav.durationSeconds(),
            });
        }
        return self.json(alloc, req, .ok, .{ .task = "vad", .source = "energy", .segments = segments.items });
    }

    fn handleInferTts(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request, raw_target: []const u8) !void {
        if (self.eng == null)
            return self.respondError(alloc, req, .engine_unavailable, "no engine configured — start the server with a config file");
        const eng = &self.eng.?;
        var text: ?[]const u8 = queryValue(raw_target, "text");
        if (text == null) {
            if (try self.readJsonBody(alloc, req)) |body| {
                if (oneapi.parseJsonBody(oneapi.AskRequest, alloc, body)) |parsed| {
                    defer parsed.deinit();
                    text = parsed.value.text;
                }
            }
        }
        const speak = text orelse
            return self.respondError(alloc, req, .bad_request, "tts needs text (JSON {\"text\": \"...\"} or ?text=...)");
        const lang = queryValue(raw_target, "language") orelse "en";
        const tts_model = pickModel(&eng.cfg, null, .tts) orelse
            return self.respondError(alloc, req, .tts_unavailable, "no tts model configured");
        // Cache key voice: the model's voice, or the same "v1"
        // default the conversation path uses.
        const voice = tts_model.voice orelse "v1";
        // Feature 7: serve cached audio without loading the model.
        // The borrowed samples are duped immediately — another
        // worker's put may invalidate them. This check runs before
        // the FitCheck on purpose: a cache hit answers even on a
        // machine too small to load the model.
        if (self.cache.getTts(voice, lang, "infer", speak) catch null) |hit| {
            const samples = try alloc.dupe(f32, hit.samples);
            const wav_bytes = try audio.writeWav(alloc, samples, hit.sample_rate, hit.channels, .pcm16);
            try req.respond(wav_bytes, .{
                .status = .ok,
                .keep_alive = false,
                .extra_headers = &.{.{ .name = "content-type", .value = "audio/wav" }},
            });
            return;
        }
        const size = models.fileSize(self.io, tts_model.file) catch 0;
        switch (oneapi.FitCheck.check(alloc, self.io, size)) {
            .too_big => |free| {
                const msg = try std.fmt.allocPrint(alloc, "tts model {s} is {d} MB but only {d} MB is free — this machine cannot load it", .{
                    tts_model.name, size >> 20, free >> 20,
                });
                return self.respondError(alloc, req, .tts_unavailable, msg);
            },
            .unknown => {},
            .fits => {},
        }
        // tts_mu is held across load + ensure + run (Fix 2): the
        // session and the reference clip are shared, and audio.cpp
        // handles are not thread-safe. Released before the WAV is
        // written back (the response owns its audio by then).
        self.tts_mu.lockUncancelable(self.io);
        eng.loadModelsForTask(.tts) catch |err| {
            // A failed model load is permanent (Fix 8): the file
            // will not appear mid-run. The message still names the
            // model, as before.
            self.tts_failed = true;
            self.tts_error = @errorName(err);
            self.tts_mu.unlock(self.io);
            const msg = try std.fmt.allocPrint(alloc, "cannot load tts model {s} ({t})", .{ tts_model.name, err });
            return self.respondError(alloc, req, .tts_unavailable, msg);
        };
        const tts_session = self.ensureTtsLocked() catch {
            self.tts_mu.unlock(self.io);
            const msg = try std.fmt.allocPrint(alloc, "TTS unavailable: {s}", .{self.tts_error});
            return self.respondError(alloc, req, .tts_unavailable, msg);
        };
        const ref_wav = self.tts_ref_wav;
        const request = runtime.Request{
            .task = .tts,
            .mode = .offline,
            .text = speak,
            .language = lang,
            .voice = tts_model.voice,
            .reference_audio = if (ref_wav) |w| w.samples else null,
            .reference_rate = if (ref_wav) |w| w.sample_rate else 24000,
            .reference_channels = if (ref_wav) |w| w.channels else 1,
            .reference_text = tts_model.reference_text,
        };
        var resp = tts_session.run(self.io, alloc, request) catch |err| {
            // A failed run may leave the session in bad state: drop
            // it so the next request recreates a fresh one (Fix 8).
            self.dropTtsSessionLocked();
            self.tts_mu.unlock(self.io);
            const msg = try std.fmt.allocPrint(alloc, "tts inference failed ({t})", .{err});
            return self.respondError(alloc, req, .tts_unavailable, msg);
        };
        self.tts_mu.unlock(self.io);
        defer resp.deinit();
        const a = resp.audio() catch |err| {
            const msg = try std.fmt.allocPrint(alloc, "tts produced no audio ({t})", .{err});
            return self.respondError(alloc, req, .tts_unavailable, msg);
        };
        // Feature 7: cache the audio for the next identical
        // request. Best-effort: a cache failure never fails the
        // response.
        self.cache.putTts(voice, lang, "infer", speak, a.samples, a.sample_rate, a.channels) catch {};
        const wav_bytes = try audio.writeWav(alloc, a.samples, a.sample_rate, a.channels, .pcm16);
        try req.respond(wav_bytes, .{
            .status = .ok,
            .keep_alive = false,
            .extra_headers = &.{.{ .name = "content-type", .value = "audio/wav" }},
        });
    }

    /// Context for the streaming TTS chunk adapter (Feature 2):
    /// the chunked-response writer, an accumulator holding the whole
    /// streamed audio for the cache put, and the rate/channels the
    /// chunks carried. `cache_ok` goes false when an accumulation
    /// fails — the streamed audio already went out, so the cache
    /// put is skipped, not the response.
    const TtsStreamPcmCtx = struct {
        alloc: std.mem.Allocator,
        bw: *std.http.BodyWriter,
        audio: std.ArrayList(f32) = .empty,
        sample_rate: u32 = 24000,
        channels: u8 = 1,
        cache_ok: bool = true,

        fn chunk(ctx: *anyopaque, samples: []const f32, sample_rate: u32, channels: u8) anyerror!void {
            const c: *TtsStreamPcmCtx = @ptrCast(@alignCast(ctx));
            // Write the chunk as s16 PCM (same quantisation as
            // audio.writeWav's pcm16: clamp, round(s * 32767)).
            const pcm = try c.alloc.alloc(u8, samples.len * 2);
            defer c.alloc.free(pcm);
            for (samples, 0..) |s, i| {
                const clamped = @max(-1.0, @min(1.0, s));
                const v: i16 = @intFromFloat(@round(clamped * 32767.0));
                std.mem.writeInt(i16, pcm[i * 2 ..][0..2], v, .little);
            }
            try c.bw.writer.writeAll(pcm);
            if (c.cache_ok) {
                c.audio.appendSlice(c.alloc, samples) catch {
                    c.cache_ok = false;
                    c.audio.clearRetainingCapacity();
                };
            }
            c.sample_rate = sample_rate;
            c.channels = channels;
        }
    };

    /// Streaming TTS (Feature 2): POST /v1/infer?task=tts&mode=streaming.
    /// The response streams raw PCM16 (24 kHz, mono, little-endian)
    /// as chunked transfer — no WAV header (a stream has no total
    /// length up front); the format is in the x-sample-rate /
    /// x-channels headers, and the engine's TTS output is always
    /// 24 kHz mono. A cache hit streams the cached audio without
    /// loading the model (Feature 7, same as offline). A fresh
    /// streaming session is created per request (the model stays
    /// loaded, Fix 3) and dropped at the end, so no re-arm state
    /// can go stale; the reference clip is decoded per request
    /// (small, and it keeps the streaming path off the shared TTS
    /// session — no tts_mu held across the drain). Mid-stream
    /// errors cannot become a 500 (headers are sent): the stream
    /// just ends (the client sees a truncated body) and the failure
    /// is recorded in the metrics' last_error.
    fn handleInferTtsStreaming(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request, raw_target: []const u8) !void {
        if (self.eng == null)
            return self.respondError(alloc, req, .engine_unavailable, "no engine configured — start the server with a config file");
        const eng = &self.eng.?;
        var text: ?[]const u8 = queryValue(raw_target, "text");
        if (text == null) {
            if (try self.readJsonBody(alloc, req)) |body| {
                if (oneapi.parseJsonBody(oneapi.AskRequest, alloc, body)) |parsed| {
                    defer parsed.deinit();
                    text = parsed.value.text;
                }
            }
        }
        const speak = text orelse
            return self.respondError(alloc, req, .bad_request, "tts needs text (JSON {\"text\": \"...\"} or ?text=...)");
        const lang = queryValue(raw_target, "language") orelse "en";
        const tts_model = pickModel(&eng.cfg, null, .tts) orelse
            return self.respondError(alloc, req, .tts_unavailable, "no tts model configured");
        // Cache key voice: the model's voice, or the same "v1"
        // default the conversation path uses.
        const voice = tts_model.voice orelse "v1";
        // Cache first (same as offline): a hit answers even on a
        // machine too small to load the model.
        if (self.cache.getTts(voice, lang, "infer", speak) catch null) |hit| {
            const samples = try alloc.dupe(f32, hit.samples);
            const rate = try std.fmt.allocPrint(alloc, "{d}", .{hit.sample_rate});
            const chans = try std.fmt.allocPrint(alloc, "{d}", .{hit.channels});
            var buf: [4096]u8 = undefined;
            var bw = try req.respondStreaming(&buf, .{
                .respond_options = .{
                    .status = .ok,
                    .keep_alive = false,
                    .extra_headers = &.{
                        .{ .name = "content-type", .value = "audio/pcm" },
                        .{ .name = "x-sample-rate", .value = rate },
                        .{ .name = "x-channels", .value = chans },
                    },
                },
            });
            var stream_ctx = TtsStreamPcmCtx{ .alloc = alloc, .bw = &bw };
            defer stream_ctx.audio.deinit(alloc);
            try TtsStreamPcmCtx.chunk(&stream_ctx, samples, hit.sample_rate, hit.channels);
            try bw.end();
            return;
        }
        const size = models.fileSize(self.io, tts_model.file) catch 0;
        switch (oneapi.FitCheck.check(alloc, self.io, size)) {
            .too_big => |free| {
                const msg = try std.fmt.allocPrint(alloc, "tts model {s} is {d} MB but only {d} MB is free — this machine cannot load it", .{
                    tts_model.name, size >> 20, free >> 20,
                });
                return self.respondError(alloc, req, .tts_unavailable, msg);
            },
            .unknown => {},
            .fits => {},
        }
        eng.loadModelsForTask(.tts) catch |err| {
            self.tts_failed = true;
            self.tts_error = @errorName(err);
            const msg = try std.fmt.allocPrint(alloc, "cannot load tts model {s} ({t})", .{ tts_model.name, err });
            return self.respondError(alloc, req, .tts_unavailable, msg);
        };
        var ref_wav = runtime.loadReferenceWav(alloc, self.io, tts_model.reference_wav);
        defer if (ref_wav) |*w| w.deinit(alloc);
        const request = runtime.Request{
            .task = .tts,
            .mode = .streaming,
            .text = speak,
            .language = lang,
            .voice = tts_model.voice,
            .reference_audio = if (ref_wav) |w| w.samples else null,
            .reference_rate = if (ref_wav) |w| w.sample_rate else 24000,
            .reference_channels = if (ref_wav) |w| w.channels else 1,
            .reference_text = tts_model.reference_text,
        };
        var session = eng.createSession(tts_model.name, .tts, .streaming) catch |err| {
            const msg = try std.fmt.allocPrint(alloc, "TTS unavailable: {t}", .{err});
            return self.respondError(alloc, req, .tts_unavailable, msg);
        };
        // Deinit with the SERVER allocator (same leak lesson as the
        // ASR streaming handler: the arena's free is a no-op).
        defer session.deinit(self.alloc);
        session.streamStart(alloc, request) catch |err| {
            const msg = try std.fmt.allocPrint(alloc, "TTS stream failed to start ({t})", .{err});
            return self.respondError(alloc, req, .internal, msg);
        };
        var buf: [4096]u8 = undefined;
        var bw = try req.respondStreaming(&buf, .{
            .respond_options = .{
                .status = .ok,
                .keep_alive = false,
                .extra_headers = &.{
                    .{ .name = "content-type", .value = "audio/pcm" },
                    .{ .name = "x-sample-rate", .value = "24000" },
                    .{ .name = "x-channels", .value = "1" },
                },
            },
        });
        var stream_ctx = TtsStreamPcmCtx{ .alloc = alloc, .bw = &bw };
        defer stream_ctx.audio.deinit(alloc);
        var pump = streaming.StreamPump{ .session = &session };
        const delivered = pump.streamTts(alloc, self.io, TtsStreamPcmCtx.chunk, &stream_ctx, null) catch {
            // Headers are sent: the stream just ends (truncated
            // body). Record the failure in the metrics; the client
            // sees a short stream. A partial cache put would serve
            // truncated audio, so it is skipped here.
            self.metrics.setLastError("tts_streaming_failed");
            try bw.end();
            return;
        };
        _ = delivered;
        // Cache the streamed audio (best effort, like offline) so
        // a repeat request is a cache hit.
        if (stream_ctx.cache_ok and stream_ctx.audio.items.len > 0) {
            self.cache.putTts(voice, lang, "infer", speak, stream_ctx.audio.items, stream_ctx.sample_rate, stream_ctx.channels) catch {};
        }
        try bw.end();
    }

    fn handleMetrics(self: *Server, alloc: std.mem.Allocator, req: *std.http.Server.Request) !void {
        const now_ms = models.nowMs(self.io);
        var lat_buf: [64]f64 = undefined;
        // Hold the metrics lock across the whole render (Fix 2):
        // counts, totals, and percentiles must describe the same
        // moment, not a torn mix of two.
        self.metrics.lock();
        defer self.metrics.unlock();
        const pct = self.metrics.asrPercentilesLocked(&lat_buf);
        const ttfr_pct = self.metrics.asrTtfrPercentilesLocked(&lat_buf);
        var routes = std.ArrayList(RouteCountJson).empty;
        var it = self.metrics.counts.iterator();
        while (it.next()) |kv| {
            try routes.append(alloc, .{ .route = kv.key_ptr.*, .count = kv.value_ptr.* });
        }
        self.sessions_mu.lockUncancelable(self.io);
        const session_count = self.sessions.count();
        self.sessions_mu.unlock(self.io);
        // Feature 6: audio ring fill levels (0 when no engine).
        // The lengths are atomic reads, safe to take here.
        var input_len: usize = 0;
        var input_cap: usize = 0;
        var output_len: usize = 0;
        var output_cap: usize = 0;
        if (self.eng) |*eng| {
            input_len = eng.input_ring.len();
            input_cap = eng.input_ring.capacity();
            output_len = eng.output_ring.len();
            output_cap = eng.output_ring.capacity();
        }
        return self.json(alloc, req, .ok, .{
            .uptime_ms = self.metrics.uptimeMs(now_ms),
            .total_requests = self.metrics.total_requests,
            .sessions = session_count,
            .asr = .{
                .count = self.metrics.asr_latency_count,
                .p50_ms = if (pct) |p| p.p50 else null,
                .p95_ms = if (pct) |p| p.p95 else null,
                .ttfr_p50_ms = if (ttfr_pct) |p| p.p50 else null,
                .ttfr_p95_ms = if (ttfr_pct) |p| p.p95 else null,
            },
            .rings = .{
                .input_len = input_len,
                .input_cap = input_cap,
                .output_len = output_len,
                .output_cap = output_cap,
            },
            .last_error = self.metrics.last_error,
            .routes = routes.items,
        });
    }

    fn respondWebUi(self: *Server, req: *std.http.Server.Request) !void {
        _ = self;
        try req.respond(web_ui_html, .{
            .status = .ok,
            .keep_alive = false,
            .extra_headers = &.{.{ .name = "content-type", .value = "text/html; charset=utf-8" }},
        });
    }
};

/// First config model matching a task (same rule as the CLI).
fn pickModel(cfg: *const config.Config, wanted: ?[]const u8, task: runtime.TaskKind) ?*const config.ModelEntry {
    if (wanted) |name| return cfg.findModel(name);
    for (cfg.models) |*m| {
        const kind_matches = switch (task) {
            .asr => m.kind == .stt,
            .tts => m.kind == .tts,
            .vad => m.kind == .vad,
        };
        if (kind_matches) return m;
    }
    return null;
}

fn pickAsrModel(cfg: *const config.Config) ?*const config.ModelEntry {
    return pickModel(cfg, null, .asr);
}

const web_ui_html =
    \\<!DOCTYPE html>
    \\<html lang="en"><head><meta charset="utf-8"><title>SANDO Audio — Developer Console</title>
    \\<style>body{font-family:system-ui,sans-serif;max-width:720px;margin:2em auto;padding:0 1em}input,textarea{width:100%;padding:.4em;margin:.3em 0}button{padding:.5em 1em}pre{background:#111;color:#eee;padding:1em;overflow:auto}</style>
    \\</head><body>
    \\<h1>SANDO Audio — Developer Console</h1>
    \\<p>OneAPI developer console (Phase 5). The server is a local dev server, not production infrastructure.</p>
    \\<label>API key (only needed when SANDO_API_KEY is set): <input id="key" type="password" placeholder="Bearer key"></label>
    \\<h2>Health</h2><button onclick="call('/v1/health')">Check health</button>
    \\<h2>Identify language</h2><input id="text" value="They fini fool we pekin them."><button onclick="post('/v1/language/identify',{text:val('text')})">Identify</button>
    \\<h2>Conversation</h2><button onclick="newConv()">New conversation</button>
    \\<input id="ask" placeholder="Say something to Sando…"><button onclick="ask()">Ask</button>
    \\<h2>Models</h2><button onclick="call('/v1/models')">List models</button>
    \\<h2>Metrics</h2><button onclick="call('/v1/metrics')">Show metrics</button>
    \\<pre id="out">Ready.</pre>
    \\<script>
    \\let convId=null;
    \\function val(id){return document.getElementById(id).value;}
    \\function headers(){const h={'Content-Type':'application/json'};const k=val('key');if(k)h['Authorization']='Bearer '+k;return h;}
    \\async function show(r){document.getElementById('out').textContent=await r.text();}
    \\async function call(p){show(await fetch(p,{headers:headers()}));}
    \\async function post(p,b){show(await fetch(p,{method:'POST',headers:headers(),body:JSON.stringify(b)}));}
    \\async function newConv(){const r=await fetch('/v1/conversation',{method:'POST',headers:headers(),body:JSON.stringify({language:'en'})});const j=await r.json();convId=j.id;show({ok:true,id:convId});}
    \\async function ask(){if(!convId){alert('Create a conversation first.');return;}post('/v1/conversation/'+convId+'/ask',{text:val('ask')});}
    \\</script></body></html>
;

test "routePattern collapses ids for metrics" {
    try std.testing.expectEqualStrings("GET /v1/health", Server.routePattern(.GET, "/v1/health"));
    try std.testing.expectEqualStrings("POST /v1/conversation/:id/ask", Server.routePattern(.POST, "/v1/conversation/abcdef0123456789/ask"));
    try std.testing.expectEqualStrings("GET /v1/conversation/:id", Server.routePattern(.GET, "/v1/conversation/abcdef0123456789"));
    try std.testing.expectEqualStrings("DELETE /v1/models/:name", Server.routePattern(.DELETE, "/v1/models/moonshine-small"));
    try std.testing.expectEqualStrings("GET /", Server.routePattern(.GET, "/"));
}

test "splitQuery and queryValue" {
    try std.testing.expectEqualStrings("/v1/infer", Server.splitQuery("/v1/infer?task=asr&language=kq"));
    try std.testing.expectEqualStrings("/v1/health", Server.splitQuery("/v1/health"));
    try std.testing.expectEqualStrings("asr", Server.queryValue("/v1/infer?task=asr&language=kq", "task").?);
    try std.testing.expectEqualStrings("kq", Server.queryValue("/v1/infer?task=asr&language=kq", "language").?);
    try std.testing.expect(Server.queryValue("/v1/infer?task=asr", "language") == null);
    try std.testing.expect(Server.queryValue("/v1/health", "task") == null);
}

/// Raw HTTP client for the integration test: one request, read to
/// EOF (the server closes every connection), split status + body.
const TestResponse = struct {
    status: u16,
    body: []const u8,
};

fn testRequest(alloc: std.mem.Allocator, io: std.Io, port: u16, request: []const u8) !TestResponse {
    const addr = try std.Io.net.IpAddress.parse("127.0.0.1", port);
    var stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);
    var wbuf: [4096]u8 = undefined;
    var writer = stream.writer(io, &wbuf);
    try writer.interface.writeAll(request);
    try writer.interface.flush();
    var rbuf: [8192]u8 = undefined;
    var reader = stream.reader(io, &rbuf);
    const raw = try reader.interface.readAllocShort(alloc, 1 << 20);
    const head_end = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.BadResponse;
    const head = raw[0..head_end];
    const first_line_end = std.mem.indexOfScalar(u8, head, '\r') orelse return error.BadResponse;
    const first_line = head[0..first_line_end];
    // "HTTP/1.1 200 OK"
    var parts = std.mem.splitScalar(u8, first_line, ' ');
    _ = parts.next(); // HTTP/1.1
    const code_str = parts.next() orelse return error.BadResponse;
    const status = try std.fmt.parseInt(u16, code_str, 10);
    const body = try alloc.dupe(u8, raw[head_end + 4 ..]);
    alloc.free(raw);
    return .{ .status = status, .body = body };
}

fn testRequestRetry(alloc: std.mem.Allocator, io: std.Io, port: u16, request: []const u8) !TestResponse {
    var tries: usize = 0;
    while (tries < 200) : (tries += 1) {
        return testRequest(alloc, io, port, request) catch |err| {
            if (err == error.ConnectionRefused) continue;
            return err;
        };
    }
    return error.ConnectionRefused;
}

/// Like testRequest, but reads until the connection closes. The
/// streaming endpoint writes its NDJSON body over seconds, so one
/// short read may return only the first chunk.
fn testRequestFull(alloc: std.mem.Allocator, io: std.Io, port: u16, request: []const u8) !TestResponse {
    const addr = try std.Io.net.IpAddress.parse("127.0.0.1", port);
    var stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);
    var wbuf: [4096]u8 = undefined;
    var writer = stream.writer(io, &wbuf);
    try writer.interface.writeAll(request);
    try writer.interface.flush();
    var rbuf: [8192]u8 = undefined;
    var reader = stream.reader(io, &rbuf);
    var raw = std.ArrayList(u8).empty;
    defer raw.deinit(alloc);
    while (true) {
        const chunk = reader.interface.readAllocShort(alloc, 8192) catch break;
        defer alloc.free(chunk);
        if (chunk.len == 0) break;
        try raw.appendSlice(alloc, chunk);
    }
    const head_end = std.mem.indexOf(u8, raw.items, "\r\n\r\n") orelse return error.BadResponse;
    const head = raw.items[0..head_end];
    const first_line_end = std.mem.indexOfScalar(u8, head, '\r') orelse return error.BadResponse;
    const first_line = head[0..first_line_end];
    var parts = std.mem.splitScalar(u8, first_line, ' ');
    _ = parts.next(); // HTTP/1.1
    const code_str = parts.next() orelse return error.BadResponse;
    const status = try std.fmt.parseInt(u16, code_str, 10);
    const body = try alloc.dupe(u8, raw.items[head_end + 4 ..]);
    return .{ .status = status, .body = body };
}

/// Pull the `total_requests` number out of a /v1/metrics body.
/// Null when the body does not carry it.
fn totalRequestsIn(body: []const u8) ?u64 {
    const key = "\"total_requests\":";
    const at = std.mem.indexOf(u8, body, key) orelse return null;
    const rest = body[at + key.len ..];
    var end: usize = 0;
    while (end < rest.len and rest[end] >= '0' and rest[end] <= '9') : (end += 1) {}
    if (end == 0) return null;
    return std.fmt.parseInt(u64, rest[0..end], 10) catch null;
}

fn runServerThread(s: *Server) void {
    s.run();
}

test "integration: live loopback server, no engine, no key" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, null, null);
    defer server.deinit();
    const port = server.boundPort();
    try std.testing.expect(port != 0);
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    // WebUI is public and serves HTML.
    {
        const r = try testRequestRetry(alloc, io, port, "GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "Developer Console") != null);
    }
    // Health + version.
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"status\":\"ok\"") != null);
    }
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/version HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"version\":\"0.5.0\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"audio_cpp_linked\":false") != null);
    }
    // Audio devices: the runtime probe, no engine needed.
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/audio/devices HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"sample_rate\":24000") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"channels\":1") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"frame_ms\":10") != null);
        // On this build machine ALSA compiled in and the virtual
        // rig opens, so the probe says alsa; anywhere else the
        // honest answer is null_device.
        if (live_audio.has_alsa) {
            try std.testing.expect(std.mem.indexOf(u8, r.body, "\"has_alsa\":true") != null);
        } else {
            try std.testing.expect(std.mem.indexOf(u8, r.body, "\"device\":\"null_device\"") != null);
        }
    }
    // Languages: all 11, Koloqua partial.
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/languages HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"code\":\"kq\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"code\":\"dnj\"") != null);
    }
    // Identify (marker-only, no dataset loaded): Koloqua markers win.
    {
        const payload = "{\"text\":\"They fini fool we pekin them.\"}";
        const req = try std.fmt.allocPrint(alloc, "POST /v1/language/identify HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ payload.len, payload });
        defer alloc.free(req);
        const r = try testRequestRetry(alloc, io, port, req);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"language\":\"kq\"") != null);
    }
    // Identify with no text field -> 400.
    {
        const payload = "{}";
        const req = try std.fmt.allocPrint(alloc, "POST /v1/language/identify HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ payload.len, payload });
        defer alloc.free(req);
        const r = try testRequestRetry(alloc, io, port, req);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 400), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"code\":\"bad_request\"") != null);
    }
    // Conversation lifecycle: create -> ask -> get -> list -> delete -> 404.
    var conv_id: []u8 = undefined;
    {
        const payload = "{\"language\":\"en\"}";
        const req = try std.fmt.allocPrint(alloc, "POST /v1/conversation HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ payload.len, payload });
        defer alloc.free(req);
        const r = try testRequestRetry(alloc, io, port, req);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 201), r.status);
        // Pull the id out of {"id":"...","language":"en",...}.
        const id_start = std.mem.indexOf(u8, r.body, "\"id\":\"").? + 6;
        const id_end = std.mem.indexOfScalarPos(u8, r.body, id_start, '"').?;
        conv_id = try alloc.dupe(u8, r.body[id_start..id_end]);
    }
    defer alloc.free(conv_id);
    {
        const payload = "{\"text\":\"hello\"}";
        const req = try std.fmt.allocPrint(alloc, "POST /v1/conversation/{s}/ask HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ conv_id, payload.len, payload });
        defer alloc.free(req);
        const r = try testRequestRetry(alloc, io, port, req);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "Good to hear you") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"tts\":\"unavailable\"") != null);
    }
    {
        const req = try std.fmt.allocPrint(alloc, "GET /v1/conversation/{s} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n", .{conv_id});
        defer alloc.free(req);
        const r = try testRequestRetry(alloc, io, port, req);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"role\":\"user\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"role\":\"assistant\"") != null);
    }
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/conversations HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, conv_id) != null);
    }
    {
        const req = try std.fmt.allocPrint(alloc, "DELETE /v1/conversation/{s} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n", .{conv_id});
        defer alloc.free(req);
        const r = try testRequestRetry(alloc, io, port, req);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
    }
    {
        const req = try std.fmt.allocPrint(alloc, "GET /v1/conversation/{s} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n", .{conv_id});
        defer alloc.free(req);
        const r = try testRequestRetry(alloc, io, port, req);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 404), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"code\":\"session_not_found\"") != null);
    }
    // Infer without an engine -> 503 engine_unavailable.
    {
        const r = try testRequestRetry(alloc, io, port, "POST /v1/infer?task=asr HTTP/1.1\r\nHost: x\r\nContent-Type: audio/wav\r\nContent-Length: 4\r\nConnection: close\r\n\r\nRIFF");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 503), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"code\":\"engine_unavailable\"") != null);
    }
    // Unknown route -> 404.
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/nope HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 404), r.status);
    }
    // Metrics: requests were counted.
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/metrics HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"total_requests\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "GET /v1/health") != null);
    }
}

test "integration: cancelConversation sets the atomic flag from outside the turn" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, null, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    const payload = "{\"language\":\"en\"}";
    const req = try std.fmt.allocPrint(alloc, "POST /v1/conversation HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ payload.len, payload });
    defer alloc.free(req);
    const r = try testRequestRetry(alloc, io, port, req);
    defer alloc.free(r.body);
    try std.testing.expectEqual(@as(u16, 201), r.status);
    const id_start = std.mem.indexOf(u8, r.body, "\"id\":\"").? + 6;
    const id_end = std.mem.indexOfScalarPos(u8, r.body, id_start, '"').?;
    const conv_id = try alloc.dupe(u8, r.body[id_start..id_end]);
    defer alloc.free(conv_id);

    // The cancel hook (Feature 4's interrupt endpoint will call
    // this): sets the conversation's atomic flag without taking the
    // entry's mu, so it can stop a turn in flight.
    try std.testing.expect(server.cancelConversation(conv_id));
    try std.testing.expect(!server.cancelConversation("no-such-conversation"));
    server.sessions_mu.lockUncancelable(io);
    const entry = server.sessions.get(conv_id).?;
    server.sessions_mu.unlock(io);
    try std.testing.expect(entry.conv.cancel_requested.load(.acquire));
}

test "integration: the connection queue is bounded at 128 (backpressure, not unbounded growth)" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0, .max_workers = 1 }, null, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    const addr = try std.Io.net.IpAddress.parse("127.0.0.1", port);
    var clients: std.ArrayList(std.Io.net.Stream) = .empty;
    defer clients.deinit(alloc);
    // One silent connection occupies the single worker: it blocks
    // in receiveHead waiting for a request that never comes.
    try clients.append(alloc, try addr.connect(io, .{ .mode = .stream }));
    std.Io.sleep(io, .fromMilliseconds(200), .awake) catch {};
    // Flood 200 more connections. The accept thread enqueues only
    // up to the cap, then waits (TCP backpressure); the rest stay
    // in the kernel backlog, never in our queue.
    for (0..200) |_| {
        try clients.append(alloc, try addr.connect(io, .{ .mode = .stream }));
    }
    std.Io.sleep(io, .fromMilliseconds(500), .awake) catch {};
    try std.testing.expectEqual(@as(usize, 128), server.queue.len());
    // Close every client: the worker's blocked read fails, the
    // queue drains, shutdown can join.
    for (clients.items) |*s| s.close(io);
}

test "integration: auth enforced when a key is configured" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0, .api_key = "test-key-123" }, null, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    // No key -> 401.
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 401), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"code\":\"unauthorized\"") != null);
    }
    // Wrong key -> 401.
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/health HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer nope\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 401), r.status);
    }
    // Right key -> 200.
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/health HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer test-key-123\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
    }
    // The WebUI itself stays public (it has its own key box).
    {
        const r = try testRequestRetry(alloc, io, port, "GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
    }
}

test "integration: tts model and session reused across requests" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    // Gate: needs the real 1.9 GB TTS model on disk and enough free
    // RAM to load it AND run it. The load needs the file plus
    // working room for the session and inference buffers, so the
    // gate requires the file size plus 1 GiB headroom — a bare
    // file-size-vs-free check passes on machines that then fail
    // the request-time FitCheck (seen on the dev VM: 1898 MB
    // model, 1801 MB free at request time). On the small dev VM
    // this skips honestly (the live check runs on the 16 GB CI
    // runner); a missing model file skips the same way on a fresh
    // checkout.
    const tts_path = "models/qwen3-tts-12hz-0.6b-base-q8_0.gguf";
    const size = models.fileSize(io, tts_path) catch return error.SkipZigTest;
    switch (oneapi.FitCheck.check(alloc, io, size + (1 << 30))) {
        .too_big => return error.SkipZigTest,
        .unknown, .fits => {},
    }
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "qwen3-tts-0.6b"
        \\kind = "tts"
        \\file = "models/qwen3-tts-12hz-0.6b-base-q8_0.gguf"
        \\voice = "liberian-voice-01"
        \\reference_wav = "assets/voices/demo-voice.wav"
        \\reference_text = "Hello, this is Sando, your Liberian voice. I can hear you, and I can speak."
        \\streaming = true
        \\language = "en"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    // Two consecutive TTS requests: both must synthesize, and the
    // second must reuse the loaded model, session, and reference
    // clip instead of loading them again.
    for (0..2) |_| {
        const r = try testRequestRetry(alloc, io, port, "POST /v1/infer?task=tts&text=hello HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        // The request-time FitCheck can still refuse the load when
        // free RAM dips between this test's gate and the request
        // (seen on the shared dev VM: free RAM swings by GBs in
        // seconds). That refusal is the environment, not the code:
        // skip, exactly as the gate does. Any other 503 (a load,
        // session, or inference failure) is a real failure and
        // still fails the test.
        if (r.status == 503 and std.mem.indexOf(u8, r.body, "this machine cannot load it") != null) {
            return error.SkipZigTest;
        }
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(r.body.len > 44);
        try std.testing.expect(std.mem.eql(u8, r.body[0..4], "RIFF"));
    }
    try std.testing.expectEqual(@as(u64, 1), server.eng.?.rt.loads);
    try std.testing.expectEqual(@as(u64, 1), server.tts_loads);
}

test "integration: tts with a missing model fails 503 twice, server stays healthy" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "qwen3-tts-0.6b"
        \\kind = "tts"
        \\file = "models/does-not-exist-tts.gguf"
        \\language = "en"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    for (0..2) |_| {
        const r = try testRequestRetry(alloc, io, port, "POST /v1/infer?task=tts&text=hello HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 503), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"code\":\"tts_unavailable\"") != null);
    }
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
    }
}

test "integration: cached asr text is returned without loading the model" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    // Gate: needs the Moonshine model file on disk for the config,
    // but the model must NEVER load — the cache serves the request.
    const model_path = "models/moonshine-streaming-small-q8_0.gguf";
    std.Io.Dir.cwd().access(io, model_path, .{}) catch return error.SkipZigTest;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "moonshine-small"
        \\kind = "stt"
        \\file = "models/moonshine-streaming-small-q8_0.gguf"
        \\streaming = true
        \\language = "en"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    // Pre-populate the server cache with the demo WAV's transcript.
    const wav_bytes = try std.Io.Dir.cwd().readFileAlloc(io, "assets/voices/demo-voice.wav", alloc, .limited(1 << 20));
    defer alloc.free(wav_bytes);
    var wav = try audio.parseWav(alloc, wav_bytes);
    defer wav.deinit(alloc);
    try server.cache.putAsr("en", wav.samples, "cached transcript");

    const header = try std.fmt.allocPrint(alloc, "POST /v1/infer?task=asr HTTP/1.1\r\nHost: x\r\nContent-Type: audio/wav\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{wav_bytes.len});
    defer alloc.free(header);
    const req = try alloc.alloc(u8, header.len + wav_bytes.len);
    defer alloc.free(req);
    @memcpy(req[0..header.len], header);
    @memcpy(req[header.len..], wav_bytes);
    const r = try testRequestRetry(alloc, io, port, req);
    defer alloc.free(r.body);
    try std.testing.expectEqual(@as(u16, 200), r.status);
    try std.testing.expect(std.mem.indexOf(u8, r.body, "cached transcript") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.body, "\"cached\":true") != null);
    // No model load and no session: the cache served the request.
    try std.testing.expect(server.asr == null);
    try std.testing.expectEqual(@as(u64, 0), server.eng.?.rt.loads);
}

test "integration: cached tts audio is returned without loading the model" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "qwen3-tts-0.6b"
        \\kind = "tts"
        \\file = "models/qwen3-tts-12hz-0.6b-base-q8_0.gguf"
        \\voice = "liberian-voice-01"
        \\reference_wav = "assets/voices/demo-voice.wav"
        \\reference_text = "Hello, this is Sando, your Liberian voice. I can hear you, and I can speak."
        \\streaming = true
        \\language = "en"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    // Pre-populate the server cache: 240 samples of a flat 0.5 tone.
    var cached_samples: [240]f32 = undefined;
    @memset(&cached_samples, 0.5);
    try server.cache.putTts("liberian-voice-01", "en", "infer", "hello", &cached_samples, 24000, 1);

    const body = "{\"text\":\"hello\"}";
    const req = try std.fmt.allocPrint(alloc, "POST /v1/infer?task=tts HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body });
    defer alloc.free(req);
    const r = try testRequestRetry(alloc, io, port, req);
    defer alloc.free(r.body);
    try std.testing.expectEqual(@as(u16, 200), r.status);
    try std.testing.expect(std.mem.eql(u8, r.body[0..4], "RIFF"));
    var out_wav = try audio.parseWav(alloc, r.body);
    defer out_wav.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 240), out_wav.samples.len);
    try std.testing.expectEqual(@as(u32, 24000), out_wav.sample_rate);
    // PCM16 quantizes 0.5 to 16384/32768, so compare loosely.
    try std.testing.expect(@abs(out_wav.samples[0] - 0.5) < 0.001);
    // No model load and no session: the cache served the request.
    try std.testing.expect(server.tts == null);
    try std.testing.expectEqual(@as(u64, 0), server.eng.?.rt.loads);
}

test "integration: warmup loads the asr model and skips tts that does not fit" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    // Gate: needs the Moonshine model on disk (the warmup loads it).
    const model_path = "models/moonshine-streaming-small-q8_0.gguf";
    std.Io.Dir.cwd().access(io, model_path, .{}) catch return error.SkipZigTest;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "moonshine-small"
        \\kind = "stt"
        \\file = "models/moonshine-streaming-small-q8_0.gguf"
        \\streaming = true
        \\language = "en"
        \\[[models]]
        \\name = "qwen3-tts-0.6b"
        \\kind = "tts"
        \\file = "models/qwen3-tts-12hz-0.6b-base-q8_0.gguf"
        \\voice = "liberian-voice-01"
        \\reference_wav = "assets/voices/demo-voice.wav"
        \\reference_text = "Hello, this is Sando, your Liberian voice. I can hear you, and I can speak."
        \\streaming = true
        \\language = "en"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    // Measure free memory BEFORE warmup: warmup loads the ASR
    // model first and then checks the TTS fit against what is
    // left, so a check taken after warmup measures a different
    // machine — one that already holds the TTS model when it
    // loaded. Re-measuring after warmup says "too_big" exactly
    // when warmup loaded TTS (the load itself ate the free
    // memory), which failed this test at `!result.tts_warmed`
    // whenever the machine had room. The ASR leg runs first, so
    // the TTS leg sees free memory minus the ASR model: predict
    // with the ASR size plus a margin for session overhead, and
    // assert only the branch the pre-measurement decides. In
    // between (the grey zone) either branch is legitimate —
    // assert only that the note matches the outcome.
    const asr_size = models.fileSize(io, "models/moonshine-streaming-small-q8_0.gguf") catch 0;
    const tts_size = models.fileSize(io, "models/qwen3-tts-12hz-0.6b-base-q8_0.gguf") catch 0;
    const free_before = oneapi.memAvailableBytes(alloc, io);
    const result = server.warmup();
    try std.testing.expect(result.asr_warmed);
    try std.testing.expect(server.asr != null);
    // Warmup loads what fits and skips what does not (Feature 7):
    // on this VM the 1.9 GB TTS model usually does not fit, so
    // warmup skips it; on a machine with room (the 16 GB CI
    // runner) it loads it. Assert the branch that matches this
    // machine's free memory — asserting "skipped" unconditionally
    // fails on any machine with room (including CI).
    const FitExpect = enum { must_skip, must_fit, either };
    const fit_expect: FitExpect = if (free_before) |free| blk: {
        if (free < tts_size) break :blk .must_skip;
        if (free > tts_size + asr_size + (512 << 20)) break :blk .must_fit;
        break :blk .either;
    } else .either;
    switch (fit_expect) {
        .must_skip => {
            try std.testing.expect(!result.tts_warmed);
            try std.testing.expect(std.mem.startsWith(u8, result.tts_note, "skipped:"));
        },
        .must_fit => {
            // It loads (or reports a load failure honestly if
            // memory dropped between the check and the load).
            if (result.tts_warmed) {
                try std.testing.expectEqualStrings("ok", result.tts_note);
            } else {
                try std.testing.expect(std.mem.startsWith(u8, result.tts_note, "failed:"));
            }
        },
        .either => {
            if (result.tts_warmed) {
                try std.testing.expectEqualStrings("ok", result.tts_note);
            } else {
                try std.testing.expect(std.mem.startsWith(u8, result.tts_note, "skipped:") or std.mem.startsWith(u8, result.tts_note, "failed:"));
            }
        },
    }
}

test "integration: malformed wav is 400, then a valid asr request still works" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    // Gate: needs the Moonshine model on disk.
    const model_path = "models/moonshine-streaming-small-q8_0.gguf";
    std.Io.Dir.cwd().access(io, model_path, .{}) catch return error.SkipZigTest;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "moonshine-small"
        \\kind = "stt"
        \\file = "models/moonshine-streaming-small-q8_0.gguf"
        \\streaming = true
        \\language = "en"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    // Malformed WAV -> 400, and the server must stay healthy.
    {
        const r = try testRequestRetry(alloc, io, port, "POST /v1/infer?task=asr HTTP/1.1\r\nHost: x\r\nContent-Type: audio/wav\r\nContent-Length: 4\r\nConnection: close\r\n\r\nRIFF");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 400), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"code\":\"bad_request\"") != null);
    }
    // Valid WAV -> 200 with a transcript, on the same server.
    {
        const wav_bytes = try std.Io.Dir.cwd().readFileAlloc(io, "assets/voices/demo-voice.wav", alloc, .limited(1 << 20));
        defer alloc.free(wav_bytes);
        const header = try std.fmt.allocPrint(alloc, "POST /v1/infer?task=asr HTTP/1.1\r\nHost: x\r\nContent-Type: audio/wav\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{wav_bytes.len});
        defer alloc.free(header);
        const req = try alloc.alloc(u8, header.len + wav_bytes.len);
        defer alloc.free(req);
        @memcpy(req[0..header.len], header);
        @memcpy(req[header.len..], wav_bytes);
        const r = try testRequestRetry(alloc, io, port, req);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "Sando") != null);
    }
    // Health still 200 afterwards.
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
    }
}

test "integration: metrics reports the audio ring fill levels" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    // No model file needed: Engine.init only creates the pool and
    // rings; nothing loads until the first inference.
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "moonshine-small"
        \\kind = "stt"
        \\file = "models/moonshine-streaming-small-q8_0.gguf"
        \\streaming = true
        \\language = "en"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();
    const r = try testRequestRetry(alloc, io, port, "GET /v1/metrics HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
    defer alloc.free(r.body);
    try std.testing.expectEqual(@as(u16, 200), r.status);
    try std.testing.expect(std.mem.indexOf(u8, r.body, "\"rings\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.body, "\"input_len\":0") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.body, "\"input_cap\":64") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.body, "\"output_len\":0") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.body, "\"output_cap\":64") != null);
}

test "integration: streaming asr returns ndjson events ending with the final transcript" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    // Gate: needs the Moonshine model on disk.
    const model_path = "models/moonshine-streaming-small-q8_0.gguf";
    std.Io.Dir.cwd().access(io, model_path, .{}) catch return error.SkipZigTest;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "moonshine-small"
        \\kind = "stt"
        \\file = "models/moonshine-streaming-small-q8_0.gguf"
        \\streaming = true
        \\language = "en"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    const wav_bytes = try std.Io.Dir.cwd().readFileAlloc(io, "assets/voices/demo-voice.wav", alloc, .limited(1 << 20));
    defer alloc.free(wav_bytes);
    const header = try std.fmt.allocPrint(alloc, "POST /v1/infer?task=asr&mode=streaming HTTP/1.1\r\nHost: x\r\nContent-Type: audio/wav\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{wav_bytes.len});
    defer alloc.free(header);
    const req = try alloc.alloc(u8, header.len + wav_bytes.len);
    defer alloc.free(req);
    @memcpy(req[0..header.len], header);
    @memcpy(req[header.len..], wav_bytes);
    // Read until close: the NDJSON body streams over seconds.
    const r = try testRequestFull(alloc, io, port, req);
    defer alloc.free(r.body);
    try std.testing.expectEqual(@as(u16, 200), r.status);
    try std.testing.expect(std.mem.indexOf(u8, r.body, "\"type\":\"final\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.body, "Hello, this is Sando") != null);
    // TTFR was recorded for the streaming request (a number, not null).
    const m = try testRequestRetry(alloc, io, port, "GET /v1/metrics HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
    defer alloc.free(m.body);
    try std.testing.expect(std.mem.indexOf(u8, m.body, "\"ttfr_p50_ms\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, m.body, "\"ttfr_p50_ms\":null") == null);
}

test "integration: health answers immediately while an asr request runs" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const model_path = "models/moonshine-streaming-small-q8_0.gguf";
    std.Io.Dir.cwd().access(io, model_path, .{}) catch return error.SkipZigTest;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "moonshine-small"
        \\kind = "stt"
        \\file = "models/moonshine-streaming-small-q8_0.gguf"
        \\streaming = true
        \\language = "en"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    // One thread posts a ~1 s ASR request; the main thread polls
    // /v1/metrics until the server has received it, then health
    // must answer while inference is still running.
    var asr_done = std.atomic.Value(bool).init(false);
    var asr_status = std.atomic.Value(u16).init(0);
    const AsrCtx = struct {
        fn run(p: u16, done: *std.atomic.Value(bool), status: *std.atomic.Value(u16)) void {
            const a = std.testing.allocator;
            const i = std.testing.io;
            const wav = std.Io.Dir.cwd().readFileAlloc(i, "assets/voices/demo-voice.wav", a, .limited(1 << 20)) catch {
                done.store(true, .release);
                return;
            };
            defer a.free(wav);
            const header = std.fmt.allocPrint(a, "POST /v1/infer?task=asr HTTP/1.1\r\nHost: x\r\nContent-Type: audio/wav\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{wav.len}) catch {
                done.store(true, .release);
                return;
            };
            defer a.free(header);
            const req = a.alloc(u8, header.len + wav.len) catch {
                done.store(true, .release);
                return;
            };
            defer a.free(req);
            @memcpy(req[0..header.len], header);
            @memcpy(req[header.len..], wav);
            const r = testRequestRetry(a, i, p, req) catch {
                done.store(true, .release);
                return;
            };
            defer a.free(r.body);
            status.store(r.status, .release);
            done.store(true, .release);
        }
    };
    const asr_thread = try std.Thread.spawn(.{}, AsrCtx.run, .{ port, &asr_done, &asr_status });
    defer asr_thread.join();

    var seen: bool = false;
    var tries: usize = 0;
    while (tries < 500 and !seen) : (tries += 1) {
        const r = testRequestRetry(alloc, io, port, "GET /v1/metrics HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n") catch {
            try std.Io.sleep(io, .fromMilliseconds(10), .awake);
            continue;
        };
        defer alloc.free(r.body);
        if (totalRequestsIn(r.body)) |n| {
            // 1 = the ASR request, plus this metrics poll itself.
            if (n >= 2) seen = true;
        }
        if (!seen) try std.Io.sleep(io, .fromMilliseconds(10), .awake);
    }
    try std.testing.expect(seen);
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        // Health answered while the ASR request is still running.
        try std.testing.expect(!asr_done.load(.acquire));
    }
    // The ASR request itself must still complete successfully.
    tries = 0;
    while (!asr_done.load(.acquire) and tries < 1000) : (tries += 1) {
        try std.Io.sleep(io, .fromMilliseconds(10), .awake);
    }
    try std.testing.expect(asr_done.load(.acquire));
    try std.testing.expectEqual(@as(u16, 200), asr_status.load(.acquire));
}

/// One client thread for the concurrent-sessions test: creates a
/// conversation, asks it, and posts a VAD request, recording the
/// first failure (if any) for the test thread to assert on. Fields
/// are written only by this client's thread and read only after
/// its join, so no atomics are needed.
const ConcurrentClientCtx = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    port: u16,
    wav: []const u8,
    err: ?anyerror = null,
    /// Owned by the ctx (freed by the test thread after join).
    id: ?[]const u8 = null,
    ask_ok: bool = false,
    vad_ok: bool = false,
};

fn concurrentSessionClient(ctx: *ConcurrentClientCtx) void {
    concurrentSessionClientInner(ctx) catch |err| {
        ctx.err = err;
        return;
    };
}

fn concurrentSessionClientInner(ctx: *ConcurrentClientCtx) !void {
    const alloc = ctx.alloc;
    const io = ctx.io;
    // Create a conversation (201 with an id).
    const create_payload = "{\"language\":\"en\"}";
    const create_req = try std.fmt.allocPrint(alloc, "POST /v1/conversation HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ create_payload.len, create_payload });
    defer alloc.free(create_req);
    const cr = try testRequestRetry(alloc, io, ctx.port, create_req);
    defer alloc.free(cr.body);
    if (cr.status != 201) return error.CreateFailed;
    const id_at = std.mem.indexOf(u8, cr.body, "\"id\":\"") orelse return error.NoId;
    const id_start = id_at + 6;
    const id_end = std.mem.indexOfScalarPos(u8, cr.body, id_start, '"') orelse return error.NoId;
    const conv_id = try alloc.dupe(u8, cr.body[id_start..id_end]);
    ctx.id = conv_id;
    // Ask it (200 with the mock brain's greeting reply).
    const ask_payload = "{\"text\":\"hello\"}";
    const ask_req = try std.fmt.allocPrint(alloc, "POST /v1/conversation/{s}/ask HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ conv_id, ask_payload.len, ask_payload });
    defer alloc.free(ask_req);
    const ar = try testRequestRetry(alloc, io, ctx.port, ask_req);
    defer alloc.free(ar.body);
    if (ar.status != 200) return error.AskFailed;
    if (std.mem.indexOf(u8, ar.body, "Good to hear you") == null) return error.AskReplyMismatch;
    ctx.ask_ok = true;
    // VAD on the shared clip (200 with a segments list).
    const vad_header = try std.fmt.allocPrint(alloc, "POST /v1/infer?task=vad HTTP/1.1\r\nHost: x\r\nContent-Type: audio/wav\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ctx.wav.len});
    defer alloc.free(vad_header);
    const vad_req = try alloc.alloc(u8, vad_header.len + ctx.wav.len);
    defer alloc.free(vad_req);
    @memcpy(vad_req[0..vad_header.len], vad_header);
    @memcpy(vad_req[vad_header.len..], ctx.wav);
    const vr = try testRequestRetry(alloc, io, ctx.port, vad_req);
    defer alloc.free(vr.body);
    if (vr.status != 200) return error.VadFailed;
    if (std.mem.indexOf(u8, vr.body, "\"segments\"") == null) return error.VadNoSegments;
    ctx.vad_ok = true;
}

test "integration: four concurrent sessions answer in parallel" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    // No engine: create/ask use the mock brain and VAD is energy
    // based, so no model is involved — this test proves the
    // session machinery itself, not inference.
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, null, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    // The demo voice clip, shared read-only by all four clients.
    const wav = try std.Io.Dir.cwd().readFileAlloc(io, "assets/voices/demo-voice.wav", alloc, .limited(1 << 20));
    defer alloc.free(wav);
    var ctxs: [4]ConcurrentClientCtx = undefined;
    for (&ctxs) |*c| c.* = .{ .alloc = alloc, .io = io, .port = port, .wav = wav };
    var threads: [4]std.Thread = undefined;
    for (&ctxs, 0..) |*c, i| threads[i] = try std.Thread.spawn(.{}, concurrentSessionClient, .{c});
    for (&threads) |t| t.join();
    for (&ctxs) |*c| {
        try std.testing.expect(c.err == null);
        try std.testing.expect(c.ask_ok);
        try std.testing.expect(c.vad_ok);
    }
    // Each session's history holds its own ask (user + assistant),
    // proving the four turns landed in the right sessions.
    for (&ctxs) |*c| {
        const id = c.id.?;
        defer alloc.free(id);
        const req = try std.fmt.allocPrint(alloc, "GET /v1/conversation/{s} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n", .{id});
        defer alloc.free(req);
        const gr = try testRequestRetry(alloc, io, port, req);
        defer alloc.free(gr.body);
        try std.testing.expectEqual(@as(u16, 200), gr.status);
        try std.testing.expect(std.mem.indexOf(u8, gr.body, "\"role\":\"user\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, gr.body, "\"role\":\"assistant\"") != null);
    }
    // 4 creates + 4 asks + 4 VAD + 4 history reads + this metrics request.
    const r = try testRequestRetry(alloc, io, port, "GET /v1/metrics HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
    defer alloc.free(r.body);
    try std.testing.expectEqual(@as(u16, 200), r.status);
    try std.testing.expectEqual(@as(?u64, 17), totalRequestsIn(r.body));
    // All four sessions exist, each with its own history (no
    // eviction, no cross-talk between ids).
    try std.testing.expectEqual(@as(usize, 4), server.sessions.count());
}

test "ensureAsr and ensureTts load failures are sticky" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "moonshine-small"
        \\kind = "stt"
        \\file = "models/does-not-exist-stt.gguf"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    // Missing ASR model file: sticky — the second call fails at once.
    try std.testing.expectError(error.AsrUnavailable, server.ensureAsr());
    try std.testing.expect(server.asr_failed);
    try std.testing.expectError(error.AsrUnavailable, server.ensureAsr());
    // No TTS model in the config at all: sticky too.
    try std.testing.expectError(error.TtsUnavailable, server.ensureTts());
    try std.testing.expect(server.tts_failed);
    try std.testing.expectError(error.TtsUnavailable, server.ensureTts());
}

test "sessions evict the oldest at the cap" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0, .max_sessions = 2 }, null, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    const create_req = "POST /v1/conversation HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 17\r\nConnection: close\r\n\r\n{\"language\":\"en\"}";
    var ids: [3][]const u8 = undefined;
    for (0..3) |i| {
        const r = try testRequestRetry(alloc, io, port, create_req);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 201), r.status);
        const id_start = std.mem.indexOf(u8, r.body, "\"id\":\"").? + 6;
        const id_end = std.mem.indexOfScalarPos(u8, r.body, id_start, '"').?;
        ids[i] = try alloc.dupe(u8, r.body[id_start..id_end]);
    }
    defer for (ids) |id| alloc.free(id);
    // The first session was evicted when the third was created.
    const get_first = try std.fmt.allocPrint(alloc, "GET /v1/conversation/{s} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n", .{ids[0]});
    defer alloc.free(get_first);
    const r1 = try testRequestRetry(alloc, io, port, get_first);
    defer alloc.free(r1.body);
    try std.testing.expectEqual(@as(u16, 404), r1.status);
    // The second and third are still alive.
    for (ids[1..]) |id| {
        const req = try std.fmt.allocPrint(alloc, "GET /v1/conversation/{s} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n", .{id});
        defer alloc.free(req);
        const r = try testRequestRetry(alloc, io, port, req);
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
    }
}

test "integration: streaming tts returns honest 503 when the model does not fit" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "qwen3-tts-0.6b"
        \\kind = "tts"
        \\file = "models/does-not-exist-tts.gguf"
        \\language = "en"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    // The FitCheck / load guard must run before any model load on
    // the streaming path too — the same honest 503 as offline.
    for (0..2) |_| {
        const r = try testRequestRetry(alloc, io, port, "POST /v1/infer?task=tts&mode=streaming&text=hello HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 503), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"code\":\"tts_unavailable\"") != null);
    }
    {
        const r = try testRequestRetry(alloc, io, port, "GET /v1/health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        defer alloc.free(r.body);
        try std.testing.expectEqual(@as(u16, 200), r.status);
    }
}

test "integration: streaming tts serves a cached clip as raw pcm without loading" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const model_path = "models/qwen3-tts-12hz-0.6b-base-q8_0.gguf";
    std.Io.Dir.cwd().access(io, model_path, .{}) catch return error.SkipZigTest;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "qwen3-tts-0.6b"
        \\kind = "tts"
        \\file = "models/qwen3-tts-12hz-0.6b-base-q8_0.gguf"
        \\voice = "liberian-voice-01"
        \\reference_wav = "assets/voices/demo-voice.wav"
        \\reference_text = "Hello, this is Sando, your Liberian voice. I can hear you, and I can speak."
        \\streaming = true
        \\language = "en"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    // Pre-populate the server cache: 240 samples of a flat 0.5 tone.
    var cached_samples: [240]f32 = undefined;
    @memset(&cached_samples, 0.5);
    try server.cache.putTts("liberian-voice-01", "en", "infer", "hello", &cached_samples, 24000, 1);

    const body = "{\"text\":\"hello\"}";
    const req = try std.fmt.allocPrint(alloc, "POST /v1/infer?task=tts&mode=streaming HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body });
    defer alloc.free(req);
    const r = try testRequestFull(alloc, io, port, req);
    defer alloc.free(r.body);
    try std.testing.expectEqual(@as(u16, 200), r.status);
    // Raw PCM, not a WAV: no RIFF header. The body is chunked
    // (testRequestFull does not de-chunk), so the expected PCM
    // bytes are found inside the framing, not as the whole body.
    try std.testing.expect(!std.mem.startsWith(u8, r.body, "RIFF"));
    var expected_pcm: [480]u8 = undefined;
    for (0..240) |i| {
        // 0.5 -> round(0.5 * 32767) = 16384, little-endian.
        std.mem.writeInt(u16, expected_pcm[i * 2 ..][0..2], 16384, .little);
    }
    try std.testing.expect(std.mem.indexOf(u8, r.body, &expected_pcm) != null);
    // No model load and no session: the cache served the request.
    try std.testing.expect(server.tts == null);
    try std.testing.expectEqual(@as(u64, 0), server.eng.?.rt.loads);
}

test "integration: interrupt stops a conversation and flushes the output ring" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    // Create a conversation (mock brain, no models).
    const payload = "{\"language\":\"en\"}";
    const create_req = try std.fmt.allocPrint(alloc, "POST /v1/conversation HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ payload.len, payload });
    defer alloc.free(create_req);
    const r = try testRequestRetry(alloc, io, port, create_req);
    defer alloc.free(r.body);
    try std.testing.expectEqual(@as(u16, 201), r.status);
    const id_start = std.mem.indexOf(u8, r.body, "\"id\":\"").? + 6;
    const id_end = std.mem.indexOfScalarPos(u8, r.body, id_start, '"').?;
    const conv_id = try alloc.dupe(u8, r.body[id_start..id_end]);
    defer alloc.free(conv_id);

    // Queue 3 frames of TTS audio in the engine's output ring (the
    // speaker has not played them yet).
    const srv_eng = &server.eng.?;
    const full = srv_eng.pool.available();
    for (0..3) |_| {
        const f = srv_eng.borrowFrame().?;
        try std.testing.expect(srv_eng.output_ring.tryPush(f));
    }
    try std.testing.expectEqual(@as(usize, 3), srv_eng.output_ring.len());

    // Interrupt it.
    const int_req = try std.fmt.allocPrint(alloc, "POST /v1/conversation/{s}/interrupt HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n", .{conv_id});
    defer alloc.free(int_req);
    const ir = try testRequestRetry(alloc, io, port, int_req);
    defer alloc.free(ir.body);
    try std.testing.expectEqual(@as(u16, 200), ir.status);
    try std.testing.expect(std.mem.indexOf(u8, ir.body, "\"interrupted\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir.body, "\"discarded\":3") != null);
    // The ring is flushed and the frames are back in the pool.
    try std.testing.expectEqual(@as(usize, 0), srv_eng.output_ring.len());
    try std.testing.expectEqual(full, srv_eng.pool.available());
    // The cancel flag is set (the turn stops).
    server.sessions_mu.lockUncancelable(io);
    const entry = server.sessions.get(conv_id).?;
    server.sessions_mu.unlock(io);
    try std.testing.expect(entry.conv.cancel_requested.load(.acquire));

    // Unknown id → 404.
    const bad = try testRequestRetry(alloc, io, port, "POST /v1/conversation/no-such-id/interrupt HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
    defer alloc.free(bad.body);
    try std.testing.expectEqual(@as(u16, 404), bad.status);
    try std.testing.expect(std.mem.indexOf(u8, bad.body, "\"code\":\"session_not_found\"") != null);
}

/// --- Minimal WebSocket client for the duplex tests (Feature 3).
/// The RFC 6455 handshake, masked frames out, unmasked frames in.
/// Only what the test needs: text/binary/ping out; text/binary/
/// pong in. The caller holds ONE reader + writer for the whole
/// connection (a fresh Reader per call would drop bytes the
/// previous one buffered from the socket).

/// Send the WebSocket handshake for GET /v1/stream and expect a
/// 101 Switching Protocols. The reader/writer stay open for frames.
fn wsHandshake(reader: *std.Io.Reader, writer: *std.Io.Writer) !void {
    // The RFC 6455 example key (the server echoes the accept; the
    // test checks the 101, not the SHA-1).
    try writer.writeAll("GET /v1/stream HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n");
    try writer.flush();
    // Read the 101 headers (until \r\n\r\n).
    var head: [4096]u8 = undefined;
    var n: usize = 0;
    while (n < head.len) {
        const b = try reader.takeByte();
        head[n] = b;
        n += 1;
        if (n >= 4 and std.mem.eql(u8, head[n - 4 .. n], "\r\n\r\n")) break;
    }
    try std.testing.expect(std.mem.startsWith(u8, head[0..n], "HTTP/1.1 101"));
}

/// Send one masked frame (client -> server must be masked).
/// opcode 1 = text, 2 = binary, 8 = close, 9 = ping.
fn wsSendFrame(writer: *std.Io.Writer, opcode: u8, payload: []const u8) !void {
    var hdr: [14]u8 = undefined;
    hdr[0] = 0x80 | opcode; // FIN + opcode
    var hlen: usize = 2;
    if (payload.len < 126) {
        hdr[1] = 0x80 | @as(u8, @intCast(payload.len));
    } else if (payload.len <= 0xffff) {
        hdr[1] = 0x80 | 126;
        std.mem.writeInt(u16, hdr[2..4], @intCast(payload.len), .big);
        hlen = 4;
    } else {
        hdr[1] = 0x80 | 127;
        std.mem.writeInt(u64, hdr[2..10], @intCast(payload.len), .big);
        hlen = 10;
    }
    // A fixed mask (the RFC 6455 example).
    const mask = [4]u8{ 0x37, 0xfa, 0x21, 0x3d };
    @memcpy(hdr[hlen .. hlen + 4], &mask);
    hlen += 4;
    try writer.writeAll(hdr[0..hlen]);
    // Mask the payload (the test frames are at most a few KB).
    var masked: [8192]u8 = undefined;
    var off: usize = 0;
    while (off < payload.len) {
        const n = @min(masked.len, payload.len - off);
        for (payload[off .. off + n], 0..) |b, i| masked[i] = b ^ mask[(off + i) % 4];
        try writer.writeAll(masked[0..n]);
        off += n;
    }
    try writer.flush();
}

/// Read one server frame (unmasked). Returns the opcode and an
/// owned payload (the caller frees it).
const WsFrame = struct { opcode: u8, payload: []u8 };
fn wsReadFrame(reader: *std.Io.Reader, alloc: std.mem.Allocator) !WsFrame {
    const b0 = try reader.takeByte();
    const b1 = try reader.takeByte();
    const opcode = b0 & 0x0f;
    try std.testing.expect(b0 & 0x80 != 0); // the server never fragments
    try std.testing.expect(b1 & 0x80 == 0); // server frames are unmasked
    const len7 = b1 & 0x7f;
    var len: usize = len7;
    if (len7 == 126) len = try reader.takeInt(u16, .big);
    if (len7 == 127) len = @intCast(try reader.takeInt(u64, .big));
    const borrowed = try reader.take(len);
    const payload = try alloc.dupe(u8, borrowed);
    return .{ .opcode = opcode, .payload = payload };
}

/// Watchdog for the duplex test: if the server never answers, the
/// test would block in a socket read forever. A detached thread
/// used to close the stream after `seconds` unless `done` is set —
/// but closing a socket from another thread while a read is in
/// flight (or about to start) makes the read fail with EBADF, and
/// Zig 0.17's threaded IO panics on EBADF ("programmer bug caused
/// syscall error: BADF"), crashing the whole suite instead of
/// failing the test. So the watchdog shuts the socket down
/// (SHUT_RDWR) instead: a blocked read returns EOF, the test
/// fails normally, and the fd stays valid, so it can never be
/// closed under a live reader or reused by another socket. The
/// test joins this thread before closing the stream (see below),
/// so the watchdog never touches the stream after it is closed —
/// shutdown on a closed fd would panic the same way.
///
/// The bound is 300 s, not 120 s: on a slow machine the full
/// duplex turn (ASR model load + 6.4 s transcription + 1.9 GB
/// TTS model load + 3-sentence synthesis) takes well over two
/// minutes when TTS fits, and the watchdog starts at connect —
/// before any of that work. With 120 s the socket was shut down
/// mid-turn (EndOfStream in the reply wait) on this VM the first
/// time TTS fit. The watchdog is only a safety valve against a
/// hung server; the test sets `done` as soon as it finishes, so a
/// passing run never waits it out.
fn wsWatchdog(stream: *std.Io.net.Stream, io: std.Io, done: *std.atomic.Value(bool), seconds: u64) void {
    var waited: u64 = 0;
    while (waited < seconds) : (waited += 1) {
        std.Io.sleep(io, .fromMilliseconds(1000), .awake) catch {};
        if (done.load(.acquire)) return;
    }
    stream.shutdown(io, .both) catch {};
}

test "integration: websocket duplex streams asr and answers a text turn" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const asr_path = "models/moonshine-streaming-small-q8_0.gguf";
    std.Io.Dir.cwd().access(io, asr_path, .{}) catch return error.SkipZigTest;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[[models]]
        \\name = "moonshine-small"
        \\kind = "stt"
        \\file = "models/moonshine-streaming-small-q8_0.gguf"
        \\streaming = true
        \\language = "en"
        \\[[models]]
        \\name = "qwen3-tts-0.6b"
        \\kind = "tts"
        \\file = "models/qwen3-tts-12hz-0.6b-base-q8_0.gguf"
        \\voice = "liberian-voice-01"
        \\reference_wav = "assets/voices/demo-voice.wav"
        \\reference_text = "Hello, this is Sando, your Liberian voice. I can hear you, and I can speak."
        \\streaming = true
        \\language = "en"
        \\
    );
    const eng = try engine.Engine.init(alloc, io, cfg);
    var server = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    defer server.deinit();
    const port = server.boundPort();
    const thread = try std.Thread.spawn(.{}, runServerThread, .{&server});
    defer thread.join();
    defer server.shutdown();

    // Connect + handshake. The TTS audio leg depends on the model
    // fitting this machine when the server checks it at connect
    // time (handleStream loads ASR first, then checks the TTS fit):
    // measure free memory BEFORE connecting. A check taken after
    // the turns measures a machine that already holds the TTS
    // model when it loaded, so it says "too_big" exactly when
    // frames arrived — the same post-hoc race as the warmup test.
    // The ASR leg runs first, so predict with the ASR size plus a
    // margin for session overhead; in the grey zone either outcome
    // is legitimate and nothing is asserted. A missing TTS file
    // also asserts nothing (the turns themselves are still tested).
    const tts_path = "models/qwen3-tts-12hz-0.6b-base-q8_0.gguf";
    const tts_size = if (std.Io.Dir.cwd().statFile(io, tts_path, .{})) |st| st.size else |_| 0;
    const asr_size = models.fileSize(io, asr_path) catch 0;
    const TtsExpect = enum { must_stream, must_skip, either };
    const tts_expect: TtsExpect = if (tts_size == 0) .either else if (oneapi.memAvailableBytes(alloc, io)) |free| blk: {
        if (free < tts_size) break :blk .must_skip;
        if (free > tts_size + asr_size + (512 << 20)) break :blk .must_stream;
        break :blk .either;
    } else .either;
    const addr = try std.Io.net.IpAddress.parse("127.0.0.1", port);
    var stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);
    var done = std.atomic.Value(bool).init(false);
    const watchdog = try std.Thread.spawn(.{}, wsWatchdog, .{ &stream, io, &done, 300 });
    // Join the watchdog before the stream is closed (defers run
    // LIFO: done, join, close): it must be dead before close runs,
    // or its shutdown could land on a closed fd and panic. Done is
    // set first so the join returns within a second.
    defer watchdog.join();
    defer done.store(true, .release);
    var rbuf: [8192]u8 = undefined;
    var wbuf: [8192]u8 = undefined;
    var reader = stream.reader(io, &rbuf);
    var writer = stream.writer(io, &wbuf);
    try wsHandshake(&reader.interface, &writer.interface);

    // The ready message carries the conversation id.
    const ready = try wsReadFrame(&reader.interface, alloc);
    defer alloc.free(ready.payload);
    try std.testing.expectEqual(@as(u8, 1), ready.opcode);
    try std.testing.expect(std.mem.indexOf(u8, ready.payload, "\"type\":\"ready\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ready.payload, "\"conversation_id\":\"") != null);

    // Send the demo voice as 10 ms s16 frames, then 1 s of silence
    // so the 600 ms endpoint fires and a turn runs.
    const wav_bytes = try std.Io.Dir.cwd().readFileAlloc(io, "assets/voices/demo-voice.wav", alloc, .limited(1 << 20));
    defer alloc.free(wav_bytes);
    var wav = try audio.parseWav(alloc, wav_bytes);
    defer wav.deinit(alloc);
    var pcm: [480]u8 = undefined; // 240 samples * 2 bytes
    var sent: usize = 0;
    while (sent < wav.samples.len) {
        const n = @min(240, wav.samples.len - sent);
        for (wav.samples[sent .. sent + n], 0..) |s, i| {
            const v: i16 = @intFromFloat(@round(@max(-1, @min(1, s)) * 32767));
            const uv: u16 = @bitCast(v);
            pcm[i * 2] = @intCast(uv & 0xff);
            pcm[i * 2 + 1] = @intCast(uv >> 8);
        }
        // Pad a short last frame with silence (the server needs
        // whole 10 ms frames to count samples).
        for (n..240) |i| {
            pcm[i * 2] = 0;
            pcm[i * 2 + 1] = 0;
        }
        try wsSendFrame(&writer.interface, 2, pcm[0 .. 240 * 2]);
        sent += n;
    }
    const silence = std.mem.zeroes([480]u8);
    for (0..100) |_| try wsSendFrame(&writer.interface, 2, &silence);

    // A ping while the turn runs: the reader thread is free (the
    // turn runs in the downlink), so the pong must arrive BEFORE
    // the reply. A single-threaded reader would answer the ping
    // only after the turn finished — after the reply.
    try wsSendFrame(&writer.interface, 9, &.{});
    var saw_pong = false;
    var pong_before_reply = false;
    var audio_turn_reply: ?[]u8 = null;
    defer if (audio_turn_reply) |b| alloc.free(b);
    // The reply arrives only after the turn's TTS audio has
    // streamed (the downlink drains TTS before sending final +
    // reply), and every 10 ms of audio is one binary frame — a
    // ~2 s reply is already ~200 frames. A 200-frame cap expires
    // before the reply on a machine where TTS fits (CI run
    // 47017799511: the loop read 200 frames, all TTS audio, no
    // reply yet). The 300 s watchdog above is the real time
    // bound; this cap is only a safety valve against a runaway
    // server, so it is generous.
    var frames: usize = 0;
    while (frames < 5000 and audio_turn_reply == null) : (frames += 1) {
        const f = try wsReadFrame(&reader.interface, alloc);
        defer alloc.free(f.payload);
        switch (f.opcode) {
            10 => {
                saw_pong = true;
                if (audio_turn_reply == null) pong_before_reply = true;
            },
            1 => {
                if (std.mem.indexOf(u8, f.payload, "\"type\":\"reply\"") != null) {
                    audio_turn_reply = try alloc.dupe(u8, f.payload);
                }
            },
            else => {},
        }
    }
    try std.testing.expect(saw_pong);
    try std.testing.expect(pong_before_reply);
    try std.testing.expect(audio_turn_reply != null);
    try std.testing.expect(std.mem.indexOf(u8, audio_turn_reply.?, "Sando") != null);
    try std.testing.expect(std.mem.indexOf(u8, audio_turn_reply.?, "Good to hear you") != null);

    // A text turn over the same connection.
    try wsSendFrame(&writer.interface, 1, "{\"type\":\"text\",\"text\":\"hello\"}");
    var text_reply: ?[]u8 = null;
    defer if (text_reply) |b| alloc.free(b);
    var binary_frames: usize = 0;
    // Same 5000-frame bound as the audio turn above: the text
    // turn's TTS audio streams before its reply too, and the same
    // ~2 s of audio would exhaust a 200-frame cap on a machine
    // where TTS fits.
    frames = 0;
    while (frames < 5000 and text_reply == null) : (frames += 1) {
        const f = try wsReadFrame(&reader.interface, alloc);
        defer alloc.free(f.payload);
        switch (f.opcode) {
            2 => binary_frames += 1,
            1 => {
                if (std.mem.indexOf(u8, f.payload, "\"type\":\"reply\"") != null) {
                    text_reply = try alloc.dupe(u8, f.payload);
                }
            },
            else => {},
        }
    }
    try std.testing.expect(text_reply != null);
    try std.testing.expect(std.mem.indexOf(u8, text_reply.?, "Good to hear you") != null);
    // The TTS audio leg depends on the model fitting this machine:
    // on the VM it does not (no binary frames, tts unavailable);
    // on a machine with room it streams (binary frames arrive).
    // The expectation was measured before connecting (see above);
    // a post-turn check would measure the loaded model instead.
    switch (tts_expect) {
        .must_stream => try std.testing.expect(binary_frames > 0),
        .must_skip => try std.testing.expectEqual(@as(usize, 0), binary_frames),
        .either => {},
    }

    // Interrupt the (idle) conversation: the control message acks.
    try wsSendFrame(&writer.interface, 1, "{\"type\":\"interrupt\"}");
    var ack: ?[]u8 = null;
    defer if (ack) |b| alloc.free(b);
    frames = 0;
    while (frames < 50 and ack == null) : (frames += 1) {
        const f = try wsReadFrame(&reader.interface, alloc);
        defer alloc.free(f.payload);
        if (f.opcode == 1 and std.mem.indexOf(u8, f.payload, "\"type\":\"interrupted\"") != null) {
            ack = try alloc.dupe(u8, f.payload);
        }
    }
    try std.testing.expect(ack != null);
    try std.testing.expect(std.mem.indexOf(u8, ack.?, "\"discarded\":") != null);

    // A bad control message is an error, not a disconnect.
    try wsSendFrame(&writer.interface, 1, "not json");
    var err_json: ?[]u8 = null;
    defer if (err_json) |b| alloc.free(b);
    frames = 0;
    while (frames < 50 and err_json == null) : (frames += 1) {
        const f = try wsReadFrame(&reader.interface, alloc);
        defer alloc.free(f.payload);
        if (f.opcode == 1 and std.mem.indexOf(u8, f.payload, "\"type\":\"error\"") != null) {
            err_json = try alloc.dupe(u8, f.payload);
        }
    }
    try std.testing.expect(err_json != null);

    // Clean close.
    try wsSendFrame(&writer.interface, 8, &.{});
}

// ---------------------------------------------------------------------------
// Mock OpenAI-compatible brain endpoint (for the server brain tests).
// ---------------------------------------------------------------------------

/// libc setenv/unsetenv: Zig 0.17 exposes `getenv` only, so the
/// tests declare the setters themselves (same libc the readers
/// already use). setenv copies both strings, so the caller's
/// buffers may be freed right after the call.
extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

/// A mock OpenAI-compatible chat-completions endpoint: records
/// the Authorization header and body of every request it sees and
/// answers each one with the same SSE reply. Runs on its own
/// thread on an ephemeral port; like brain.zig's loopback server
/// it is never joined — process exit ends it.
const MockBrainEndpoint = struct {
    port: std.atomic.Value(u16) = std.atomic.Value(u16).init(0),
    ready: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    requests: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    auth_buf: [512]u8 = undefined,
    auth_len: usize = 0,
    auth_seen: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    body_buf: [16384]u8 = undefined,
    body_len: usize = 0,
    body_seen: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// The reply text, sent as one SSE content chunk.
    reply_text: []const u8 = "Hello from the mock brain endpoint.",
};

fn mockBrainEndpointThread(state: *MockBrainEndpoint, io: std.Io) void {
    const addr = std.Io.net.IpAddress.parse("127.0.0.1", 0) catch return;
    var listener = addr.listen(io, .{}) catch return;
    defer listener.deinit(io);
    state.port.store(listener.socket.address.getPort(), .release);
    state.ready.store(true, .release);
    while (true) {
        var stream = listener.accept(io) catch return;
        mockBrainEndpointServe(state, io, &stream) catch {};
        stream.close(io);
    }
}

fn mockBrainEndpointServe(state: *MockBrainEndpoint, io: std.Io, stream: *std.Io.net.Stream) !void {
    var in_buf: [8192]u8 = undefined;
    var out_buf: [8192]u8 = undefined;
    var reader = stream.reader(io, &in_buf);
    var writer = stream.writer(io, &out_buf);
    var http_server = std.http.Server.init(&reader.interface, &writer.interface);
    var req = try http_server.receiveHead();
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
    // Read the request body (Content-Length): the
    // chat-completions JSON the brain built — model, messages,
    // temperature, max_tokens. A fixed-buffer allocator is
    // enough; the body is copied into the state buffer for the
    // test to assert on.
    var body_storage: [16384]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&body_storage);
    if (req.head.content_length) |len| {
        if (len > 0) {
            var rbuf: [4096]u8 = undefined;
            const body_reader = req.readerExpectContinue(&rbuf) catch null;
            if (body_reader) |br| {
                if (br.readAllocShort(fba.allocator(), 16384) catch null) |b| {
                    const n = @min(b.len, state.body_buf.len);
                    @memcpy(state.body_buf[0..n], b[0..n]);
                    state.body_len = n;
                    state.body_seen.store(true, .release);
                }
            }
        }
    }
    _ = state.requests.fetchAdd(1, .release);
    var sse_buf: [1024]u8 = undefined;
    const sse = std.fmt.bufPrint(&sse_buf, "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{s}\"}}}}]}}\n\ndata: [DONE]\n\n", .{state.reply_text}) catch return;
    try req.respond(sse, .{ .status = .ok, .extra_headers = &.{.{ .name = "Content-Type", .value = "text/event-stream" }} });
}

/// Wait for a mock endpoint to be listening (bounded spin, like
/// brain.zig's loopback test).
fn waitMockEndpointReady(state: *MockBrainEndpoint) !void {
    var waited: u32 = 0;
    while (!state.ready.load(.acquire)) : (waited += 1) {
        if (waited > 50_000_000) return error.TestFailed;
    }
}

/// Wait until the mock endpoint has served `n` requests.
fn waitMockEndpointRequests(state: *MockBrainEndpoint, n: u32) !void {
    var waited: u32 = 0;
    while (state.requests.load(.acquire) < n) : (waited += 1) {
        if (waited > 50_000_000) return error.TestFailed;
    }
}

/// Engine config text with a [brain] section. No models: the
/// server's ask path needs none.
fn brainTestConfig(alloc: std.mem.Allocator, url: []const u8, model: []const u8, temperature: f32, max_tokens: ?u32) ![]u8 {
    if (max_tokens) |mt| {
        return std.fmt.allocPrint(alloc,
            \\[runtime]
            \\mode = "realtime"
            \\sample_rate = 24000
            \\channels = 1
            \\[hardware]
            \\backend = "auto"
            \\[brain]
            \\url = "{s}"
            \\model = "{s}"
            \\temperature = {d}
            \\max_tokens = {d}
            \\
        , .{ url, model, temperature, mt });
    }
    return std.fmt.allocPrint(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\[brain]
        \\url = "{s}"
        \\model = "{s}"
        \\temperature = {d}
        \\
    , .{ url, model, temperature });
}

/// Start a server (on an ephemeral port) from a config text, in
/// `server_out`. The server owns the engine. Caller defers, in
/// this order: `defer server.deinit(); defer thread.join(); defer
/// server.shutdown();` (LIFO runs shutdown, join, deinit).
fn initBrainTestServer(alloc: std.mem.Allocator, io: std.Io, config_text: []const u8, server_out: *Server) !std.Thread {
    const cfg = try config.parse(alloc, config_text);
    var eng = try engine.Engine.init(alloc, io, cfg);
    errdefer eng.deinit();
    server_out.* = try Server.init(alloc, io, .{ .host = "127.0.0.1", .port = 0 }, eng, null);
    errdefer server_out.deinit();
    return std.Thread.spawn(.{}, runServerThread, .{server_out});
}

/// Create a conversation on the test server and ask it "hello".
/// Returns the ask response body (owned by the caller).
fn askHelloOnServer(alloc: std.mem.Allocator, io: std.Io, port: u16) ![]u8 {
    const c = try testRequestRetry(alloc, io, port, "POST /v1/conversation HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 17\r\nConnection: close\r\n\r\n{\"language\":\"en\"}");
    defer alloc.free(c.body);
    try std.testing.expectEqual(@as(u16, 201), c.status);
    const id_start = std.mem.indexOf(u8, c.body, "\"id\":\"").? + 6;
    const id_end = std.mem.indexOfScalarPos(u8, c.body, id_start, '"').?;
    const conv_id = c.body[id_start..id_end];
    const payload = "{\"text\":\"hello\"}";
    const req = try std.fmt.allocPrint(alloc, "POST /v1/conversation/{s}/ask HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ conv_id, payload.len, payload });
    defer alloc.free(req);
    const r = try testRequestRetry(alloc, io, port, req);
    defer alloc.free(r.body);
    try std.testing.expectEqual(@as(u16, 200), r.status);
    return alloc.dupe(u8, r.body);
}

/// A loopback port nothing is listening on (bound, read, closed).
fn closedLoopbackPort(io: std.Io) !u16 {
    const addr = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
    var listener = try addr.listen(io, .{});
    const port = listener.socket.address.getPort();
    listener.deinit(io);
    return port;
}

test "integration: server ask uses the configured http brain" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    _ = unsetenv("SANDO_BRAIN_API_KEY");
    _ = setenv("SANDO_BRAIN_API_KEY", "verify-key-abc", 1);
    defer _ = unsetenv("SANDO_BRAIN_API_KEY");

    var endpoint = MockBrainEndpoint{};
    const mock_thread = try std.Thread.spawn(.{}, mockBrainEndpointThread, .{&endpoint, io});
    _ = mock_thread; // Never joined: process exit ends it.
    try waitMockEndpointReady(&endpoint);
    const brain_url = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}/v1/chat/completions", .{endpoint.port.load(.acquire)});
    defer alloc.free(brain_url);
    const config_text = try brainTestConfig(alloc, brain_url, "verify-model", 1.3, 42);
    defer alloc.free(config_text);

    var server: Server = undefined;
    const thread = try initBrainTestServer(alloc, io, config_text, &server);
    defer server.deinit();
    defer thread.join();
    defer server.shutdown();
    const port = server.boundPort();

    const ask_body = try askHelloOnServer(alloc, io, port);
    defer alloc.free(ask_body);
    // The reply came from the mock endpoint, not the canned mock
    // brain — and the ask says the configured brain ran.
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "Hello from the mock brain endpoint.") != null);
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "Good to hear you") == null);
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "\"brain\":\"ran\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "\"brain_note\":null") != null);
    // The endpoint saw the request, with the key, the system
    // message, the sampling settings, and the model.
    try waitMockEndpointRequests(&endpoint, 1);
    try std.testing.expectEqual(@as(u32, 1), endpoint.requests.load(.acquire));
    try std.testing.expect(endpoint.auth_seen.load(.acquire));
    try std.testing.expectEqualStrings("Bearer verify-key-abc", endpoint.auth_buf[0..endpoint.auth_len]);
    try std.testing.expect(endpoint.body_seen.load(.acquire));
    const seen_body = endpoint.body_buf[0..endpoint.body_len];
    try std.testing.expect(std.mem.indexOf(u8, seen_body, "\"model\":\"verify-model\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, seen_body, "\"role\":\"system\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, seen_body, "\"role\":\"user\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, seen_body, "\"temperature\":1.3") != null);
    try std.testing.expect(std.mem.indexOf(u8, seen_body, "\"max_tokens\":42") != null);
    // The system message comes before the user message.
    try std.testing.expect(std.mem.indexOf(u8, seen_body, "\"role\":\"system\"").? < std.mem.indexOf(u8, seen_body, "\"role\":\"user\"").?);
}

test "integration: server ask uses the http brain for a non-default url without a key" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    _ = unsetenv("SANDO_BRAIN_API_KEY");
    defer _ = unsetenv("SANDO_BRAIN_API_KEY");

    var endpoint = MockBrainEndpoint{};
    const mock_thread = try std.Thread.spawn(.{}, mockBrainEndpointThread, .{&endpoint, io});
    _ = mock_thread; // Never joined: process exit ends it.
    try waitMockEndpointReady(&endpoint);
    const brain_url = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}/v1/chat/completions", .{endpoint.port.load(.acquire)});
    defer alloc.free(brain_url);
    const config_text = try brainTestConfig(alloc, brain_url, "verify-model", 1.3, 42);
    defer alloc.free(config_text);

    var server: Server = undefined;
    const thread = try initBrainTestServer(alloc, io, config_text, &server);
    defer server.deinit();
    defer thread.join();
    defer server.shutdown();
    const port = server.boundPort();

    const ask_body = try askHelloOnServer(alloc, io, port);
    defer alloc.free(ask_body);
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "Hello from the mock brain endpoint.") != null);
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "\"brain\":\"ran\"") != null);
    // A non-default URL alone selects HTTP — and with no key set,
    // no Authorization header reaches the endpoint.
    try waitMockEndpointRequests(&endpoint, 1);
    try std.testing.expect(!endpoint.auth_seen.load(.acquire));
}

test "integration: server ask falls back to the mock brain when the http brain is down" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    _ = unsetenv("SANDO_BRAIN_API_KEY");
    _ = setenv("SANDO_BRAIN_API_KEY", "verify-key-abc", 1);
    defer _ = unsetenv("SANDO_BRAIN_API_KEY");

    const dead_port = try closedLoopbackPort(io);
    const brain_url = try std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}/v1/chat/completions", .{dead_port});
    defer alloc.free(brain_url);
    const config_text = try brainTestConfig(alloc, brain_url, "verify-model", 1.3, 42);
    defer alloc.free(config_text);

    var server: Server = undefined;
    const thread = try initBrainTestServer(alloc, io, config_text, &server);
    defer server.deinit();
    defer thread.join();
    defer server.shutdown();
    const port = server.boundPort();

    const ask_body = try askHelloOnServer(alloc, io, port);
    defer alloc.free(ask_body);
    // Still 200, still answered — from the mock — and the response
    // says so plainly instead of claiming the real brain answered.
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "Good to hear you") != null);
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "\"brain\":\"unavailable\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "\"brain_note\":\"brain failed (") != null);
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "local mock brain") != null);
}

test "integration: server ask uses the mock brain with default brain config" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    _ = unsetenv("SANDO_BRAIN_API_KEY");
    defer _ = unsetenv("SANDO_BRAIN_API_KEY");

    // No [brain] section at all: defaults, no key — the mock
    // brain, exactly as before.
    const config_text =
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\
    ;
    var server: Server = undefined;
    const thread = try initBrainTestServer(alloc, io, config_text, &server);
    defer server.deinit();
    defer thread.join();
    defer server.shutdown();
    const port = server.boundPort();

    const ask_body = try askHelloOnServer(alloc, io, port);
    defer alloc.free(ask_body);
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "Good to hear you") != null);
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "\"brain\":\"ran\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ask_body, "\"brain_note\":null") != null);
}
