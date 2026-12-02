//! OneAPI — the single unified API surface for SANDO Audio
//! (Phase 5).
//!
//! One contract, one set of error codes, one auth model, shared by
//! the REST server (`serve`), the SDKs, and the C API. This module
//! owns:
//!   - the error-code table (machine-readable `code` + HTTP status),
//!   - JSON escaping / small request parsing (std.json, no new deps),
//!   - API-key auth (environment only, never a file, never logged),
//!   - the server metrics counters (uptime, per-endpoint counts,
//!     ASR latency percentiles),
//!   - the free-RAM guard shared by the CLI and the server: a model
//!     that does not fit in free RAM is refused honestly, never
//!     loaded into an OOM.
//!
//! Nothing here touches the network or the engine: `server.zig`
//! owns the socket, the routes, and the sessions.

const std = @import("std");

/// Machine-readable error codes. Every API error response is
/// `{"error":{"code":"<code>","message":"<human text>"}}`.
pub const ApiErrorCode = enum {
    bad_request,
    unauthorized,
    not_found,
    method_not_allowed,
    too_large,
    model_not_found,
    model_loaded,
    registry_full,
    asr_unavailable,
    tts_unavailable,
    engine_unavailable,
    session_not_found,
    session_full,
    internal,

    pub fn code(self: ApiErrorCode) []const u8 {
        return switch (self) {
            .bad_request => "bad_request",
            .unauthorized => "unauthorized",
            .not_found => "not_found",
            .method_not_allowed => "method_not_allowed",
            .too_large => "too_large",
            .model_not_found => "model_not_found",
            .model_loaded => "model_loaded",
            .registry_full => "registry_full",
            .asr_unavailable => "asr_unavailable",
            .tts_unavailable => "tts_unavailable",
            .engine_unavailable => "engine_unavailable",
            .session_not_found => "session_not_found",
            .session_full => "session_full",
            .internal => "internal",
        };
    }

    pub fn httpStatus(self: ApiErrorCode) std.http.Status {
        return switch (self) {
            .bad_request => .bad_request,
            .unauthorized => .unauthorized,
            .not_found => .not_found,
            .method_not_allowed => .method_not_allowed,
            .too_large => .payload_too_large,
            .model_not_found => .not_found,
            .model_loaded => .conflict,
            .registry_full => .conflict,
            .asr_unavailable => .service_unavailable,
            .tts_unavailable => .service_unavailable,
            .engine_unavailable => .service_unavailable,
            .session_not_found => .not_found,
            .session_full => .service_unavailable,
            .internal => .internal_server_error,
        };
    }
};

/// Escape `text` for inclusion inside a JSON string. Returns an
/// owned slice (the caller frees it). Control characters become
/// `\u00XX`; `"` and `\` are backslash-escaped. Anything else —
/// including multi-byte UTF-8 — passes through unchanged.
pub fn jsonEscape(alloc: std.mem.Allocator, text: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(alloc);
    for (text) |c| {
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
                    try out.print(alloc, "\\u{x:0>4}", .{c});
                } else {
                    try out.append(alloc, c);
                }
            },
        }
    }
    return out.toOwnedSlice(alloc);
}

/// Build an error body: `{"error":{"code":"...","message":"..."}}`.
/// Owned; the caller frees it.
pub fn errorJson(alloc: std.mem.Allocator, err_code: ApiErrorCode, message: []const u8) ![]u8 {
    const escaped = try jsonEscape(alloc, message);
    defer alloc.free(escaped);
    return std.fmt.allocPrint(alloc, "{{\"error\":{{\"code\":\"{s}\",\"message\":\"{s}\"}}}}", .{ err_code.code(), escaped });
}

/// The API key, from the environment only (`SANDO_API_KEY`).
/// Never read from the config file, never given a default, never
/// logged. Returns null when unset (open dev mode — the server
/// must warn loudly). The returned slice is borrowed from the
/// process environment. (The CLI fills the environment from a
/// `.env` file at startup when one exists — see `loadDotEnv` —
/// but the config file is never a key source.)
pub fn readApiKey() ?[]const u8 {
    const raw = std.c.getenv("SANDO_API_KEY") orelse return null;
    const key = std.mem.span(raw);
    if (key.len == 0) return null;
    return key;
}

/// The brain key, from the environment only
/// (`SANDO_BRAIN_API_KEY`). Same rules as `readApiKey`: never
/// read from the config file, never a CLI flag, never logged,
/// never given a default. Returns null when unset — the brain
/// then talks to its endpoint without an Authorization header
/// (local Ollama). The returned slice is borrowed from the
/// process environment.
pub fn readBrainApiKey() ?[]const u8 {
    const raw = std.c.getenv("SANDO_BRAIN_API_KEY") orelse return null;
    const key = std.mem.span(raw);
    if (key.len == 0) return null;
    return key;
}

/// libc setenv/unsetenv: Zig 0.17 exposes `getenv` only, so the
/// .env loader declares the setters itself (same libc the
/// readers above already use). setenv copies both strings, so
/// the caller's buffers may be freed right after the call.
extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

/// NUL-terminated copy of `s` (same helper as audiocpp.zig:
/// std 0.17 has no `Allocator.dupeZ`). The caller frees it.
fn dupeZ(alloc: std.mem.Allocator, s: []const u8) ![:0]const u8 {
    const buf = try alloc.allocSentinel(u8, s.len, 0);
    @memcpy(buf[0..s.len], s);
    return buf[0..s.len :0];
}

/// Load a `.env` file (`KEY=value` lines) into the process
/// environment, so the owner can drop keys in a file instead of
/// exporting them every time. Rules:
/// - Blank lines and full-line `#` comments are ignored; an
///   optional `export ` prefix is accepted.
/// - Surrounding single or double quotes are stripped from the
///   value (`KEY="a b"` → `a b`).
/// - A variable already set in the real environment is NEVER
///   overwritten — the real environment wins.
/// - A missing file is fine (no-op); any other read error is
///   returned to the caller.
/// - Lines without `=`, with an empty key, or with whitespace in
///   the key are ignored.
/// The file itself is never committed (`.env` + `.env.*` are in
/// .gitignore) and the values are never logged — this only fills
/// the process environment that `readApiKey` / `readBrainApiKey`
/// already read from.
pub fn loadDotEnvFile(alloc: std.mem.Allocator, io: std.Io, path: []const u8) !void {
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(1 << 20)) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer alloc.free(text);
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        if (line[0] == '#') continue;
        const rest = if (std.mem.startsWith(u8, line, "export ")) std.mem.trim(u8, line["export ".len..], " \t") else line;
        if (rest.len == 0 or rest[0] == '#') continue;
        const eq = std.mem.indexOfScalar(u8, rest, '=') orelse continue;
        const key = std.mem.trim(u8, rest[0..eq], " \t");
        if (key.len == 0) continue;
        if (std.mem.indexOfAny(u8, key, " \t") != null) continue;
        var value = std.mem.trim(u8, rest[eq + 1 ..], " \t");
        if (value.len >= 2 and ((value[0] == '"' and value[value.len - 1] == '"') or (value[0] == '\'' and value[value.len - 1] == '\''))) {
            value = value[1 .. value.len - 1];
        }
        const key_z = try dupeZ(alloc, key);
        defer alloc.free(key_z);
        // Real environment wins: never overwrite a variable that
        // is already set, even to an empty value.
        if (std.c.getenv(key_z) != null) continue;
        const value_z = try dupeZ(alloc, value);
        defer alloc.free(value_z);
        _ = setenv(key_z, value_z, 1);
    }
}

/// Load `.env` from the working directory, if one exists. A
/// missing file is a no-op. Called once at CLI startup, before
/// any key is read.
pub fn loadDotEnv(alloc: std.mem.Allocator, io: std.Io) !void {
    return loadDotEnvFile(alloc, io, ".env");
}

/// Compare a presented `Authorization: Bearer <key>` header value
/// against the configured key. Timing-safe enough for a dev server:
/// a fixed-length comparison with no early exit on the value.
/// Returns false when no key is configured (open dev mode accepts
/// everything) — the caller decides whether that mode is allowed.
pub fn checkAuth(configured_key: ?[]const u8, auth_header: ?[]const u8) bool {
    const key = configured_key orelse return true;
    const header = auth_header orelse return false;
    const prefix = "Bearer ";
    if (!std.mem.startsWith(u8, header, prefix)) return false;
    const presented = header[prefix.len..];
    if (presented.len != key.len) return false;
    var diff: u8 = 0;
    for (presented, key) |a, b| diff |= a ^ b;
    return diff == 0;
}

/// Free RAM in bytes, from /proc/meminfo (MemAvailable). Null when
/// the file cannot be read (non-Linux) — callers must then load
/// without a guard and say so.
pub fn memAvailableBytes(alloc: std.mem.Allocator, io: std.Io) ?u64 {
    var file = std.Io.Dir.openFileAbsolute(io, "/proc/meminfo", .{}) catch return null;
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var reader = file.reader(io, &buf);
    const text = reader.interface.readAllocShort(alloc, 1 << 20) catch return null;
    defer alloc.free(text);
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            const rest = std.mem.trim(u8, line["MemAvailable:".len..], " \t");
            var it = std.mem.tokenizeScalar(u8, rest, ' ');
            const num = it.next() orelse return null;
            const kb = std.fmt.parseInt(u64, num, 10) catch return null;
            return kb * 1024;
        }
    }
    return null;
}

/// Does a model file of `size_bytes` fit in free RAM right now?
/// Returns `.fits`, `.too_big` (with the measured free bytes), or
/// `.unknown` (meminfo unreadable — the caller loads without a
/// guard and says so). Never loads a model that does not fit.
pub const FitCheck = union(enum) {
    fits,
    too_big: u64, // free bytes measured
    unknown,

    pub fn check(alloc: std.mem.Allocator, io: std.Io, size_bytes: u64) FitCheck {
        const free = memAvailableBytes(alloc, io) orelse return .unknown;
        if (size_bytes > free) return .{ .too_big = free };
        return .fits;
    }
};

/// Server metrics: uptime, total requests, per-endpoint counts, and
/// ASR latency samples (last 64, p50/p95 computed on demand).
/// Thread-safe (Fix 2): every method takes `mu`; handleMetrics
/// holds it across the whole render (see lock/unlock).
pub const Metrics = struct {
    started_ms: i64,
    total_requests: u64 = 0,
    /// Counts keyed by route pattern, e.g. "GET /v1/health".
    /// Owned keys live in the metrics' arena.
    counts: std.StringHashMap(u64),
    /// Last 64 ASR latencies in milliseconds (ring).
    asr_latencies_ms: [64]f64 = std.mem.zeroes([64]f64),
    asr_latency_count: usize = 0,
    asr_latency_next: usize = 0,
    /// Last 64 streaming-ASR times-to-first-result in ms (ring,
    /// Feature 1): from the first chunk pushed to the first text
    /// event written. With Moonshine the first text is the final
    /// (no partials), so TTFR equals time-to-final there.
    asr_ttfr_ms: [64]f64 = std.mem.zeroes([64]f64),
    asr_ttfr_count: usize = 0,
    asr_ttfr_next: usize = 0,
    /// Last error code seen (for the metrics page), if any.
    last_error: ?[]const u8 = null,
    alloc: std.mem.Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,

    pub fn init(alloc: std.mem.Allocator, io: std.Io, now_ms: i64) Metrics {
        return .{
            .started_ms = now_ms,
            .counts = std.StringHashMap(u64).init(alloc),
            .alloc = alloc,
            .io = io,
        };
    }

    pub fn deinit(self: *Metrics) void {
        self.counts.deinit();
        self.* = undefined;
    }

    /// Hold the lock across a multi-field read (handleMetrics).
    pub fn lock(self: *Metrics) void {
        self.mu.lockUncancelable(self.io);
    }

    pub fn unlock(self: *Metrics) void {
        self.mu.unlock(self.io);
    }

    pub fn record(self: *Metrics, route: []const u8) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.total_requests += 1;
        const entry = self.counts.getOrPut(route) catch return;
        if (!entry.found_existing) {
            entry.value_ptr.* = 0;
        }
        entry.value_ptr.* += 1;
    }

    pub fn recordAsrLatency(self: *Metrics, ms: f64) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.asr_latencies_ms[self.asr_latency_next] = ms;
        self.asr_latency_next = (self.asr_latency_next + 1) % self.asr_latencies_ms.len;
        if (self.asr_latency_count < self.asr_latencies_ms.len) self.asr_latency_count += 1;
    }

    /// Record one streaming-ASR time-to-first-result (Feature 1).
    pub fn recordAsrTtfr(self: *Metrics, ms: f64) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.asr_ttfr_ms[self.asr_ttfr_next] = ms;
        self.asr_ttfr_next = (self.asr_ttfr_next + 1) % self.asr_ttfr_ms.len;
        if (self.asr_ttfr_count < self.asr_ttfr_ms.len) self.asr_ttfr_count += 1;
    }

    /// Record the last error code seen. (Fix 2: the server used to
    /// write `metrics.last_error` directly from request handlers.)
    pub fn setLastError(self: *Metrics, code: []const u8) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.last_error = code;
    }

    fn sortedRing(ring: []const f64, count: usize, next: usize, buf: []f64) []f64 {
        var i: usize = 0;
        while (i < count) : (i += 1) {
            // Ring order: oldest first.
            const idx = (next + ring.len - count + i) % ring.len;
            buf[i] = ring[idx];
        }
        std.mem.sort(f64, buf[0..count], {}, std.sort.asc(f64));
        return buf[0..count];
    }

    fn sortedLatencies(self: *const Metrics, buf: []f64) []f64 {
        return sortedRing(&self.asr_latencies_ms, self.asr_latency_count, self.asr_latency_next, buf);
    }

    fn sortedTtfr(self: *const Metrics, buf: []f64) []f64 {
        return sortedRing(&self.asr_ttfr_ms, self.asr_ttfr_count, self.asr_ttfr_next, buf);
    }

    /// p50/p95 of the ASR latencies seen so far. Null when no ASR
    /// inference has run yet.
    pub const AsrPercentiles = struct { p50: f64, p95: f64 };

    pub fn asrPercentiles(self: *Metrics, buf: []f64) ?AsrPercentiles {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.asrPercentilesLocked(buf);
    }

    /// asrPercentiles with `mu` already held (handleMetrics).
    pub fn asrPercentilesLocked(self: *const Metrics, buf: []f64) ?AsrPercentiles {
        if (self.asr_latency_count == 0) return null;
        const sorted = self.sortedLatencies(buf);
        const p50 = sorted[(sorted.len - 1) / 2];
        const p95 = sorted[(sorted.len * 95 / 100) -| 1];
        return .{ .p50 = p50, .p95 = p95 };
    }

    /// p50/p95 of the streaming-ASR times-to-first-result (Feature 1).
    /// Null when no streaming ASR request has run yet.
    pub fn asrTtfrPercentiles(self: *Metrics, buf: []f64) ?AsrPercentiles {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.asrTtfrPercentilesLocked(buf);
    }

    /// asrTtfrPercentiles with `mu` already held (handleMetrics).
    pub fn asrTtfrPercentilesLocked(self: *const Metrics, buf: []f64) ?AsrPercentiles {
        if (self.asr_ttfr_count == 0) return null;
        const sorted = self.sortedTtfr(buf);
        const p50 = sorted[(sorted.len - 1) / 2];
        const p95 = sorted[(sorted.len * 95 / 100) -| 1];
        return .{ .p50 = p50, .p95 = p95 };
    }

    pub fn uptimeMs(self: *const Metrics, now_ms: i64) i64 {
        return now_ms - self.started_ms;
    }
};

/// Parse a small JSON request body into `T`. `T` must be a struct
/// of optional string fields (the request shapes below). Unknown
/// fields are ignored. Returns null when the body is not valid JSON
/// for `T` — the caller turns that into `bad_request`.
pub fn parseJsonBody(comptime T: type, alloc: std.mem.Allocator, body: []const u8) ?std.json.Parsed(T) {
    return std.json.parseFromSlice(T, alloc, body, .{ .ignore_unknown_fields = true }) catch null;
}

/// Request shapes (all fields optional; missing means "default").
pub const IdentifyRequest = struct {
    text: ?[]const u8 = null,
};

pub const VocabRequest = struct {
    word: ?[]const u8 = null,
    language: ?[]const u8 = null,
};

pub const RouteRequest = struct {
    text: ?[]const u8 = null,
};

pub const ConversationCreateRequest = struct {
    language: ?[]const u8 = null,
    voice: ?[]const u8 = null,
};

pub const AskRequest = struct {
    text: ?[]const u8 = null,
};

pub const ModelInstallRequest = struct {
    path: ?[]const u8 = null,
    name: ?[]const u8 = null,
    kind: ?[]const u8 = null,
};

test "jsonEscape escapes quotes, backslash, and control chars" {
    const alloc = std.testing.allocator;
    const out = try jsonEscape(alloc, "say \"hi\"\nback\\slash\x01");
    defer alloc.free(out);
    try std.testing.expectEqualStrings("say \\\"hi\\\"\\nback\\\\slash\\u0001", out);
}

test "errorJson shape" {
    const alloc = std.testing.allocator;
    const body = try errorJson(alloc, .unauthorized, "missing key");
    defer alloc.free(body);
    try std.testing.expectEqualStrings("{\"error\":{\"code\":\"unauthorized\",\"message\":\"missing key\"}}", body);
}

test "checkAuth: no configured key accepts everything (open dev mode)" {
    try std.testing.expect(checkAuth(null, null));
    try std.testing.expect(checkAuth(null, "Bearer anything"));
}

test "checkAuth: bearer compare" {
    try std.testing.expect(checkAuth("s3cret", "Bearer s3cret"));
    try std.testing.expect(!checkAuth("s3cret", "Bearer s3creT"));
    try std.testing.expect(!checkAuth("s3cret", "Bearer s3cret-extra"));
    try std.testing.expect(!checkAuth("s3cret", "Basic s3cret"));
    try std.testing.expect(!checkAuth("s3cret", null));
    try std.testing.expect(!checkAuth("s3cret", "Bearer "));
}

test "loadDotEnvFile picks up values, real env wins" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    // These tests own the two key variables for their duration:
    // start clean, restore clean at the end (the test binary is
    // one process, so a leaked variable would pollute later tests).
    _ = unsetenv("SANDO_BRAIN_API_KEY");
    _ = unsetenv("SANDO_API_KEY");
    defer {
        _ = unsetenv("SANDO_BRAIN_API_KEY");
        _ = unsetenv("SANDO_API_KEY");
    }
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = ".env", .data =
        \\# a comment line
        \\
        \\SANDO_BRAIN_API_KEY=dotenv-brain-key
        \\SANDO_API_KEY="dotenv-api-key"
        \\export SANDO_EXTRA = 'single quoted'
        \\
    });
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/.env", .{tmp.sub_path});
    defer alloc.free(path);
    try loadDotEnvFile(alloc, io, path);
    try std.testing.expectEqualStrings("dotenv-brain-key", readBrainApiKey().?);
    try std.testing.expectEqualStrings("dotenv-api-key", readApiKey().?);
    // Real environment wins over .env: set the real value, reload,
    // and the .env value must not overwrite it.
    _ = setenv("SANDO_BRAIN_API_KEY", "real-env-key", 1);
    try loadDotEnvFile(alloc, io, path);
    try std.testing.expectEqualStrings("real-env-key", readBrainApiKey().?);
    // A variable the .env sets that the real env does not have
    // still lands (the export-prefixed, single-quoted one).
    const extra = std.c.getenv("SANDO_EXTRA") orelse return error.TestFailed;
    try std.testing.expectEqualStrings("single quoted", std.mem.span(extra));
    _ = unsetenv("SANDO_EXTRA");
}

test "loadDotEnvFile ignores comments, blanks, and malformed lines" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    _ = unsetenv("SANDO_BRAIN_API_KEY");
    defer _ = unsetenv("SANDO_BRAIN_API_KEY");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = ".env", .data =
        \\# comment
        \\   # indented comment
        \\
        \\NOEQUALS HERE
        \\=no-key
        \\BAD KEY = spaced-key
        \\SANDO_BRAIN_API_KEY = spaced-value
        \\
    });
    const path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/.env", .{tmp.sub_path});
    defer alloc.free(path);
    try loadDotEnvFile(alloc, io, path);
    // Only the well-formed line landed, with spaces trimmed.
    try std.testing.expectEqualStrings("spaced-value", readBrainApiKey().?);
    // The malformed lines set nothing.
    try std.testing.expect(std.c.getenv("NOEQUALS HERE") == null);
    try std.testing.expect(std.c.getenv("BAD KEY") == null);
}

test "loadDotEnvFile with a missing file is a no-op" {
    const alloc = std.testing.allocator;
    try loadDotEnvFile(alloc, std.testing.io, ".zig-cache/tmp/does-not-exist/.env");
}

test "metrics percentiles over a known set" {
    const alloc = std.testing.allocator;
    var m = Metrics.init(alloc, std.testing.io, 0);
    defer m.deinit();
    // 10 samples: 10..100 ms.
    var i: usize = 0;
    while (i < 10) : (i += 1) m.recordAsrLatency(@floatFromInt((i + 1) * 10));
    var buf: [64]f64 = undefined;
    const p = m.asrPercentiles(&buf).?;
    try std.testing.expectEqual(@as(f64, 50), p.p50);
    try std.testing.expectEqual(@as(f64, 90), p.p95);
    try std.testing.expectEqual(@as(u64, 0), m.total_requests);
    m.record("GET /v1/health");
    m.record("GET /v1/health");
    m.record("POST /v1/infer");
    try std.testing.expectEqual(@as(u64, 3), m.total_requests);
    try std.testing.expectEqual(@as(u64, 2), m.counts.get("GET /v1/health").?);
}

test "metrics ttfr percentiles over a known set" {
    const alloc = std.testing.allocator;
    var m = Metrics.init(alloc, std.testing.io, 0);
    defer m.deinit();
    var buf: [64]f64 = undefined;
    try std.testing.expect(m.asrTtfrPercentiles(&buf) == null);
    // 10 samples: 10..100 ms — same shape as the latency test.
    var i: usize = 0;
    while (i < 10) : (i += 1) m.recordAsrTtfr(@floatFromInt((i + 1) * 10));
    const p = m.asrTtfrPercentiles(&buf).?;
    try std.testing.expectEqual(@as(f64, 50), p.p50);
    try std.testing.expectEqual(@as(f64, 90), p.p95);
    // The TTFR ring is independent of the latency ring.
    try std.testing.expect(m.asrPercentiles(&buf) == null);
    m.recordAsrLatency(42);
    try std.testing.expect(m.asrPercentiles(&buf) != null);
}

test "metrics percentiles empty" {
    const alloc = std.testing.allocator;
    var m = Metrics.init(alloc, std.testing.io, 0);
    defer m.deinit();
    var buf: [64]f64 = undefined;
    try std.testing.expect(m.asrPercentiles(&buf) == null);
}

test "metrics record concurrently from many threads without losing counts" {
    const alloc = std.testing.allocator;
    var m = Metrics.init(alloc, std.testing.io, 0);
    defer m.deinit();
    const N = 8;
    const M = 1000;
    const Ctx = struct {
        fn run(mm: *Metrics, n: usize) void {
            var i: usize = 0;
            while (i < n) : (i += 1) {
                mm.record("GET /v1/health");
                mm.recordAsrLatency(1.5);
            }
        }
    };
    var threads: [N]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Ctx.run, .{ &m, M });
    for (&threads) |*t| t.join();
    try std.testing.expectEqual(@as(u64, N * M), m.total_requests);
    try std.testing.expectEqual(@as(u64, N * M), m.counts.get("GET /v1/health").?);
    // The latency ring holds the last 64 samples, all 1.5 ms.
    try std.testing.expectEqual(@as(usize, 64), m.asr_latency_count);
    var buf: [64]f64 = undefined;
    const p = m.asrPercentiles(&buf).?;
    try std.testing.expectEqual(@as(f64, 1.5), p.p50);
    try std.testing.expectEqual(@as(f64, 1.5), p.p95);
}

test "parseJsonBody ignores unknown fields, rejects garbage" {
    const alloc = std.testing.allocator;
    var parsed = parseJsonBody(IdentifyRequest, alloc, "{\"text\":\"hello\",\"extra\":1}").?;
    defer parsed.deinit();
    try std.testing.expectEqualStrings("hello", parsed.value.text.?);
    try std.testing.expect(parseJsonBody(IdentifyRequest, alloc, "not json") == null);
    var empty = parseJsonBody(IdentifyRequest, alloc, "{}").?;
    defer empty.deinit();
    try std.testing.expect(empty.value.text == null);
}

test "memAvailableBytes reads a number on this machine" {
    const alloc = std.testing.allocator;
    const free = memAvailableBytes(alloc, std.testing.io);
    // /proc/meminfo exists on Linux; on other platforms this is null.
    if (free) |f| try std.testing.expect(f > 0);
}

test "error codes map to the right HTTP status" {
    try std.testing.expectEqual(std.http.Status.unauthorized, ApiErrorCode.unauthorized.httpStatus());
    try std.testing.expectEqual(std.http.Status.service_unavailable, ApiErrorCode.tts_unavailable.httpStatus());
    try std.testing.expectEqual(std.http.Status.conflict, ApiErrorCode.model_loaded.httpStatus());
    try std.testing.expectEqual(std.http.Status.not_found, ApiErrorCode.session_not_found.httpStatus());
}
