//! The engine: owns config, hardware, runtime, model registry, plugins,
//! frame pool and rings. One Engine per process.
//!
//! Start-up order: config -> hardware -> runtime -> models -> plugins.
//! Shutdown is the reverse. Nothing in the audio path allocates: frames
//! are preallocated, moved by pointer through lock-free rings, and
//! short-lived scratch comes from a bump arena.
//!
//! Reloading the config is deliberately conservative: the model registry
//! and the runtime borrow the config's name/path strings, so a reload
//! that changes the runtime shape (mode, sample rate, channels, or the
//! model list) returns error.ConfigReloadRequiresRestart instead of
//! dangling pointers. Backend and flag-only changes reload live.

const std = @import("std");
const hardware = @import("hardware.zig");
const memory = @import("memory.zig");
const config = @import("config.zig");
const audiocpp = @import("audiocpp.zig");
const runtime = @import("runtime.zig");
const models = @import("models.zig");
const plugin = @import("plugin.zig");

pub const default_config_path = "config/sando.toml";
pub const default_frame_pool_size = 64;
pub const default_ring_capacity = 64;
pub const default_arena_bytes = 1 << 20; // 1 MiB of per-frame scratch

pub const Engine = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    cfg: config.Config,
    cpu: hardware.CpuInfo,
    backends: []hardware.Backend,
    selected_backend: hardware.Backend,
    rt: runtime.Runtime,
    registry: models.ModelRegistry,
    plugins: plugin.PluginManager,
    pool: memory.FramePool,
    /// Bounded wait/notify queues (Fix 7): producers wait while
    /// full and consumers wait while empty, instead of spinning
    /// on the bare SPSC ring or dropping frames silently. The
    /// live-audio work pushes/pops frames here with tryPush/tryPop
    /// (never block the capture thread) or push/pop (block).
    input_ring: memory.BoundedQueue(*memory.Frame),
    output_ring: memory.BoundedQueue(*memory.Frame),
    arena: memory.AudioArena,
    running: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    /// Serializes runtime access (Fix 2): model loads and session
    /// creation touch Runtime.models, which is not thread-safe.
    /// Lock order: this mutex is taken before the registry's own
    /// mutex (loadModel locks rt_mu, then registry methods lock
    /// theirs); never the other way round.
    rt_mu: std.Io.Mutex = .init,
    /// Name of the model that most recently failed to load, if any.
    /// Written only under rt_mu; read only from single-threaded
    /// callers (CLI, tests) — the server never reads it.
    last_error_model: ?[]const u8 = null,

    /// `cfg` is moved into the engine — the caller must not use it after.
    pub fn init(alloc: std.mem.Allocator, io: std.Io, cfg: config.Config) !Engine {
        var owned_cfg = cfg;
        errdefer owned_cfg.deinit();

        const cpu = hardware.detectCpu(alloc, io) catch hardware.CpuInfo{
            .model_name = try alloc.dupe(u8, "unknown"),
            .vendor = try alloc.dupe(u8, "unknown"),
            .cores = std.Thread.getCpuCount() catch 1,
            .flags = &.{},
        };
        errdefer {
            alloc.free(cpu.model_name);
            alloc.free(cpu.vendor);
            for (cpu.flags) |f| alloc.free(f);
            alloc.free(cpu.flags);
        }

        const backends = try hardware.detectBackends(alloc, io);
        errdefer alloc.free(backends);
        const selected = try hardware.selectBackend(backends, owned_cfg.backend);

        var rt = try runtime.Runtime.init(alloc, io);
        errdefer rt.deinit();

        var registry = models.ModelRegistry.init(alloc, io, 16, 4 << 30);
        errdefer registry.deinit();

        var plugins = plugin.PluginManager.init(alloc);
        errdefer plugins.deinit();

        const frame_len = owned_cfg.sample_rate / 100; // 10 ms frames
        var pool = try memory.FramePool.init(alloc, default_frame_pool_size, frame_len);
        errdefer pool.deinit(alloc);

        var input_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, default_ring_capacity);
        errdefer input_ring.deinit(alloc);
        var output_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, default_ring_capacity);
        errdefer output_ring.deinit(alloc);

        var arena = try memory.AudioArena.init(alloc, default_arena_bytes);
        errdefer arena.deinit(alloc);

        return .{
            .alloc = alloc,
            .io = io,
            .cfg = owned_cfg,
            .cpu = cpu,
            .backends = backends,
            .selected_backend = selected,
            .rt = rt,
            .registry = registry,
            .plugins = plugins,
            .pool = pool,
            .input_ring = input_ring,
            .output_ring = output_ring,
            .arena = arena,
        };
    }

    pub fn deinit(self: *Engine) void {
        self.arena.deinit(self.alloc);
        self.output_ring.deinit(self.alloc);
        self.input_ring.deinit(self.alloc);
        self.pool.deinit(self.alloc);
        self.plugins.deinit();
        self.registry.deinit();
        self.rt.deinit();
        self.alloc.free(self.backends);
        self.alloc.free(self.cpu.model_name);
        self.alloc.free(self.cpu.vendor);
        for (self.cpu.flags) |f| self.alloc.free(f);
        self.alloc.free(self.cpu.flags);
        self.cfg.deinit();
        self.* = undefined;
    }

    pub fn isLinked(self: *const Engine) bool {
        return self.rt.isLinked();
    }

    pub fn frameLen(self: *const Engine) usize {
        return self.pool.frame_len;
    }

    /// Borrow one preallocated frame from the pool (null when the
    /// pool is exhausted — never allocates). Return it with
    /// returnFrame when done.
    pub fn borrowFrame(self: *Engine) ?*memory.Frame {
        return self.pool.acquire();
    }

    /// Return a borrowed frame to the pool.
    pub fn returnFrame(self: *Engine, frame: *memory.Frame) void {
        self.pool.release(frame);
    }

    /// Discard every frame queued in the output ring, returning
    /// each to the pool (Feature 4: an interrupt stops the speaker
    /// at once — queued TTS audio must not play after it). Returns
    /// the number of frames discarded. The playback thread pops
    /// with tryPop, so a frame already in flight is out of the ring
    /// and is unaffected; the next pop sees an empty ring.
    pub fn discardOutput(self: *Engine) usize {
        var n: usize = 0;
        while (self.output_ring.tryPop()) |frame| {
            self.returnFrame(frame);
            n += 1;
        }
        return n;
    }

    /// Reclaim all per-frame scratch at once (bump arena reset).
    pub fn resetScratch(self: *Engine) void {
        self.arena.reset();
    }

    /// Allocator over the per-frame scratch arena (zero heap
    /// allocation; see memory.AudioArena.allocator).
    pub fn scratchAllocator(self: *Engine) std.mem.Allocator {
        return self.arena.allocator();
    }

    /// Register every model in the config and load its weights through
    /// the runtime. Stops at the first failure and records the model
    /// name in `last_error_model`. No weights are ever downloaded.
    pub fn loadConfigModels(self: *Engine) !void {
        self.rt_mu.lockUncancelable(self.io);
        defer self.rt_mu.unlock(self.io);
        for (self.cfg.models) |m| {
            self.loadModelLocked(m.name, m.kind, m.file) catch |err| {
                self.last_error_model = m.name;
                return err;
            };
        }
    }

    /// Load only the config models of one kind. A missing model of
    /// another kind never blocks the run: `run --task asr` works when
    /// the TTS model file is absent. Failures in the requested kind
    /// still fail and record `last_error_model`.
    pub fn loadModelsOfKind(self: *Engine, kind: config.ModelKind) !void {
        self.rt_mu.lockUncancelable(self.io);
        defer self.rt_mu.unlock(self.io);
        for (self.cfg.models) |m| {
            if (m.kind != kind) continue;
            self.loadModelLocked(m.name, m.kind, m.file) catch |err| {
                self.last_error_model = m.name;
                return err;
            };
        }
    }

    /// Load only the models a task needs (asr → stt, tts → tts,
    /// vad → vad). See loadModelsOfKind.
    pub fn loadModelsForTask(self: *Engine, task: runtime.TaskKind) !void {
        const kind: config.ModelKind = switch (task) {
            .asr => .stt,
            .tts => .tts,
            .vad => .vad,
        };
        return self.loadModelsOfKind(kind);
    }

    /// Register one model and load its weights. `config_id`/`weight_id`
    /// are optional audio.cpp model-spec identifiers.
    ///
    /// Reuse: when the model is already loaded under this name, from
    /// the same file, and still present in the runtime, the weights
    /// are NOT re-read — only last-used is refreshed. Without this,
    /// every TTS request re-loaded the 1.9 GB GGUF (fetchPut +
    /// deinit of the old model) on top of creating a new session.
    pub fn loadModel(
        self: *Engine,
        name: []const u8,
        kind: config.ModelKind,
        path: []const u8,
    ) !void {
        self.rt_mu.lockUncancelable(self.io);
        defer self.rt_mu.unlock(self.io);
        return self.loadModelLocked(name, kind, path);
    }

    /// loadModel with rt_mu already held (Fix 2).
    fn loadModelLocked(
        self: *Engine,
        name: []const u8,
        kind: config.ModelKind,
        path: []const u8,
    ) !void {
        const size = models.fileSize(self.io, path) catch 0;
        const rec = try self.registry.register(name, kind, path, size);
        if (rec.loaded and std.mem.eql(u8, rec.path, path) and self.rt.model(name) != null) {
            try self.registry.touch(self.io, name);
            return;
        }
        // config_id/weight_id are NUL-terminated only for the load
        // call; freed immediately afterwards (block-scoped defer).
        const entry = self.cfg.findModel(name);
        {
            var config_id_z: ?[:0]const u8 = null;
            var weight_id_z: ?[:0]const u8 = null;
            if (entry) |e| {
                if (e.config_id) |id| config_id_z = try dupeZTemp(self.alloc, id);
                if (e.weight_id) |id| weight_id_z = try dupeZTemp(self.alloc, id);
            }
            defer if (config_id_z) |z| self.alloc.free(z);
            defer if (weight_id_z) |z| self.alloc.free(z);
            try self.rt.loadModel(name, path, .{
                .config_id = if (config_id_z) |z| z.ptr else null,
                .weight_id = if (weight_id_z) |z| z.ptr else null,
            });
        }
        try self.registry.markLoaded(name, true);
        try self.registry.touch(self.io, name);
    }

    /// Create a session for a loaded model. Threads come from the
    /// inference budget (Fix 2): live sessions split
    /// min(cpu cores, 8) fairly, so N concurrent sessions do not
    /// each take min(cores, 8) threads and oversubscribe the CPU.
    /// Floor of 1 thread per session. The backend is the engine's
    /// selected backend.
    pub fn createSession(
        self: *Engine,
        model_name: []const u8,
        task: runtime.TaskKind,
        mode: runtime.StreamMode,
    ) !runtime.Session {
        const alive = self.rt.sessionsAlive();
        const budget: i32 = @intCast(@min(@max(1, self.cpu.cores), 8));
        const share = @divTrunc(budget, @as(i32, @intCast(alive + 1)));
        const threads: i32 = @max(1, share);
        self.rt_mu.lockUncancelable(self.io);
        defer self.rt_mu.unlock(self.io);
        return self.rt.createSession(
            model_name,
            task,
            mode,
            self.selected_backend.kind.name(),
            0,
            threads,
        );
    }

    /// Reload a freshly parsed config. Only backend and flag-only
    /// changes apply live; anything that changes the runtime shape
    /// (mode, sample rate, channels, model list) requires a restart.
    pub fn reloadConfig(self: *Engine, new_cfg: config.Config) !void {
        var new_owned = new_cfg;
        errdefer new_owned.deinit();

        const shape_changed =
            new_owned.mode != self.cfg.mode or
            new_owned.sample_rate != self.cfg.sample_rate or
            new_owned.channels != self.cfg.channels or
            !sameModelList(self.cfg.models, new_owned.models);
        if (shape_changed) return error.ConfigReloadRequiresRestart;

        const selected = try hardware.selectBackend(self.backends, new_owned.backend);
        self.selected_backend = selected;

        const old = self.cfg;
        self.cfg = new_owned;
        self.last_error_model = null;
        var old_mut = old;
        old_mut.deinit();

        // Refresh registry sizes from the new config (records are
        // self-owned, so the swap cannot dangle them).
        for (self.cfg.models) |m| {
            const size = models.fileSize(self.io, m.file) catch 0;
            _ = try self.registry.register(m.name, m.kind, m.file, size);
        }
    }

    /// Whether `new_cfg` may replace the running config (see reloadConfig).
    pub fn canReload(self: *const Engine, new_cfg: *const config.Config) bool {
        return new_cfg.mode == self.cfg.mode and
            new_cfg.sample_rate == self.cfg.sample_rate and
            new_cfg.channels == self.cfg.channels and
            sameModelList(self.cfg.models, new_cfg.models);
    }
};

fn sameModelList(a: []const config.ModelEntry, b: []const config.ModelEntry) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (!std.mem.eql(u8, x.name, y.name)) return false;
        if (x.kind != y.kind) return false;
        if (!std.mem.eql(u8, x.file, y.file)) return false;
    }
    return true;
}

/// Temporary NUL-terminated copy for the C ABI. The caller frees it
/// after the call that needs it.
fn dupeZTemp(alloc: std.mem.Allocator, s: []const u8) ![:0]const u8 {
    const buf = try alloc.allocSentinel(u8, s.len, 0);
    @memcpy(buf[0..s.len], s);
    return buf[0..s.len :0];
}

test "engine init from the example config" {
    const alloc = std.testing.allocator;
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
        \\file = "models/qwen3-tts-0.6b-q8_0.gguf"
        \\voice = "liberian-voice-01"
        \\streaming = true
        \\language = "en"
        \\
    );
    var engine = try Engine.init(alloc, std.testing.io, cfg);
    defer engine.deinit();
    try std.testing.expect(engine.selected_backend.available);
    try std.testing.expectEqual(@as(usize, 240), engine.frameLen());
    try std.testing.expectEqual(@as(usize, default_frame_pool_size), engine.pool.capacity());
    try std.testing.expect(engine.input_ring.len() == 0);
    // Model files do not exist in the repo — loading fails honestly and
    // names the model.
    try std.testing.expectError(error.LoadFailed, engine.loadConfigModels());
    try std.testing.expectEqualStrings("qwen3-tts-0.6b", engine.last_error_model.?);
}

/// Pipeline test context: the producer and consumer threads share
/// one Engine. The test thread itself is the third leg (the
/// downlink I/O thread): it pops the output ring and releases each
/// frame to the pool.
const PipelineCtx = struct {
    eng: *Engine,
    frames: usize,
};

fn pipelineProducer(ctx: *PipelineCtx) void {
    const eng = ctx.eng;
    var i: usize = 0;
    while (i < ctx.frames) : (i += 1) {
        // The pool holds 64 frames; the consumer and the test
        // thread release them steadily, so this spin is short.
        // It cannot block: a capture thread must never wait on a
        // full pool, and this producer is a test stand-in for one.
        var frame: ?*memory.Frame = null;
        while (frame == null) {
            frame = eng.pool.acquire();
            if (frame == null) std.Io.sleep(eng.io, .fromMilliseconds(1), .awake) catch {};
        }
        const f = frame.?;
        f.len = eng.frameLen();
        f.seq = i;
        eng.input_ring.push(f) catch unreachable;
    }
}

fn pipelineConsumer(ctx: *PipelineCtx) void {
    const eng = ctx.eng;
    var i: usize = 0;
    while (i < ctx.frames) : (i += 1) {
        const f = eng.input_ring.pop() orelse unreachable;
        eng.output_ring.push(f) catch unreachable;
    }
}

test "pipeline: 1000 frames through pool, rings, and back across two threads" {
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
        \\file = "models/qwen3-tts-0.6b-q8_0.gguf"
        \\voice = "liberian-voice-01"
        \\streaming = true
        \\language = "en"
        \\
    );
    var eng = try Engine.init(alloc, io, cfg);
    defer eng.deinit();
    try std.testing.expectEqual(@as(usize, default_frame_pool_size), eng.pool.available());
    var ctx = PipelineCtx{ .eng = &eng, .frames = 1000 };
    const producer = try std.Thread.spawn(.{}, pipelineProducer, .{&ctx});
    const consumer = try std.Thread.spawn(.{}, pipelineConsumer, .{&ctx});
    // Downlink leg: pop the output ring in order and release each
    // frame to the pool, exactly as the playback thread does.
    var i: usize = 0;
    while (i < ctx.frames) : (i += 1) {
        const f = eng.output_ring.pop() orelse unreachable;
        try std.testing.expectEqual(@as(u64, i), f.seq);
        eng.pool.release(f);
    }
    producer.join();
    consumer.join();
    // Zero leaked frames: the pool is back to full capacity and
    // both rings are empty. The hot path takes no allocator, so
    // nothing in the 1,000-frame flow can allocate — the pool and
    // rings are the only storage, both preallocated at init.
    try std.testing.expectEqual(@as(usize, default_frame_pool_size), eng.pool.available());
    try std.testing.expectEqual(@as(usize, 0), eng.input_ring.len());
    try std.testing.expectEqual(@as(usize, 0), eng.output_ring.len());
}

test "reload accepts flag-only changes, refuses shape changes" {
    const alloc = std.testing.allocator;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\
    );
    var engine = try Engine.init(alloc, std.testing.io, cfg);
    defer engine.deinit();

    var same = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "cpu"
        \\webgpu = true
        \\
    );
    try std.testing.expect(engine.canReload(&same));
    try engine.reloadConfig(same);
    try std.testing.expectEqualStrings("cpu", engine.selected_backend.kind.name());

    var changed = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 48000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\
    );
    try std.testing.expect(!engine.canReload(&changed));
    try std.testing.expectError(error.ConfigReloadRequiresRestart, engine.reloadConfig(changed));
}

test "loadModel reuses an already-loaded model instead of reloading it" {
    const alloc = std.testing.allocator;
    const path = "models/moonshine-streaming-small-q8_0.gguf";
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
        \\
    );
    var engine = try Engine.init(alloc, std.testing.io, cfg);
    defer engine.deinit();
    if (!audiocpp.has_link) {
        try std.testing.expectError(error.AudioCppNotLinked, engine.loadModel("moonshine-small", .stt, path));
        return;
    }
    // A checkout without downloaded models cannot exercise reuse.
    _ = models.fileSize(std.testing.io, path) catch return error.SkipZigTest;
    try engine.loadModel("moonshine-small", .stt, path);
    try std.testing.expectEqual(@as(u64, 1), engine.rt.loads);
    try std.testing.expect(engine.registry.lookup("moonshine-small").?.loaded);
    const used_before = engine.registry.lookup("moonshine-small").?.last_used_ms;
    // Second load of the same file: no second runtime load, only a
    // last-used refresh.
    try engine.loadModel("moonshine-small", .stt, path);
    try std.testing.expectEqual(@as(u64, 1), engine.rt.loads);
    try std.testing.expect(engine.rt.model("moonshine-small") != null);
    try std.testing.expect(engine.registry.lookup("moonshine-small").?.last_used_ms >= used_before);
}

test "createSession splits the inference thread budget across live sessions" {
    const alloc = std.testing.allocator;
    const path = "models/moonshine-streaming-small-q8_0.gguf";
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
        \\
    );
    var engine = try Engine.init(alloc, std.testing.io, cfg);
    defer engine.deinit();
    if (!audiocpp.has_link) return error.SkipZigTest;
    _ = models.fileSize(std.testing.io, path) catch return error.SkipZigTest;
    try engine.loadModel("moonshine-small", .stt, path);
    // First session gets the whole budget.
    var s1 = try engine.createSession("moonshine-small", .asr, .offline);
    defer s1.deinit(alloc);
    try std.testing.expectEqual(@as(i32, @intCast(@min(engine.cpu.cores, 8))), s1.threads);
    try std.testing.expectEqual(@as(usize, 1), engine.rt.sessionsAlive());
    // A second live session gets a smaller fair share. No defer
    // here: it is deinit'd explicitly below to prove release.
    var s2 = try engine.createSession("moonshine-small", .asr, .offline);
    try std.testing.expect(s2.threads < s1.threads);
    try std.testing.expect(s2.threads >= 1);
    try std.testing.expectEqual(@as(usize, 2), engine.rt.sessionsAlive());
    // Releasing a session frees its share for the next one: with
    // s1 still live, a new session gets the same share s2 had.
    const s2_threads = s2.threads;
    s2.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 1), engine.rt.sessionsAlive());
    var s3 = try engine.createSession("moonshine-small", .asr, .offline);
    defer s3.deinit(alloc);
    try std.testing.expectEqual(s2_threads, s3.threads);
}

test "lazy loading: asr run succeeds when the tts model file is missing" {
    const alloc = std.testing.allocator;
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
        \\[[models]]
        \\name = "moonshine-small"
        \\kind = "stt"
        \\file = "models/does-not-exist-stt.gguf"
        \\
    );
    var engine = try Engine.init(alloc, std.testing.io, cfg);
    defer engine.deinit();
    // No stt model file exists, so loading the asr kind fails — but on
    // the STT model, never on the (also missing) TTS model. The point:
    // the TTS entry is never attempted.
    if (audiocpp.has_link) {
        try std.testing.expectError(error.LoadFailed, engine.loadModelsForTask(.asr));
    } else {
        try std.testing.expectError(error.AudioCppNotLinked, engine.loadModelsForTask(.asr));
    }
    try std.testing.expectEqualStrings("moonshine-small", engine.last_error_model.?);

    // And with a config that has ONLY a tts model, an asr run loads
    // nothing and succeeds — the missing TTS file never blocks it.
    const cfg2 = try config.parse(alloc,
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
        \\
    );
    var engine2 = try Engine.init(alloc, std.testing.io, cfg2);
    defer engine2.deinit();
    try engine2.loadModelsForTask(.asr);
    try std.testing.expect(engine2.last_error_model == null);
}

test "engine frame borrow/return and scratch reset" {
    const alloc = std.testing.allocator;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\
    );
    var engine = try Engine.init(alloc, std.testing.io, cfg);
    defer engine.deinit();
    try std.testing.expectEqual(@as(usize, default_frame_pool_size), engine.pool.available());
    const f = engine.borrowFrame().?;
    try std.testing.expectEqual(@as(usize, default_frame_pool_size - 1), engine.pool.available());
    engine.returnFrame(f);
    try std.testing.expectEqual(@as(usize, default_frame_pool_size), engine.pool.available());
    const scratch = engine.scratchAllocator();
    _ = try scratch.alloc(u8, 128);
    try std.testing.expect(engine.arena.usedBytes() > 0);
    engine.resetScratch();
    try std.testing.expectEqual(@as(usize, 0), engine.arena.usedBytes());
}

test "discardOutput returns queued output frames to the pool" {
    const alloc = std.testing.allocator;
    const cfg = try config.parse(alloc,
        \\[runtime]
        \\mode = "realtime"
        \\sample_rate = 24000
        \\channels = 1
        \\[hardware]
        \\backend = "auto"
        \\
    );
    var eng = try Engine.init(alloc, std.testing.io, cfg);
    defer eng.deinit();
    const full = eng.pool.available();
    // Queue 5 frames in the output ring (as the live path would).
    for (0..5) |_| {
        const f = eng.borrowFrame().?;
        try std.testing.expect(eng.output_ring.tryPush(f));
    }
    try std.testing.expectEqual(@as(usize, 5), eng.output_ring.len());
    try std.testing.expectEqual(full - 5, eng.pool.available());
    // Interrupt: discard the queued audio, frames back in the pool.
    const discarded = eng.discardOutput();
    try std.testing.expectEqual(@as(usize, 5), discarded);
    try std.testing.expectEqual(@as(usize, 0), eng.output_ring.len());
    try std.testing.expectEqual(full, eng.pool.available());
    // Discarding an empty ring is a no-op.
    try std.testing.expectEqual(@as(usize, 0), eng.discardOutput());
}
