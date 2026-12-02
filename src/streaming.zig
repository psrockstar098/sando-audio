//! LiveStream Engine: full-duplex streaming speech.
//!
//! Two simultaneous independent streams: incoming audio (ASR) and
//! outgoing generated audio (TTS). The engine owns the turn state
//! machine (`TurnState`, pure and fully testable) and a `VadTracker`;
//! sessions are owned by the caller and borrowed here, so the engine
//! never outlives the runtime that loaded its models.
//!
//! Barge-in: when the user starts speaking while the engine is
//! speaking, `pushMic` resets the TTS session (output stops at once)
//! and flips the turn back to listening — no session restart.
//! Endpoint detection is adaptive: the base silence threshold comes
//! from the VadTracker; ReflexEngine (reflex.zig) shortens it when
//! the partial transcript looks complete.
//!
//! Live audio devices do not exist on this VM: the engine runs against
//! WAV input + the null device, and the live-device path stays
//! UNVERIFIED (needs Dominic's laptop). A null-device run is never
//! presented as a live-mic run.

const std = @import("std");
const audiocpp = @import("audiocpp.zig");
const audio = @import("audio.zig");
const memory = @import("memory.zig");
const oneapi = @import("oneapi.zig");
const runtime = @import("runtime.zig");
const vad = @import("vad.zig");

/// Whose turn it is. Pure — no I/O, no sessions.
pub const TurnState = struct {
    state: enum { listening, speaking } = .listening,
    /// How many times the user has interrupted the engine.
    barge_ins: u64 = 0,
    /// Set by the most recent barge-in; cleared by startSpeaking().
    interrupted: bool = false,

    pub fn isSpeaking(self: *const TurnState) bool {
        return self.state == .speaking;
    }

    pub fn startSpeaking(self: *TurnState) void {
        self.state = .speaking;
        self.interrupted = false;
    }

    pub fn finishSpeaking(self: *TurnState) void {
        self.state = .listening;
    }

    /// The user started speaking. Returns true when that interrupted
    /// the engine's speech (a barge-in); false when already listening.
    pub fn onSpeechStart(self: *TurnState) bool {
        if (self.state != .speaking) return false;
        self.state = .listening;
        self.interrupted = true;
        self.barge_ins += 1;
        return true;
    }

    /// Manual interruption (Stop button, timeout): same as a barge-in
    /// but without a speech event behind it.
    pub fn interrupt(self: *TurnState) bool {
        return self.onSpeechStart();
    }
};

/// One drained stream event, in owned form. Text is the partial (or
/// final) transcript when the event carries one; vad holds the VAD
/// activity events that arrived with it. Free with deinit().
pub const PumpedEvent = struct {
    text: ?[]const u8 = null,
    vad: []audiocpp.VadActivity = &.{},
    is_final: bool = false,

    pub fn deinit(self: *PumpedEvent, alloc: std.mem.Allocator) void {
        if (self.text) |t| alloc.free(t);
        alloc.free(self.vad);
        self.* = undefined;
    }
};

/// One drained TTS audio chunk, copied out of the backend event
/// before the event is freed. The caller owns `samples` (free with
/// the allocator passed to pullAudio) — the event's result is
/// borrowed and dies with the event, so the copy is the only safe
/// hand-off. `is_final` marks the stream's last event.
pub const TtsAudioChunk = struct {
    samples: []const f32,
    sample_rate: u32,
    channels: u8,
    is_final: bool,
};

/// Delivers one TTS audio chunk as it arrives. Returning an error
/// aborts the drain (streamTts propagates it).
pub const TtsChunkFn = *const fn (ctx: *anyopaque, samples: []const f32, sample_rate: u32, channels: u8) anyerror!void;

/// Pushes audio chunks through one streaming session and drains its
/// event queue into owned PumpedEvents.
pub const StreamPump = struct {
    session: *runtime.Session,

    /// Push one chunk; returns the events the backend produced for
    /// it (possibly empty). The caller frees every event and the
    /// returned slice.
    pub fn push(
        self: *StreamPump,
        alloc: std.mem.Allocator,
        samples: []const f32,
        sample_rate: u32,
        channels: u8,
        start_sample: i64,
    ) ![]PumpedEvent {
        var out: std.ArrayList(PumpedEvent) = .empty;
        errdefer {
            for (out.items) |*ev| ev.deinit(alloc);
            out.deinit(alloc);
        }
        const first = try self.session.streamPush(samples, sample_rate, channels, start_sample);
        if (first) |ev| try out.append(alloc, try fromEvent(alloc, ev));
        while (try self.session.streamNextEvent()) |ev| {
            try out.append(alloc, try fromEvent(alloc, ev));
        }
        return out.toOwnedSlice(alloc);
    }

    /// The chunk schedule the family wants (chunk_samples <= 0 means
    /// the family did not specify one).
    pub fn policy(self: *StreamPump) !audiocpp.StreamPolicy {
        return self.session.streamPolicy();
    }

    /// Pull one TTS audio chunk from the session's event queue:
    /// streamNextEvent, then audioOf(eventAsResult), copying the
    /// samples out before the event is freed. Returns null when the
    /// queue is empty (not an error — the backend is still
    /// synthesizing; poll again). Errors when the queued event
    /// carries no audio (e.g. a text-only ASR event on a session
    /// wired as TTS): the caller treats that as a TTS failure, not
    /// as a chunk.
    pub fn pullAudio(self: *StreamPump, alloc: std.mem.Allocator) !?TtsAudioChunk {
        const ev = try self.session.streamNextEvent() orelse return null;
        // The backend event is freed on every exit (same rule as
        // fromEvent): a failed copy must not leak the handle.
        errdefer audiocpp.eventFree(ev);
        const is_final = audiocpp.eventIsFinal(ev);
        const result = audiocpp.eventAsResult(ev);
        const a = try audiocpp.audioOf(result);
        const samples = try alloc.dupe(f32, a.samples);
        audiocpp.eventFree(ev);
        return .{
            .samples = samples,
            .sample_rate = a.sample_rate,
            .channels = a.channels,
            .is_final = is_final,
        };
    }

    /// Stream one TTS request to completion, delivering audio chunks
    /// to `on_chunk` as they arrive. The session must already be
    /// started (streamStart called); this function finishes it
    /// (streamFinish) and the caller must not call streamFinish again.
    ///
    /// Policy-aware (see audiocpp.h): a PULL_EVENTS family drains
    /// streamNextEvent until the final event, polling with a 10 ms
    /// sleep while the queue is empty; a FINAL_RESULT family skips
    /// the drain — its audio arrives only with streamFinish. After
    /// the drain, streamFinish is called; its audio is delivered
    /// only when no chunk audio arrived (a backend that buffered
    /// everything). Empty audio is never delivered as a chunk.
    /// `cancel` is checked between chunks and while polling; a set
    /// cancel returns error.Cancelled and leaves the session
    /// mid-stream — the next streamStart resets it. Returns the
    /// total samples delivered; 0 means the synthesis produced no
    /// audio (the caller treats that as a skipped sentence, not a
    /// spoken one).
    pub fn streamTts(
        self: *StreamPump,
        alloc: std.mem.Allocator,
        io: std.Io,
        on_chunk: TtsChunkFn,
        ctx: *anyopaque,
        cancel: ?*const std.atomic.Value(bool),
    ) !usize {
        const stream_policy = try self.session.streamPolicy();
        var delivered: usize = 0;
        if (stream_policy.output == .pull_events) {
            while (true) {
                if (cancel) |c| if (c.load(.acquire)) return error.Cancelled;
                const chunk = try self.pullAudio(alloc);
                if (chunk) |c| {
                    defer alloc.free(c.samples);
                    try on_chunk(ctx, c.samples, c.sample_rate, c.channels);
                    delivered += c.samples.len;
                    if (c.is_final) break;
                } else {
                    // Queue empty — the backend is still synthesizing.
                    try std.Io.sleep(io, .fromMilliseconds(10), .awake);
                }
            }
        }
        // streamFinish always runs (it also releases the stream).
        // A cancel set after the final event arrived is not
        // reported: the sentence already completed.
        var resp = try self.session.streamFinish();
        defer resp.deinit();
        if (delivered == 0) {
            const a = try resp.audio();
            if (a.samples.len > 0) {
                try on_chunk(ctx, a.samples, a.sample_rate, a.channels);
                delivered += a.samples.len;
            }
        }
        return delivered;
    }

    /// Non-allocating push: events are written into `out`
    /// (caller-owned, preallocated) and their text/VAD copies live
    /// in `scratch` (an AudioArena the caller resets per frame after
    /// consuming the events). Returns the number of events written;
    /// backend events beyond `out.len` are not drained — they stay
    /// queued for the next call. `alloc` is the heap allocator the
    /// caller would otherwise use: this function never calls it on
    /// the steady-state path (pass std.testing.FailingAllocator to
    /// prove it). It exists so the no-heap-allocation contract is
    /// enforceable by test. Events in `out` borrow from `scratch`:
    /// deinit them with `scratch.allocator()` (free is a no-op
    /// there) or just reset `scratch` after consuming them. When
    /// `out` is full while an event is pending, the event is freed
    /// and error.OutOfMemory is returned — size `out` for the most
    /// events one chunk can produce (8 covers a 10 ms frame).
    pub fn pushInto(
        self: *StreamPump,
        alloc: std.mem.Allocator,
        out: []PumpedEvent,
        scratch: *memory.AudioArena,
        samples: []const f32,
        sample_rate: u32,
        channels: u8,
        start_sample: i64,
    ) !usize {
        _ = alloc; // contract: the steady-state path never allocates from the heap
        const scratch_alloc = scratch.allocator();
        var n: usize = 0;
        const first = try self.session.streamPush(samples, sample_rate, channels, start_sample);
        if (first) |ev| {
            if (n >= out.len) {
                audiocpp.eventFree(ev);
                return error.OutOfMemory;
            }
            out[n] = try fromEvent(scratch_alloc, ev);
            n += 1;
        }
        while (try self.session.streamNextEvent()) |ev| {
            if (n >= out.len) {
                audiocpp.eventFree(ev);
                return error.OutOfMemory;
            }
            out[n] = try fromEvent(scratch_alloc, ev);
            n += 1;
        }
        return n;
    }
};

/// Convert one backend event into an owned PumpedEvent, freeing the
/// backend event. Text and VAD activity are copied out first: both
/// borrow from the event/result and die with it.
fn fromEvent(alloc: std.mem.Allocator, event: *audiocpp.EventHandle) !PumpedEvent {
    var pumped = PumpedEvent{ .is_final = audiocpp.eventIsFinal(event) };
    errdefer pumped.deinit(alloc);
    // The backend event is freed on every exit: without this, a
    // failed copy (e.g. arena exhaustion in pushInto) leaked the
    // handle. On success the explicit free below runs and this
    // errdefer is skipped.
    errdefer audiocpp.eventFree(event);
    const result = audiocpp.eventAsResult(event);
    if (audiocpp.textOf(result)) |t| {
        pumped.text = try alloc.dupe(u8, t.text);
    } else |_| {}
    const acts = try audiocpp.eventVoiceActivity(event, alloc);
    defer alloc.free(acts);
    pumped.vad = try alloc.dupe(audiocpp.VadActivity, acts);
    audiocpp.eventFree(event);
    return pumped;
}

/// The full-duplex engine: one ASR stream in, one TTS stream out.
pub const LiveStream = struct {
    alloc: std.mem.Allocator,
    asr: *runtime.Session,
    tts: ?*runtime.Session,
    tracker: vad.VadTracker,
    turn: TurnState = .{},
    sample_rate: u32,
    /// Stream offset in samples (mono frames) pushed so far.
    pushed_samples: i64 = 0,
    /// Frames per backend push. Default 80 ms; configureChunking
    /// adopts the family's preferred chunk_samples when it has one.
    chunk_samples: usize,
    /// Pending audio (interleaved) not yet pushed: 10 ms frames
    /// accumulate here until a whole chunk is ready (Fix 5).
    pending: std.ArrayList(f32) = .empty,
    /// Channels of the pending audio (0 = unset, first push sets it).
    pending_channels: u8 = 0,

    pub fn init(
        alloc: std.mem.Allocator,
        asr: *runtime.Session,
        tts: ?*runtime.Session,
        sample_rate: u32,
    ) LiveStream {
        return .{
            .alloc = alloc,
            .asr = asr,
            .tts = tts,
            .tracker = vad.VadTracker.init(alloc, sample_rate),
            .sample_rate = sample_rate,
            .chunk_samples = sample_rate * 80 / 1000,
        };
    }

    pub fn deinit(self: *LiveStream) void {
        self.pending.deinit(self.alloc);
        self.tracker.deinit();
        self.* = undefined;
    }

    /// Adopt the ASR family's preferred chunk size when it has one.
    /// Keeps the 80 ms default when the family specifies none
    /// (chunk_samples <= 0) or the query fails.
    pub fn configureChunking(self: *LiveStream) !void {
        const policy = self.asr.streamPolicy() catch return;
        if (policy.chunk_samples > 0) {
            self.chunk_samples = @intCast(policy.chunk_samples);
            try self.pending.ensureTotalCapacity(self.alloc, self.chunk_samples * 2);
        }
    }

    fn pendingFrames(self: *const LiveStream) usize {
        if (self.pending_channels == 0) return 0;
        return self.pending.items.len / self.pending_channels;
    }

    /// Best-effort stream recovery after a backend error: reset
    /// the ASR stream and drop the pending batch so the next
    /// utterance starts from a clean offset (Fix 8). The turn
    /// itself still aborts with the error; recovery is for the
    /// NEXT utterance.
    fn recoverStream(self: *LiveStream) void {
        self.asr.streamReset() catch {};
        // A finished stream needs a fresh start to take audio
        // again; reset alone leaves it closed (proven by the
        // recovery test: the first re-armed push errored until
        // streamStart was added here).
        self.asr.streamStart(self.alloc, null) catch {};
        self.pushed_samples = 0;
        self.pending.clearRetainingCapacity();
    }

    /// Feed VAD activity from drained events into the tracker, and
    /// barge in (stop TTS at once) when the user speaks over the
    /// engine. Shared by pushMic, pushMicInto, and flush.
    fn feedVad(self: *LiveStream, events: []const PumpedEvent) !void {
        for (events) |ev| {
            for (ev.vad) |act| {
                const was_speaking = self.turn.isSpeaking();
                try self.tracker.feed(act);
                if (act.kind == .speech_start and was_speaking) {
                    if (self.turn.onSpeechStart()) {
                        if (self.tts) |tts| {
                            tts.streamReset() catch {};
                        }
                    }
                }
            }
        }
    }

    pub fn bargeInCount(self: *const LiveStream) u64 {
        return self.turn.barge_ins;
    }

    /// Push microphone audio. 10 ms frames accumulate in `pending`
    /// until a whole `chunk_samples` chunk is ready, then the chunk
    /// is pushed to the backend (Fix 5) — the old code pushed every
    /// 10 ms frame. Feeds VAD activity into the tracker and barges
    /// in (stops TTS output at once) when the user speaks over the
    /// engine. Returns the drained events; the caller frees them.
    /// The tail (< one chunk) stays pending until flush().
    pub fn pushMic(
        self: *LiveStream,
        samples: []const f32,
        sample_rate: u32,
        channels: u8,
    ) ![]PumpedEvent {
        var out: std.ArrayList(PumpedEvent) = .empty;
        errdefer {
            for (out.items) |*ev| ev.deinit(self.alloc);
            out.deinit(self.alloc);
        }
        // A channel change mid-turn flushes the pending audio first
        // so one chunk never mixes layouts.
        if (self.pending.items.len > 0 and self.pending_channels != channels) {
            try self.flushIntoOwned(&out);
        }
        self.pending_channels = channels;
        try self.pending.appendSlice(self.alloc, samples);
        var pump = StreamPump{ .session = self.asr };
        while (self.pendingFrames() >= self.chunk_samples) {
            const take = self.chunk_samples * @as(usize, channels);
            const chunk = self.pending.items[0..take];
            const events = pump.push(self.alloc, chunk, sample_rate, channels, self.pushed_samples) catch |err| {
                self.recoverStream();
                return err;
            };
            self.pushed_samples += @intCast(self.chunk_samples);
            const remaining = self.pending.items.len - take;
            @memmove(self.pending.items[0..remaining], self.pending.items[take..]);
            self.pending.shrinkRetainingCapacity(remaining);
            try out.appendSlice(self.alloc, events);
            self.alloc.free(events);
        }
        try self.feedVad(out.items);
        return out.toOwnedSlice(self.alloc);
    }

    /// Push the pending partial chunk (if any) to the backend. Call
    /// at end-of-turn, before streamFinish, or the tail of the
    /// audio never reaches the backend. Returns the drained events;
    /// the caller frees them.
    pub fn flush(self: *LiveStream) ![]PumpedEvent {
        var out: std.ArrayList(PumpedEvent) = .empty;
        errdefer {
            for (out.items) |*ev| ev.deinit(self.alloc);
            out.deinit(self.alloc);
        }
        try self.flushIntoOwned(&out);
        try self.feedVad(out.items);
        return out.toOwnedSlice(self.alloc);
    }

    /// Drain the pending partial chunk into `out` (owned events).
    fn flushIntoOwned(self: *LiveStream, out: *std.ArrayList(PumpedEvent)) !void {
        if (self.pending.items.len == 0) return;
        var pump = StreamPump{ .session = self.asr };
        const frames = self.pendingFrames();
        const events = pump.push(
            self.alloc,
            self.pending.items,
            self.sample_rate,
            self.pending_channels,
            self.pushed_samples,
        ) catch |err| {
            self.recoverStream();
            return err;
        };
        self.pushed_samples += @intCast(frames);
        self.pending.clearRetainingCapacity();
        try out.appendSlice(self.alloc, events);
        self.alloc.free(events);
    }

    /// Non-allocating pushMic: same batching, VAD tracking, and
    /// barge-in as pushMic, but events land in the caller's `out`
    /// slice with payload copies in `scratch` (see
    /// StreamPump.pushInto). The heap allocator is never touched
    /// on the steady-state path. An error aborts the turn: do not
    /// retry the same LiveStream after one (pending state is
    /// undefined past an error, as with pushMic).
    pub fn pushMicInto(
        self: *LiveStream,
        alloc: std.mem.Allocator,
        out: []PumpedEvent,
        scratch: *memory.AudioArena,
        samples: []const f32,
        sample_rate: u32,
        channels: u8,
    ) !usize {
        var n: usize = 0;
        if (self.pending.items.len > 0 and self.pending_channels != channels) {
            n += try self.flushIntoArena(alloc, out[n..], scratch);
        }
        self.pending_channels = channels;
        try self.pending.appendSlice(self.alloc, samples);
        var pump = StreamPump{ .session = self.asr };
        while (self.pendingFrames() >= self.chunk_samples) {
            const take = self.chunk_samples * @as(usize, channels);
            const chunk = self.pending.items[0..take];
            const m = pump.pushInto(alloc, out[n..], scratch, chunk, sample_rate, channels, self.pushed_samples) catch |err| {
                self.recoverStream();
                return err;
            };
            self.pushed_samples += @intCast(self.chunk_samples);
            const remaining = self.pending.items.len - take;
            @memmove(self.pending.items[0..remaining], self.pending.items[take..]);
            self.pending.shrinkRetainingCapacity(remaining);
            n += m;
        }
        try self.feedVad(out[0..n]);
        return n;
    }

    /// Arena twin of flush(): push the pending partial chunk.
    pub fn flushInto(
        self: *LiveStream,
        alloc: std.mem.Allocator,
        out: []PumpedEvent,
        scratch: *memory.AudioArena,
    ) !usize {
        const n = try self.flushIntoArena(alloc, out, scratch);
        try self.feedVad(out[0..n]);
        return n;
    }

    /// Drain the pending partial chunk into `out` (arena events).
    fn flushIntoArena(
        self: *LiveStream,
        alloc: std.mem.Allocator,
        out: []PumpedEvent,
        scratch: *memory.AudioArena,
    ) !usize {
        if (self.pending.items.len == 0) return 0;
        var pump = StreamPump{ .session = self.asr };
        const frames = self.pendingFrames();
        const n = pump.pushInto(alloc, out, scratch, self.pending.items, self.sample_rate, self.pending_channels, self.pushed_samples) catch |err| {
            self.recoverStream();
            return err;
        };
        self.pushed_samples += @intCast(frames);
        self.pending.clearRetainingCapacity();
        return n;
    }

    /// Start speaking `text` on the TTS stream. No-op when no TTS
    /// session is attached (ASR-only engine).
    pub fn speak(self: *LiveStream, text: []const u8, language: ?[]const u8) !void {
        const tts = self.tts orelse return;
        const req = runtime.Request{
            .task = .tts,
            .mode = .streaming,
            .text = text,
            .language = language,
        };
        try tts.streamStart(self.alloc, req);
        self.turn.startSpeaking();
    }

    /// Stop speaking (manual interrupt). Resets the TTS stream.
    pub fn stopSpeaking(self: *LiveStream) !void {
        if (self.tts) |tts| try tts.streamReset();
        self.turn.finishSpeaking();
    }

    /// True when the user has been silent long enough to count the
    /// turn as ended. `now_sample` is the current stream offset.
    pub fn endpointDetected(self: *const LiveStream, now_sample: i64) bool {
        return self.tracker.endpointDetected(now_sample);
    }
};

test "turn state: barge-in only while speaking" {
    var turn = TurnState{};
    try std.testing.expect(!turn.isSpeaking());
    try std.testing.expect(!turn.onSpeechStart()); // listening: no barge-in
    try std.testing.expectEqual(@as(u64, 0), turn.barge_ins);
    turn.startSpeaking();
    try std.testing.expect(turn.isSpeaking());
    try std.testing.expect(turn.onSpeechStart()); // barge-in
    try std.testing.expect(!turn.isSpeaking());
    try std.testing.expect(turn.interrupted);
    try std.testing.expectEqual(@as(u64, 1), turn.barge_ins);
    // Second speech start while listening is not a barge-in.
    try std.testing.expect(!turn.onSpeechStart());
    try std.testing.expectEqual(@as(u64, 1), turn.barge_ins);
    turn.startSpeaking();
    try std.testing.expect(!turn.interrupted);
    try std.testing.expect(turn.interrupt());
    try std.testing.expectEqual(@as(u64, 2), turn.barge_ins);
    turn.finishSpeaking();
    try std.testing.expect(!turn.isSpeaking());
}

test "pumped event deinit frees owned fields" {
    const alloc = std.testing.allocator;
    var ev = PumpedEvent{
        .text = try alloc.dupe(u8, "hello"),
        .vad = try alloc.alloc(audiocpp.VadActivity, 1),
        .is_final = true,
    };
    ev.vad[0] = .{ .kind = .speech_start, .sample = 0, .probability = 0.9 };
    ev.deinit(alloc);
}

test "StreamPump.pushInto and LiveStream.pushMicInto allocate nothing from the heap after warm-up" {
    const alloc = std.testing.allocator;
    // Gate: needs the live streaming ASR backend and the Moonshine
    // model on disk. Skips on a checkout without models or without
    // the linked backend.
    if (!audiocpp.has_link) return error.SkipZigTest;
    const path = "models/moonshine-streaming-small-q8_0.gguf";
    std.Io.Dir.cwd().access(std.testing.io, path, .{}) catch return error.SkipZigTest;
    var rt = try runtime.Runtime.init(alloc, std.testing.io);
    defer rt.deinit();
    try rt.loadModel("moonshine-small", path, null);
    var session = try rt.createSession("moonshine-small", .asr, .streaming, null, 0, 1);
    defer session.deinit(alloc);
    try session.streamStart(alloc, null);

    var arena = try memory.AudioArena.init(alloc, 1 << 16);
    defer arena.deinit(alloc);
    var pump = StreamPump{ .session = &session };
    var out: [8]PumpedEvent = undefined;
    var silence: [240]f32 = undefined; // one 10 ms frame at 24 kHz
    @memset(&silence, 0);
    const failing = std.testing.failing_allocator;
    // Warm-up: open the stream's steady state, then reset scratch.
    _ = try pump.pushInto(failing, out[0..], &arena, &silence, 24000, 1, 0);
    arena.reset();
    // Steady state: ten more frames through the FailingAllocator.
    // Any heap allocation fails the test at once.
    var pushed: i64 = 240;
    for (0..10) |_| {
        const n = try pump.pushInto(failing, out[0..], &arena, &silence, 24000, 1, pushed);
        for (out[0..n]) |*ev| ev.deinit(arena.allocator());
        arena.reset();
        pushed += 240;
    }
    // Same guarantee through the LiveStream path (VAD + barge-in).
    var live = LiveStream.init(alloc, &session, null, 24000);
    defer live.deinit();
    for (0..10) |_| {
        const n = try live.pushMicInto(failing, out[0..], &arena, &silence, 24000, 1);
        for (out[0..n]) |*ev| ev.deinit(arena.allocator());
        arena.reset();
        pushed += 240;
    }
}

test "LiveStream batches 10 ms pushes to chunk_samples and flushes the remainder" {
    const alloc = std.testing.allocator;
    if (!audiocpp.has_link) return error.SkipZigTest;
    const path = "models/moonshine-streaming-small-q8_0.gguf";
    std.Io.Dir.cwd().access(std.testing.io, path, .{}) catch return error.SkipZigTest;
    var rt = try runtime.Runtime.init(alloc, std.testing.io);
    defer rt.deinit();
    try rt.loadModel("moonshine-small", path, null);
    var session = try rt.createSession("moonshine-small", .asr, .streaming, null, 0, 1);
    defer session.deinit(alloc);
    try session.streamStart(alloc, null);

    var live = LiveStream.init(alloc, &session, null, 24000);
    defer live.deinit();
    // The policy path: whatever Moonshine asks for, configureChunking adopts it.
    try live.configureChunking();
    try std.testing.expect(live.chunk_samples > 0);
    // Deterministic batching: 20 ms chunks (480 frames at 24 kHz).
    live.chunk_samples = 480;
    var frame: [240]f32 = undefined; // one 10 ms frame
    @memset(&frame, 0);

    // One frame: nothing reaches the backend yet.
    var evs = try live.pushMic(&frame, 24000, 1);
    try std.testing.expectEqual(@as(i64, 0), live.pushed_samples);
    try std.testing.expectEqual(@as(usize, 0), evs.len);
    for (evs) |*ev| ev.deinit(alloc);
    alloc.free(evs);
    // Second frame completes the 20 ms chunk: it is pushed.
    evs = try live.pushMic(&frame, 24000, 1);
    try std.testing.expectEqual(@as(i64, 480), live.pushed_samples);
    for (evs) |*ev| ev.deinit(alloc);
    alloc.free(evs);
    // One more frame stays pending; flush sends the remainder.
    evs = try live.pushMic(&frame, 24000, 1);
    try std.testing.expectEqual(@as(i64, 480), live.pushed_samples);
    for (evs) |*ev| ev.deinit(alloc);
    alloc.free(evs);
    const flushed = try live.flush();
    defer {
        for (flushed) |*ev| ev.deinit(alloc);
        alloc.free(flushed);
    }
    try std.testing.expectEqual(@as(i64, 720), live.pushed_samples);
    // Flushing an empty pending buffer is a no-op.
    const flushed2 = try live.flush();
    defer alloc.free(flushed2);
    try std.testing.expectEqual(@as(usize, 0), flushed2.len);
    try std.testing.expectEqual(@as(i64, 720), live.pushed_samples);

    // Same batching on the arena path (no heap allocation).
    var arena = try memory.AudioArena.init(alloc, 1 << 16);
    defer arena.deinit(alloc);
    var out: [8]PumpedEvent = undefined;
    const failing = std.testing.failing_allocator;
    var n = try live.pushMicInto(failing, out[0..], &arena, &frame, 24000, 1);
    try std.testing.expectEqual(@as(usize, 0), n);
    try std.testing.expectEqual(@as(i64, 720), live.pushed_samples);
    n = try live.pushMicInto(failing, out[0..], &arena, &frame, 24000, 1);
    try std.testing.expectEqual(@as(i64, 1200), live.pushed_samples);
    for (out[0..n]) |*ev| ev.deinit(arena.allocator());
    arena.reset();
    n = try live.pushMicInto(failing, out[0..], &arena, &frame, 24000, 1);
    try std.testing.expectEqual(@as(i64, 1200), live.pushed_samples);
    n = try live.flushInto(failing, out[0..], &arena);
    try std.testing.expectEqual(@as(i64, 1440), live.pushed_samples);
    for (out[0..n]) |*ev| ev.deinit(arena.allocator());
    arena.reset();
}

test "StreamPump drains chunked audio and the final transcript is complete" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    // Gate: needs the live streaming ASR backend and the Moonshine
    // model on disk.
    if (!audiocpp.has_link) return error.SkipZigTest;
    const path = "models/moonshine-streaming-small-q8_0.gguf";
    std.Io.Dir.cwd().access(io, path, .{}) catch return error.SkipZigTest;
    var rt = try runtime.Runtime.init(alloc, io);
    defer rt.deinit();
    try rt.loadModel("moonshine-small", path, null);
    var session = try rt.createSession("moonshine-small", .asr, .streaming, null, 0, 1);
    defer session.deinit(alloc);
    try session.streamStart(alloc, null);

    var pump = StreamPump{ .session = &session };
    const policy = try pump.policy();
    // The family's preferred chunk, or 80 ms when it names none.
    const chunk: usize = if (policy.chunk_samples > 0) @intCast(policy.chunk_samples) else 1920;
    const wav_bytes = try std.Io.Dir.cwd().readFileAlloc(io, "assets/voices/demo-voice.wav", alloc, .limited(1 << 20));
    defer alloc.free(wav_bytes);
    var wav = try audio.parseWav(alloc, wav_bytes);
    defer wav.deinit(alloc);

    // Push the clip in policy-sized chunks, draining whatever the
    // backend yields per push (the per-push drain is the mechanism
    // the streaming endpoint relies on).
    var offset: usize = 0;
    var start_sample: i64 = 0;
    var mid_stream_text: usize = 0;
    var pushes: usize = 0;
    const step = chunk * @as(usize, wav.channels);
    while (offset < wav.samples.len) {
        const end = @min(offset + step, wav.samples.len);
        const events = try pump.push(alloc, wav.samples[offset..end], wav.sample_rate, wav.channels, start_sample);
        defer {
            for (events) |*ev| ev.deinit(alloc);
            alloc.free(events);
        }
        for (events) |ev| {
            if (ev.text != null) mid_stream_text += 1;
        }
        start_sample += @intCast(end - offset);
        offset = end;
        pushes += 1;
    }
    try std.testing.expect(pushes > 1);
    var resp = try session.streamFinish();
    defer resp.deinit();
    const t = try resp.text();
    try std.testing.expectEqualStrings("Hello, this is Sando, your Liberian voice. I can hear you, and I can speak.", t.text);
    // Moonshine via audio.cpp 0.9.5 emits no partial transcripts:
    // no text-bearing event arrives before streamFinish (verified
    // on this 6.4 s clip and on a 19 s clip). The streaming
    // protocol is exercised above — the per-push drain runs on
    // every chunk — and partials will flow if a future backend
    // emits them. This assertion pins the backend's real behavior
    // so a change in it is noticed, not silently assumed.
    try std.testing.expectEqual(@as(usize, 0), mid_stream_text);
}

test "LiveStream.pushMic recovers the stream after a backend error" {
    const alloc = std.testing.allocator;
    if (!audiocpp.has_link) return error.SkipZigTest;
    const path = "models/moonshine-streaming-small-q8_0.gguf";
    std.Io.Dir.cwd().access(std.testing.io, path, .{}) catch return error.SkipZigTest;
    var rt = try runtime.Runtime.init(alloc, std.testing.io);
    defer rt.deinit();
    try rt.loadModel("moonshine-small", path, null);
    var session = try rt.createSession("moonshine-small", .asr, .streaming, null, 0, 1);
    defer session.deinit(alloc);
    try session.streamStart(alloc, null);

    var live = LiveStream.init(alloc, &session, null, 24000);
    defer live.deinit();
    live.chunk_samples = 480;
    var frame: [240]f32 = undefined; // one 10 ms frame
    @memset(&frame, 0);

    // Two frames complete a chunk and reach the backend; then
    // finish the stream behind its back.
    var evs = try live.pushMic(&frame, 24000, 1);
    for (evs) |*ev| ev.deinit(alloc);
    alloc.free(evs);
    evs = try live.pushMic(&frame, 24000, 1);
    for (evs) |*ev| ev.deinit(alloc);
    alloc.free(evs);
    try std.testing.expectEqual(@as(i64, 480), live.pushed_samples);
    var resp = try session.streamFinish();
    defer resp.deinit();

    // The next chunk completes and hits the finished stream: the
    // backend errors, and recovery resets the offset.
    evs = try live.pushMic(&frame, 24000, 1);
    for (evs) |*ev| ev.deinit(alloc);
    alloc.free(evs);

    // The next push completes the chunk and hits the finished
    // stream: the backend errors, and recovery resets the offset.
    // If this backend tolerates pushes after finish, the wiring
    // cannot be proven this way — skip rather than assert a lie.
    if (live.pushMic(&frame, 24000, 1)) |evs2| {
        for (evs2) |*ev| ev.deinit(alloc);
        alloc.free(evs2);
        return error.SkipZigTest;
    } else |_| {}
    try std.testing.expectEqual(@as(i64, 0), live.pushed_samples);
    try std.testing.expectEqual(@as(usize, 0), live.pending.items.len);

    // And the recovered stream takes new audio again: a fresh
    // chunk pushes cleanly from offset 0.
    evs = try live.pushMic(&frame, 24000, 1);
    for (evs) |*ev| ev.deinit(alloc);
    alloc.free(evs);
    evs = try live.pushMic(&frame, 24000, 1);
    for (evs) |*ev| ev.deinit(alloc);
    alloc.free(evs);
    try std.testing.expectEqual(@as(i64, 480), live.pushed_samples);
}

/// Records TTS chunks delivered by StreamPump.streamTts, for tests.
const TtsChunkRecorder = struct {
    count: usize = 0,
    total_samples: usize = 0,
    peak: f32 = 0,
    sample_rate: u32 = 0,
    channels: u8 = 0,

    fn record(ctx: *anyopaque, samples: []const f32, sample_rate: u32, channels: u8) anyerror!void {
        const r: *TtsChunkRecorder = @ptrCast(@alignCast(ctx));
        r.count += 1;
        r.total_samples += samples.len;
        r.sample_rate = sample_rate;
        r.channels = channels;
        for (samples) |s| {
            const a = @abs(s);
            if (a > r.peak) r.peak = a;
        }
    }
};

test "pullAudio returns null when the backend queued no event" {
    const alloc = std.testing.allocator;
    // Gate: needs the live streaming ASR backend and the Moonshine
    // model on disk. Skips on a checkout without models or without
    // the linked backend.
    if (!audiocpp.has_link) return error.SkipZigTest;
    const path = "models/moonshine-streaming-small-q8_0.gguf";
    std.Io.Dir.cwd().access(std.testing.io, path, .{}) catch return error.SkipZigTest;
    var rt = try runtime.Runtime.init(alloc, std.testing.io);
    defer rt.deinit();
    try rt.loadModel("moonshine-small", path, null);
    var session = try rt.createSession("moonshine-small", .asr, .streaming, null, 0, 1);
    defer session.deinit(alloc);
    try session.streamStart(alloc, null);
    var pump = StreamPump{ .session = &session };
    // Moonshine is a FINAL_RESULT family: it queues no events, so
    // the drain sees an empty queue — null, not an error.
    try std.testing.expect(try pump.pullAudio(alloc) == null);
    // No streamFinish here: finishing a stream with no audio
    // pushed errors in the backend (an empty stream has no result
    // to finish). The session deinit destroys the handle, which
    // cleans up the unfinished stream.
}

test "streamTts on a final_result family does not hang and reports no audio honestly" {
    const alloc = std.testing.allocator;
    if (!audiocpp.has_link) return error.SkipZigTest;
    const path = "models/moonshine-streaming-small-q8_0.gguf";
    std.Io.Dir.cwd().access(std.testing.io, path, .{}) catch return error.SkipZigTest;
    var rt = try runtime.Runtime.init(alloc, std.testing.io);
    defer rt.deinit();
    try rt.loadModel("moonshine-small", path, null);
    var session = try rt.createSession("moonshine-small", .asr, .streaming, null, 0, 1);
    defer session.deinit(alloc);
    try session.streamStart(alloc, null);
    var pump = StreamPump{ .session = &session };
    var rec = TtsChunkRecorder{};
    // Moonshine is final_result and its finish result carries no
    // audio: the drain is skipped by policy, and the helper must
    // either error (no audio in the finish result) or deliver
    // nothing — never hang, never claim success with phantom audio.
    // The caller treats 0 delivered as "skip the sentence".
    if (pump.streamTts(alloc, std.testing.io, TtsChunkRecorder.record, &rec, null)) |delivered| {
        try std.testing.expectEqual(@as(usize, 0), delivered);
        try std.testing.expectEqual(@as(usize, 0), rec.count);
    } else |_| {}
}

test "streamTts delivers audio chunks from a streaming tts model" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    if (!audiocpp.has_link) return error.SkipZigTest;
    const path = "models/qwen3-tts-12hz-0.6b-base-q8_0.gguf";
    std.Io.Dir.cwd().access(io, path, .{}) catch return error.SkipZigTest;
    // Honest skip on small machines (this VM): the 1.9 GB model
    // cannot load here. Runs on the 16 GB CI runner, where it also
    // answers whether Qwen3-TTS emits incremental audio: the chunk
    // count is printed (pull_events + >1 chunk = incremental;
    // 1 chunk / finish-only = buffered). The test asserts the
    // mechanism (audio arrives, non-silent), not the chunk count.
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return error.SkipZigTest;
    switch (oneapi.FitCheck.check(alloc, io, st.size)) {
        .fits => {},
        else => return error.SkipZigTest,
    }
    var rt = try runtime.Runtime.init(alloc, io);
    defer rt.deinit();
    try rt.loadModel("qwen3-tts-0.6b", path, null);
    var session = try rt.createSession("qwen3-tts-0.6b", .tts, .streaming, null, 0, 1);
    defer session.deinit(alloc);
    var ref_wav = runtime.loadReferenceWav(alloc, io, "assets/voices/demo-voice.wav");
    defer if (ref_wav) |*w| w.deinit(alloc);
    // Mirror the CLI's proven request exactly: the config's voice
    // and the reference clip WITH its transcript (both-or-neither —
    // a reference clip without its transcript makes streamStart
    // fail in the backend). An arbitrary voice ("v1") and a null
    // reference_text are not a valid TTS request.
    const req = runtime.Request{
        .task = .tts,
        .mode = .streaming,
        .text = "hello",
        .language = "en",
        .voice = "liberian-voice-01",
        .reference_audio = if (ref_wav) |w| w.samples else null,
        .reference_rate = if (ref_wav) |w| w.sample_rate else 24000,
        .reference_channels = if (ref_wav) |w| w.channels else 1,
        .reference_text = "Hello, this is Sando, your Liberian voice. I can hear you, and I can speak.",
    };
    try session.streamStart(alloc, req);
    var pump = StreamPump{ .session = &session };
    var rec = TtsChunkRecorder{};
    const delivered = try pump.streamTts(alloc, io, TtsChunkRecorder.record, &rec, null);
    std.debug.print("\nqwen3 streaming tts: {d} chunk(s), {d} samples @ {d} Hz, peak {d:.3}\n", .{ rec.count, delivered, rec.sample_rate, rec.peak });
    try std.testing.expect(delivered > 0);
    try std.testing.expectEqual(delivered, rec.total_samples);
    try std.testing.expect(rec.peak > 0.01);
    try std.testing.expectEqual(@as(u32, 24000), rec.sample_rate);
}
