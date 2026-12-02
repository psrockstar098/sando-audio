//! Live microphone input + speaker output: raw ALSA C bindings
//! behind a Zig wrapper (the audio.cpp pattern), no framework, no
//! daemon beyond what Ubuntu 24.04 already ships. Capture reads
//! 10 ms frames from the default mic into the engine's input ring;
//! playback pops 10 ms frames from the output ring to the default
//! speaker. Both run on their own threads and never block the
//! audio path: the capture thread uses tryPush (a full ring drops
//! the frame and counts it), the playback thread uses tryPop (an
//! empty ring plays silence for that frame). A null device
//! (silence in, discard out) stands in where no hardware exists,
//! so the pipeline is testable on machines with no audio at all.
//!
//! Ownership: frames are borrowed from the engine's FramePool.
//! The capture thread acquires a frame, fills it, and pushes it
//! into the input ring; the consumer pops it, copies the samples
//! it needs, and releases it back to the pool. The TTS path does
//! the same into the output ring; the playback thread pops,
//! writes, and releases. A frame is never freed, only released.

const std = @import("std");
const build_options = @import("build_options");
const memory = @import("memory.zig");

/// True when the ALSA backend compiled in (headers present).
pub const has_alsa: bool = build_options.has_alsa;

/// Engine sample rate for live audio: 24 kHz mono, 10 ms frames.
pub const sample_rate: u32 = 24000;
pub const frame_len: usize = 240;
pub const channels: u8 = 1;

/// What the device layer found on this machine.
pub const DeviceKind = enum { alsa, null_device };

/// s16 [-32768, 32767] to f32 [-1, 1).
pub fn s16ToF32(s: i16) f32 {
    return @as(f32, @floatFromInt(s)) / 32768.0;
}

/// f32 to s16, clamped.
pub fn f32ToS16(f: f32) i16 {
    const clamped = @min(1.0, @max(-1.0, f));
    return @intFromFloat(clamped * 32767.0);
}

/// Take channel 0 of interleaved stereo s16 into f32 mono. A mono
/// mic through a stereo device carries the same signal on both
/// channels; channel 0 is the signal.
pub fn monoFromStereo(interleaved: []const i16, out: []f32) void {
    const n = @min(out.len, interleaved.len / 2);
    for (0..n) |i| out[i] = s16ToF32(interleaved[i * 2]);
}

/// ALSA C entry points (the audiocpp.zig pattern: hand-declared
/// externs, compiled only when the library is linked — no header
/// translation, no new dependency).
const PcmHandle = opaque {};
const C = if (has_alsa) struct {
    extern "c" fn snd_pcm_open(pcm: **PcmHandle, name: [*:0]const u8, stream: c_int, mode: c_int) c_int;
    extern "c" fn snd_pcm_close(pcm: *PcmHandle) c_int;
    extern "c" fn snd_pcm_set_params(pcm: *PcmHandle, format: c_int, access: c_int, channels: c_uint, rate: c_uint, soft_resample: c_int, latency: c_uint) c_int;
    extern "c" fn snd_pcm_readi(pcm: *PcmHandle, buffer: *anyopaque, size: c_ulong) c_long;
    extern "c" fn snd_pcm_writei(pcm: *PcmHandle, buffer: *const anyopaque, size: c_ulong) c_long;
    extern "c" fn snd_pcm_recover(pcm: *PcmHandle, err: c_int, silent: c_int) c_int;
    extern "c" fn snd_pcm_drain(pcm: *PcmHandle) c_int;
    extern "c" fn snd_pcm_drop(pcm: *PcmHandle) c_int;
} else struct {};

/// ALSA stream directions (from pcm.h).
const stream_playback: c_int = 0;
const stream_capture: c_int = 1;
/// SND_PCM_FORMAT_S16_LE = 2, SND_PCM_ACCESS_RW_INTERLEAVED = 3.
const format_s16_le: c_int = 2;
const access_rw_interleaved: c_int = 3;
/// Target device buffer latency in milliseconds: 50 ms (5 periods
/// of 10 ms). Small enough for the 50–100 ms transport budget,
/// large enough not to xrun on a loaded laptop.
pub const target_latency_ms: u32 = 50;

/// Target device buffer latency in microseconds (see above).
const target_latency_us: c_uint = target_latency_ms * 1000;

pub const AlsaError = error{
    DeviceBusy,
    NoDevice,
    UnsupportedFormat,
    Xrun,
    IoError,
};

/// One ALSA PCM direction on the default device ("default" routes
/// through the plug plugin, which resamples to the hardware rate,
/// so the engine's 24 kHz mono always works — on real hardware
/// and on the PulseAudio virtual rig alike).
pub const AlsaPcm = struct {
    handle: *PcmHandle,
    capture: bool,

    /// Open the default device for one direction, configured for
    /// S16_LE mono 24 kHz. Fails honestly when there is no device.
    pub fn open(capture: bool) AlsaError!AlsaPcm {
        if (comptime !has_alsa) return error.NoDevice;
        var handle: *PcmHandle = undefined;
        const rc = C.snd_pcm_open(&handle, "default", if (capture) stream_capture else stream_playback, 0);
        if (rc != 0) return mapErrno(rc);
        errdefer _ = C.snd_pcm_close(handle);
        const rc2 = C.snd_pcm_set_params(handle, format_s16_le, access_rw_interleaved, channels, sample_rate, 1, target_latency_us);
        if (rc2 != 0) return mapErrno(rc2);
        return .{ .handle = handle, .capture = capture };
    }

    /// Read up to out.len frames (10 ms = 240). Returns 0 when an
    /// xrun was recovered (that audio is lost, counted by the
    /// caller). Never blocks longer than one period.
    pub fn readFrames(self: *AlsaPcm, out: []i16) AlsaError!usize {
        if (comptime !has_alsa) return error.NoDevice;
        const rc = C.snd_pcm_readi(self.handle, out.ptr, @intCast(out.len));
        if (rc >= 0) return @intCast(rc);
        // Negative return: -errno. EPIPE (overrun) and ESTRPIPE
        // (suspended) are recovered in place by ALSA itself.
        const err = -rc;
        if (err == 32 or err == 86) {
            if (C.snd_pcm_recover(self.handle, @intCast(rc), 0) < 0) return error.Xrun;
            return 0;
        }
        return error.IoError;
    }

    /// Write frames. A recovered xrun retries once; a short write
    /// drops the unwritten tail (a glitch, not a stall).
    pub fn writeFrames(self: *AlsaPcm, samples: []const i16) AlsaError!usize {
        if (comptime !has_alsa) return error.NoDevice;
        var rc = C.snd_pcm_writei(self.handle, samples.ptr, @intCast(samples.len));
        if (rc < 0) {
            const err = -rc;
            if (err == 32 or err == 86) {
                if (C.snd_pcm_recover(self.handle, @intCast(rc), 0) < 0) return error.Xrun;
                rc = C.snd_pcm_writei(self.handle, samples.ptr, @intCast(samples.len));
                if (rc < 0) return error.Xrun;
            } else {
                return error.IoError;
            }
        }
        return @intCast(rc);
    }

    /// Close the handle (drains playback first so the last audio
    /// finishes, drops capture).
    pub fn close(self: *AlsaPcm) void {
        if (comptime !has_alsa) return;
        if (self.capture) {
            _ = C.snd_pcm_drop(self.handle);
        } else {
            _ = C.snd_pcm_drain(self.handle);
        }
        _ = C.snd_pcm_close(self.handle);
    }

    /// Probe: can the default device open in both directions?
    /// Opens and closes immediately; harmless to call often.
    pub fn available() bool {
        if (comptime !has_alsa) return false;
        var cap = AlsaPcm.open(true) catch return false;
        cap.close();
        var play = AlsaPcm.open(false) catch return false;
        play.close();
        return true;
    }

    /// Map a negative ALSA return (an errno) to the error set.
    fn mapErrno(rc: c_int) AlsaError {
        return switch (-rc) {
            16 => error.DeviceBusy, // EBUSY: another process owns it
            2, 19 => error.NoDevice, // ENOENT, ENODEV: no such device
            22 => error.UnsupportedFormat, // EINVAL: cannot do 24 kHz mono
            else => error.IoError,
        };
    }
};

/// What the device layer found on this machine, probed once.
/// Null when the backend did not compile in or no device opens.
pub fn probe() DeviceKind {
    if (AlsaPcm.available()) return .alsa;
    return .null_device;
}

/// The live audio thread pair: capture fills the input ring, the
/// output ring feeds playback. Owns no frames and no audio data —
/// it only moves borrowed pool frames between the rings and the
/// devices.
pub const LiveAudio = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    kind: DeviceKind,
    input_ring: *memory.BoundedQueue(*memory.Frame),
    output_ring: *memory.BoundedQueue(*memory.Frame),
    pool: *memory.FramePool,
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    capture_thread: ?std.Thread = null,
    playback_thread: ?std.Thread = null,
    frames_captured: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    frames_played: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Frames dropped at capture because the pool was empty or
    /// the input ring was full (backpressure, never a block).
    frames_dropped: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    xruns: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Jitter watermark for playback (Feature 6): the output ring
    /// must hold this many frames before the playback thread
    /// starts (or resumes after an underrun). Default 3 frames =
    /// 30 ms at 10 ms/frame — inside the plan's 20–40 ms window.
    /// Set before startPlayback; 0 means 1 (no added latency).
    jitter_watermark_frames: usize = 3,

    pub fn init(
        alloc: std.mem.Allocator,
        io: std.Io,
        input_ring: *memory.BoundedQueue(*memory.Frame),
        output_ring: *memory.BoundedQueue(*memory.Frame),
        pool: *memory.FramePool,
    ) LiveAudio {
        return .{
            .alloc = alloc,
            .io = io,
            .kind = probe(),
            .input_ring = input_ring,
            .output_ring = output_ring,
            .pool = pool,
        };
    }

    /// Start the capture thread (no-op when already running).
    /// A device that fails to open falls back to the null device
    /// (silence) instead of failing the start: the pipeline keeps
    /// running and the counters show it.
    pub fn startCapture(self: *LiveAudio) !void {
        if (self.capture_thread != null) return;
        self.stop.store(false, .release);
        self.capture_thread = try std.Thread.spawn(.{}, captureLoop, .{self});
    }

    /// Start the playback thread (no-op when already running).
    pub fn startPlayback(self: *LiveAudio) !void {
        if (self.playback_thread != null) return;
        self.stop.store(false, .release);
        self.playback_thread = try std.Thread.spawn(.{}, playbackLoop, .{self});
    }

    /// Stop both threads and wait for them to exit. Each loop
    /// polls the stop flag at least every 10 ms, so the join
    /// returns promptly; a device call never blocks it longer
    /// than one period.
    pub fn stopAll(self: *LiveAudio) void {
        self.stop.store(true, .release);
        if (self.capture_thread) |t| {
            t.join();
            self.capture_thread = null;
        }
        if (self.playback_thread) |t| {
            t.join();
            self.playback_thread = null;
        }
    }

    fn captureLoop(self: *LiveAudio) void {
        if (self.kind == .alsa) {
            var pcm = AlsaPcm.open(true) catch {
                // Device vanished after the probe: fall back to
                // the null device rather than dying silently.
                self.captureNullLoop();
                return;
            };
            defer pcm.close();
            var s16: [frame_len]i16 = undefined;
            var seq: u64 = 0;
            while (!self.stop.load(.acquire)) {
                const n = pcm.readFrames(&s16) catch |err| {
                    if (err == AlsaError.Xrun) {
                        _ = self.xruns.fetchAdd(1, .release);
                        continue;
                    }
                    break; // Device error: stop, do not spin.
                };
                if (n == 0) continue; // Recovered xrun: no audio.
                const frame = self.pool.acquire() orelse {
                    _ = self.frames_dropped.fetchAdd(1, .release);
                    continue;
                };
                for (s16[0..n], 0..) |s, i| frame.samples[i] = s16ToF32(s);
                frame.len = n;
                frame.seq = seq;
                seq += 1;
                if (!self.input_ring.tryPush(frame)) {
                    self.pool.release(frame);
                    _ = self.frames_dropped.fetchAdd(1, .release);
                } else {
                    _ = self.frames_captured.fetchAdd(1, .release);
                }
            }
        } else {
            self.captureNullLoop();
        }
    }

    /// Null device: silence frames at real-time pace, so the
    /// pipeline runs exactly as it would against a quiet mic.
    fn captureNullLoop(self: *LiveAudio) void {
        var seq: u64 = 0;
        while (!self.stop.load(.acquire)) {
            const frame = self.pool.acquire() orelse {
                _ = self.frames_dropped.fetchAdd(1, .release);
                std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch {};
                continue;
            };
            @memset(frame.samples, 0);
            frame.len = frame_len;
            frame.seq = seq;
            seq += 1;
            if (!self.input_ring.tryPush(frame)) {
                self.pool.release(frame);
                _ = self.frames_dropped.fetchAdd(1, .release);
            } else {
                _ = self.frames_captured.fetchAdd(1, .release);
            }
            std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch {};
        }
    }

    /// The jitter buffer is full enough to start (or resume)
    /// playback: at least `jitter_watermark_frames` queued. The
    /// ring length is an atomic read — no lock is taken.
    fn watermarkReady(self: *LiveAudio) bool {
        return self.output_ring.len() >= @max(1, self.jitter_watermark_frames);
    }

    fn playbackLoop(self: *LiveAudio) void {
        if (self.kind == .alsa) {
            var pcm = AlsaPcm.open(false) catch {
                self.playbackNullLoop();
                return;
            };
            defer pcm.close();
            var s16: [frame_len]i16 = undefined;
            var playing = false;
            while (!self.stop.load(.acquire)) {
                if (!playing) {
                    // Jitter buffer (Feature 6): do not start until
                    // the watermark is met, so bursty TTS delivery
                    // does not stutter the first frames. Silence
                    // keeps the device fed while waiting.
                    if (!self.watermarkReady()) {
                        @memset(s16[0..], 0);
                        _ = pcm.writeFrames(&s16) catch break;
                        continue;
                    }
                    playing = true;
                }
                const frame = self.output_ring.tryPop() orelse {
                    // Underrun mid-stream: re-arm the watermark.
                    playing = false;
                    @memset(s16[0..], 0);
                    _ = pcm.writeFrames(&s16) catch break;
                    continue;
                };
                defer self.pool.release(frame);
                const n = frame.len;
                for (frame.samples[0..n], 0..) |f, i| s16[i] = f32ToS16(f);
                _ = pcm.writeFrames(s16[0..n]) catch |err| {
                    if (err == AlsaError.Xrun) {
                        _ = self.xruns.fetchAdd(1, .release);
                        continue;
                    }
                    break;
                };
                _ = self.frames_played.fetchAdd(1, .release);
            }
        } else {
            self.playbackNullLoop();
        }
    }

    /// Null device: discard frames at real-time pace.
    fn playbackNullLoop(self: *LiveAudio) void {
        var playing = false;
        while (!self.stop.load(.acquire)) {
            if (!playing and !self.watermarkReady()) {
                std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch {};
                continue;
            }
            playing = true;
            const frame = self.output_ring.tryPop() orelse {
                // Underrun mid-stream: re-arm the watermark.
                playing = false;
                std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch {};
                continue;
            };
            self.pool.release(frame);
            _ = self.frames_played.fetchAdd(1, .release);
            std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch {};
        }
    }
};

/// Chunk f32 samples into pool frames and push them to a ring,
/// blocking while the ring is full (backpressure, not drops — the
/// speaker must hear every frame). Returns the number of frames
/// pushed. A frame is only acquired once the ring has room for it,
/// so a slow consumer never strands a frame in the pool. The
/// caller owns the samples; the ring owns the frames until the
/// consumer pops and releases them. Fails honestly when the pool
/// stays empty for 5 s (the consumer is dead, not slow).
pub fn pushAudioToRing(
    io: std.Io,
    pool: *memory.FramePool,
    ring: *memory.BoundedQueue(*memory.Frame),
    samples: []const f32,
) !usize {
    var pushed: usize = 0;
    var offset: usize = 0;
    var seq: u64 = 0;
    while (offset < samples.len) {
        const take = @min(frame_len, samples.len - offset);
        var frame: ?*memory.Frame = null;
        var waited: usize = 0;
        while (frame == null) {
            frame = pool.acquire();
            if (frame == null) {
                if (waited >= 500) return error.OutOfMemory;
                std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
                waited += 1;
            }
        }
        const f = frame.?;
        @memcpy(f.samples[0..take], samples[offset .. offset + take]);
        f.len = take;
        f.seq = seq;
        seq += 1;
        ring.push(f) catch |err| {
            pool.release(f);
            return err;
        };
        pushed += 1;
        offset += take;
    }
    return pushed;
}

test "s16/f32 sample conversion roundtrips" {
    try std.testing.expectEqual(@as(f32, 0.0), s16ToF32(0));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), s16ToF32(16384), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), s16ToF32(-32768), 0.001);
    try std.testing.expectEqual(@as(i16, 0), f32ToS16(0.0));
    try std.testing.expectEqual(@as(i16, 16383), f32ToS16(0.5));
    try std.testing.expectEqual(@as(i16, 32767), f32ToS16(2.0)); // clamped
    try std.testing.expectEqual(@as(i16, -32767), f32ToS16(-2.0)); // clamped
    // Roundtrip within one LSB.
    for ([_]i16{ -32768, -1000, -1, 0, 1, 1000, 32767 }) |s| {
        const back = f32ToS16(s16ToF32(s));
        try std.testing.expect(@abs(back - s) <= 1);
    }
}

test "stereo capture downmixes to mono channel 0" {
    const interleaved = [_]i16{ 1000, -1000, 2000, -2000, 3000, -3000 };
    var out: [3]f32 = undefined;
    monoFromStereo(&interleaved, &out);
    try std.testing.expectApproxEqAbs(s16ToF32(1000), out[0], 0.001);
    try std.testing.expectApproxEqAbs(s16ToF32(2000), out[1], 0.001);
    try std.testing.expectApproxEqAbs(s16ToF32(3000), out[2], 0.001);
}

test "null capture produces silence frames at real-time pace" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var pool = try memory.FramePool.init(alloc, 8, frame_len);
    defer pool.deinit(alloc);
    var in_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, 8);
    defer in_ring.deinit(alloc);
    var out_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, 8);
    defer out_ring.deinit(alloc);
    var live = LiveAudio.init(alloc, io, &in_ring, &out_ring, &pool);
    // Force the null device: this test proves the pipeline, not
    // the hardware (the ALSA test below proves the hardware).
    live.kind = .null_device;
    try live.startCapture();
    // Three 10 ms frames arrive within half a second, all silence.
    var got: usize = 0;
    var waited: usize = 0;
    while (got < 3 and waited < 200) {
        if (in_ring.tryPop()) |frame| {
            for (frame.samples[0..frame.len]) |s| try std.testing.expectEqual(@as(f32, 0.0), s);
            try std.testing.expectEqual(frame_len, frame.len);
            pool.release(frame);
            got += 1;
        } else {
            std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
            waited += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 3), got);
    try std.testing.expect(live.frames_captured.load(.acquire) >= 3);
    live.stopAll();
    // The ring drains cleanly after stop.
    try std.testing.expect(in_ring.isEmpty());
}

test "null playback discards frames from the output ring" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var pool = try memory.FramePool.init(alloc, 8, frame_len);
    defer pool.deinit(alloc);
    var in_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, 8);
    defer in_ring.deinit(alloc);
    var out_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, 8);
    defer out_ring.deinit(alloc);
    var live = LiveAudio.init(alloc, io, &in_ring, &out_ring, &pool);
    live.kind = .null_device;
    try live.startPlayback();
    // Queue three loud frames; the playback thread discards them.
    for (0..3) |_| {
        const frame = pool.acquire().?;
        @memset(frame.samples, 0.5);
        frame.len = frame_len;
        try std.testing.expect(out_ring.tryPush(frame));
    }
    var waited: usize = 0;
    while (!out_ring.isEmpty() and waited < 200) {
        std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
        waited += 1;
    }
    try std.testing.expect(out_ring.isEmpty());
    try std.testing.expectEqual(@as(u64, 3), live.frames_played.load(.acquire));
    try std.testing.expectEqual(@as(usize, 8), pool.available());
    live.stopAll();
}

test "capture drops (never blocks) when the input ring is full" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var pool = try memory.FramePool.init(alloc, 16, frame_len);
    defer pool.deinit(alloc);
    var in_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, 8);
    defer in_ring.deinit(alloc);
    var out_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, 8);
    defer out_ring.deinit(alloc);
    var live = LiveAudio.init(alloc, io, &in_ring, &out_ring, &pool);
    live.kind = .null_device;
    // Fill the ring to its cap (8 frames); the capture thread has
    // nowhere to put new ones.
    for (0..8) |_| {
        const frame = pool.acquire().?;
        frame.len = frame_len;
        try std.testing.expect(in_ring.tryPush(frame));
    }
    try live.startCapture();
    std.Io.sleep(io, .fromMilliseconds(200), .awake) catch {};
    // The capture thread dropped frames instead of blocking: it is
    // still alive (stopAll returns promptly) and drops were counted.
    try std.testing.expect(live.frames_dropped.load(.acquire) > 0);
    try std.testing.expectEqual(@as(u64, 0), live.frames_captured.load(.acquire));
    live.stopAll();
    // Drain the pre-filled frames.
    while (in_ring.tryPop()) |frame| pool.release(frame);
}

test "pushAudioToRing chunks samples into frames the playback thread drains" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var pool = try memory.FramePool.init(alloc, 8, frame_len);
    defer pool.deinit(alloc);
    var in_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, 8);
    defer in_ring.deinit(alloc);
    var out_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, 8);
    defer out_ring.deinit(alloc);
    var live = LiveAudio.init(alloc, io, &in_ring, &out_ring, &pool);
    live.kind = .null_device;
    try live.startPlayback();
    var samples: [1000]f32 = undefined;
    @memset(samples[0..], 0.25);
    const pushed = try pushAudioToRing(io, &pool, &out_ring, &samples);
    try std.testing.expectEqual(@as(usize, 5), pushed); // 4 full + 1 partial
    var waited: usize = 0;
    while (live.frames_played.load(.acquire) < 5 and waited < 200) {
        std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
        waited += 1;
    }
    try std.testing.expectEqual(@as(u64, 5), live.frames_played.load(.acquire));
    try std.testing.expectEqual(@as(usize, 8), pool.available());
    live.stopAll();
}

test "playback waits for the jitter watermark before draining" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var pool = try memory.FramePool.init(alloc, 16, frame_len);
    defer pool.deinit(alloc);
    var in_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, 16);
    defer in_ring.deinit(alloc);
    var out_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, 16);
    defer out_ring.deinit(alloc);
    var live = LiveAudio.init(alloc, io, &in_ring, &out_ring, &pool);
    live.kind = .null_device;
    // The default watermark is 3 frames (30 ms): one queued frame
    // must NOT start playback — the thread waits for the buffer
    // to fill so bursty delivery does not stutter the first frames.
    try live.startPlayback();
    // Defer the stop: if an assertion below fails, the playback
    // thread must still be joined — a leaked thread keeps using
    // this test's pool and rings after they are freed.
    defer live.stopAll();
    var one: [frame_len]f32 = undefined;
    @memset(&one, 0.25);
    _ = try pushAudioToRing(io, &pool, &out_ring, &one);
    std.Io.sleep(io, .fromMilliseconds(150), .awake) catch {};
    try std.testing.expectEqual(@as(u64, 0), live.frames_played.load(.acquire));
    // Two more frames meet the watermark: playback starts and
    // drains all three.
    var two: [2 * frame_len]f32 = undefined;
    @memset(&two, 0.25);
    _ = try pushAudioToRing(io, &pool, &out_ring, &two);
    var waited: usize = 0;
    while (live.frames_played.load(.acquire) < 3 and waited < 200) {
        std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
        waited += 1;
    }
    try std.testing.expectEqual(@as(u64, 3), live.frames_played.load(.acquire));
}

test "alsa loopback: played tone comes back through the mic" {
    // Gated: needs the ALSA backend compiled in AND a device that
    // opens. On the dev VM that is the PulseAudio virtual rig
    // (virtual_speaker -> virtual_mic); without it this skips
    // honestly, like the TTS model test.
    if (comptime !has_alsa) return error.SkipZigTest;
    if (probe() != .alsa) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var pool = try memory.FramePool.init(alloc, 64, frame_len);
    defer pool.deinit(alloc);
    var in_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, 64);
    defer in_ring.deinit(alloc);
    var out_ring = try memory.BoundedQueue(*memory.Frame).init(alloc, io, 64);
    defer out_ring.deinit(alloc);
    var live = LiveAudio.init(alloc, io, &in_ring, &out_ring, &pool);
    try std.testing.expectEqual(DeviceKind.alsa, live.kind);
    try live.startPlayback();
    try live.startCapture();
    // One second of a 440 Hz tone, queued through the same
    // helper the TTS path uses (blocking backpressure while the
    // ring is full — the sink can take a moment to wake, and the
    // test must not drop tone frames for that).
    var tone: [sample_rate]f32 = undefined;
    const step: f32 = 2.0 * std.math.pi * 440.0 / @as(f32, sample_rate);
    var phase: f32 = 0;
    for (&tone) |*s| {
        s.* = @sin(phase) * 0.5;
        phase += step;
    }
    const pushed = try pushAudioToRing(io, &pool, &out_ring, &tone);
    try std.testing.expectEqual(@as(usize, 100), pushed);
    // Wait for the speaker to play the tone (poll: the first
    // write can lag while the sink wakes from suspend).
    var waited: usize = 0;
    while (live.frames_played.load(.acquire) < 90 and waited < 600) {
        std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
        waited += 1;
    }
    // Let the tail play out and be captured.
    std.Io.sleep(io, .fromMilliseconds(500), .awake) catch {};
    live.stopAll();
    try std.testing.expect(live.frames_played.load(.acquire) >= 90);
    try std.testing.expect(live.frames_captured.load(.acquire) >= 50);
    // The captured audio is the tone, not silence.
    var peak: f32 = 0;
    var n: usize = 0;
    while (in_ring.tryPop()) |frame| {
        for (frame.samples[0..frame.len]) |s| peak = @max(peak, @abs(s));
        pool.release(frame);
        n += 1;
    }
    try std.testing.expect(n > 0);
    try std.testing.expect(peak > 0.1);
}
