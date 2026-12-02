//! High-performance memory management for the real-time audio path.
//!
//! Rules enforced here:
//!   - All buffers are preallocated at engine start. Nothing in the audio
//!     path allocates after that.
//!   - Frames move by pointer through a lock-free SPSC ring (zero-copy).
//!   - `AudioArena` is a bump allocator over a preallocated block for
//!     short-lived per-frame scratch; it is reset, never freed per item.

const std = @import("std");

/// One audio frame: 10 ms at 24 kHz = 240 samples, mono f32.
/// Frame length is fixed at pool creation time; this is the default.
pub const default_frame_len: usize = 240;

/// A spinlock for the frame pool's short critical sections (a few array
/// accesses). No `std.Thread.Mutex` in Zig 0.17 — the replacement
/// `std.Io.Mutex` needs an Io instance, which the pool API does not carry.
const SpinLock = struct {
    state: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),

    fn lock(self: *SpinLock) void {
        while (self.state.cmpxchgStrong(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(self: *SpinLock) void {
        self.state.store(0, .release);
    }
};

pub const Frame = struct {
    samples: []f32,
    /// Number of valid samples in `samples` (<= samples.len).
    len: usize = 0,
    /// Monotonic sequence number assigned by the producer.
    seq: u64 = 0,
};

/// A preallocated pool of frames. acquire() hands out a frame, release()
/// returns it. No allocation happens after init. The pool is mutex-guarded:
/// it is for setup/worker threads, not for the lock-free audio callback —
/// the callback passes already-acquired frame pointers through RingBuffer.
pub const FramePool = struct {
    frames: []Frame,
    storage: []f32,
    free_list: []usize,
    free_len: usize,
    mutex: SpinLock = .{},
    frame_len: usize,

    pub fn init(alloc: std.mem.Allocator, frame_count: usize, frame_len: usize) !FramePool {
        const storage = try alloc.alloc(f32, frame_count * frame_len);
        errdefer alloc.free(storage);
        const frames = try alloc.alloc(Frame, frame_count);
        errdefer alloc.free(frames);
        const free_list = try alloc.alloc(usize, frame_count);
        errdefer alloc.free(free_list);
        for (0..frame_count) |i| {
            frames[i] = .{ .samples = storage[i * frame_len .. (i + 1) * frame_len] };
            free_list[i] = frame_count - 1 - i;
        }
        return .{
            .frames = frames,
            .storage = storage,
            .free_list = free_list,
            .free_len = frame_count,
            .frame_len = frame_len,
        };
    }

    pub fn deinit(self: *FramePool, alloc: std.mem.Allocator) void {
        alloc.free(self.storage);
        alloc.free(self.frames);
        alloc.free(self.free_list);
        self.* = undefined;
    }

    pub fn acquire(self: *FramePool) ?*Frame {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (self.free_len == 0) return null;
        self.free_len -= 1;
        const idx = self.free_list[self.free_len];
        const frame = &self.frames[idx];
        frame.len = 0;
        return frame;
    }

    pub fn release(self: *FramePool, frame: *Frame) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        const idx = (@intFromPtr(frame) - @intFromPtr(self.frames.ptr)) / @sizeOf(Frame);
        std.debug.assert(idx < self.frames.len);
        self.free_list[self.free_len] = idx;
        self.free_len += 1;
    }

    pub fn available(self: *FramePool) usize {
        self.mutex.lock();
        defer self.mutex.unlock();
        return self.free_len;
    }

    pub fn capacity(self: *const FramePool) usize {
        return self.frames.len;
    }
};

/// Single-producer / single-consumer lock-free ring. The hot path moves
/// frame pointers, never sample data. Capacity must be a power of two.
pub fn RingBuffer(comptime T: type) type {
    return struct {
        items: []T,
        mask: usize,
        head: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        tail: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

        const Self = @This();

        pub fn init(alloc: std.mem.Allocator, cap: usize) !Self {
            std.debug.assert(cap > 0 and (cap & (cap - 1)) == 0);
            return .{
                .items = try alloc.alloc(T, cap),
                .mask = cap - 1,
            };
        }

        pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            alloc.free(self.items);
            self.* = undefined;
        }

        pub fn push(self: *Self, item: T) bool {
            const head = self.head.load(.acquire);
            const tail = self.tail.load(.acquire);
            if (head - tail >= self.items.len) return false; // full
            self.items[head & self.mask] = item;
            self.head.store(head + 1, .release);
            return true;
        }

        pub fn pop(self: *Self) ?T {
            const tail = self.tail.load(.acquire);
            const head = self.head.load(.acquire);
            if (tail == head) return null; // empty
            const item = self.items[tail & self.mask];
            self.tail.store(tail + 1, .release);
            return item;
        }

        pub fn len(self: *const Self) usize {
            return self.head.load(.acquire) -% self.tail.load(.acquire);
        }

        pub fn capacity(self: *const Self) usize {
            return self.items.len;
        }
    };
}

/// Bump allocator over a preallocated block. For short-lived per-frame
/// scratch inside the audio path. reset() reclaims everything at once;
/// individual frees do not exist by design.
pub const AudioArena = struct {
    buf: []u8,
    used: usize = 0,

    pub fn init(alloc: std.mem.Allocator, size: usize) !AudioArena {
        return .{ .buf = try alloc.alloc(u8, size) };
    }

    pub fn deinit(self: *AudioArena, alloc: std.mem.Allocator) void {
        alloc.free(self.buf);
        self.* = undefined;
    }

    pub fn allocBytes(self: *AudioArena, n: usize, alignment: u29) ?[]u8 {
        const addr = @intFromPtr(self.buf.ptr) + self.used;
        const aligned = std.mem.alignForward(usize, addr, alignment);
        const pad = aligned - addr;
        if (self.used + pad + n > self.buf.len) return null;
        self.used += pad + n;
        return self.buf[self.used - n .. self.used];
    }

    pub fn reset(self: *AudioArena) void {
        self.used = 0;
    }

    pub fn usedBytes(self: *const AudioArena) usize {
        return self.used;
    }

    pub fn capacityBytes(self: *const AudioArena) usize {
        return self.buf.len;
    }

    /// `std.mem.Allocator` over the bump block (single-threaded, like
    /// `std.heap.FixedBufferAllocator`): alloc bumps, free only
    /// reclaims the most recent allocation, reset reclaims
    /// everything. Lets alloc-taking helpers (event text/VAD copies)
    /// run on per-frame scratch with zero heap allocation.
    pub fn allocator(self: *AudioArena) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = arenaAlloc,
                .resize = arenaResize,
                .remap = arenaRemap,
                .free = arenaFree,
            },
        };
    }

    fn ownsSlice(self: *const AudioArena, slice: []u8) bool {
        const start = @intFromPtr(self.buf.ptr);
        const end = start + self.buf.len;
        const s = @intFromPtr(slice.ptr);
        return s >= start and s + slice.len <= end;
    }

    fn isLastAllocation(self: *const AudioArena, slice: []u8) bool {
        return slice.ptr + slice.len == self.buf.ptr + self.used;
    }
};

fn arenaAlloc(ctx: *anyopaque, n: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
    const self: *AudioArena = @ptrCast(@alignCast(ctx));
    _ = ra;
    const adjust = std.mem.alignPointerOffset(self.buf.ptr + self.used, alignment.toByteUnits()) orelse return null;
    const adjusted = self.used + adjust;
    const new_used = adjusted + n;
    if (new_used > self.buf.len) return null;
    self.used = new_used;
    return self.buf.ptr + adjusted;
}

fn arenaResize(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_size: usize, ra: usize) bool {
    const self: *AudioArena = @ptrCast(@alignCast(ctx));
    _ = alignment;
    _ = ra;
    std.debug.assert(self.ownsSlice(buf));
    if (!self.isLastAllocation(buf)) {
        if (new_size > buf.len) return false;
        return true;
    }
    if (new_size <= buf.len) {
        self.used -= buf.len - new_size;
        return true;
    }
    const add = new_size - buf.len;
    if (add + self.used > self.buf.len) return false;
    self.used += add;
    return true;
}

fn arenaRemap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
    return if (arenaResize(ctx, memory, alignment, new_len, ra)) memory.ptr else null;
}

fn arenaFree(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ra: usize) void {
    const self: *AudioArena = @ptrCast(@alignCast(ctx));
    _ = alignment;
    _ = ra;
    std.debug.assert(self.ownsSlice(buf));
    if (self.isLastAllocation(buf)) {
        self.used -= buf.len;
    }
}

test "frame pool acquire/release" {
    const alloc = std.testing.allocator;
    var pool = try FramePool.init(alloc, 4, default_frame_len);
    defer pool.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 4), pool.available());
    const f0 = pool.acquire().?;
    const f1 = pool.acquire().?;
    _ = f1;
    try std.testing.expectEqual(@as(usize, 2), pool.available());
    pool.release(f0);
    try std.testing.expectEqual(@as(usize, 3), pool.available());
    // Exhaustion returns null instead of allocating.
    _ = pool.acquire().?;
    _ = pool.acquire().?;
    _ = pool.acquire().?;
    try std.testing.expect(pool.acquire() == null);
}

test "ring buffer wraparound and full/empty" {
    const alloc = std.testing.allocator;
    var ring = try RingBuffer(u32).init(alloc, 4);
    defer ring.deinit(alloc);
    try std.testing.expect(ring.pop() == null);
    try std.testing.expect(ring.push(1));
    try std.testing.expect(ring.push(2));
    try std.testing.expect(ring.push(3));
    try std.testing.expect(ring.push(4));
    try std.testing.expect(!ring.push(5)); // full
    try std.testing.expectEqual(@as(?u32, 1), ring.pop());
    try std.testing.expect(ring.push(5)); // wraparound slot reuse
    try std.testing.expectEqual(@as(?u32, 2), ring.pop());
    try std.testing.expectEqual(@as(?u32, 3), ring.pop());
    try std.testing.expectEqual(@as(?u32, 4), ring.pop());
    try std.testing.expectEqual(@as(?u32, 5), ring.pop());
    try std.testing.expect(ring.pop() == null);
}

test "audio arena bump and reset" {
    const alloc = std.testing.allocator;
    var arena = try AudioArena.init(alloc, 64);
    defer arena.deinit(alloc);
    const a = arena.allocBytes(16, 8).?;
    try std.testing.expectEqual(@as(usize, 16), a.len);
    try std.testing.expect(arena.allocBytes(64, 8) == null); // does not fit
    arena.reset();
    try std.testing.expectEqual(@as(usize, 0), arena.usedBytes());
    try std.testing.expect(arena.allocBytes(64, 8) != null);
}

/// A bounded wait/notify queue wrapping `RingBuffer` (Fix 7).
/// The ring itself is SPSC and its push/pop return false/null
/// when full/empty; this wrapper adds one mutex plus two
/// conditions, so producers wait while full and consumers wait
/// while empty instead of spinning or dropping — and the same
/// mutex makes it safe for multiple producers/consumers. `close`
/// wakes every waiter: pushes after close fail with
/// `error.QueueClosed`, pops drain what is queued and then return
/// null. Used for the engine's audio rings and the server's
/// connection queue.
pub fn BoundedQueue(comptime T: type) type {
    return struct {
        ring: RingBuffer(T),
        io: std.Io,
        mu: std.Io.Mutex = .init,
        not_full: std.Io.Condition = .init,
        not_empty: std.Io.Condition = .init,
        closed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

        const Self = @This();

        pub fn init(alloc: std.mem.Allocator, io: std.Io, cap: usize) !Self {
            return .{
                .ring = try RingBuffer(T).init(alloc, cap),
                .io = io,
            };
        }

        pub fn deinit(self: *Self, alloc: std.mem.Allocator) void {
            self.ring.deinit(alloc);
            self.* = undefined;
        }

        /// Push, waiting while the queue is full (backpressure).
        /// Fails with `error.QueueClosed` once the queue is closed.
        pub fn push(self: *Self, item: T) !void {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            while (self.ring.len() >= self.ring.capacity()) {
                if (self.closed.load(.acquire)) return error.QueueClosed;
                self.not_full.wait(self.io, &self.mu) catch return error.Canceled;
            }
            if (self.closed.load(.acquire)) return error.QueueClosed;
            _ = self.ring.push(item);
            self.not_empty.signal(self.io);
        }

        /// Push without waiting: false when the queue is full or
        /// closed. The audio path uses this — a capture thread must
        /// never block on a full ring.
        pub fn tryPush(self: *Self, item: T) bool {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            if (self.closed.load(.acquire)) return false;
            if (!self.ring.push(item)) return false;
            self.not_empty.signal(self.io);
            return true;
        }

        /// Pop, waiting while the queue is empty. Returns null
        /// once the queue is closed and drained.
        pub fn pop(self: *Self) ?T {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            while (self.ring.len() == 0) {
                if (self.closed.load(.acquire)) return null;
                self.not_empty.wait(self.io, &self.mu) catch return null;
            }
            const item = self.ring.pop().?;
            self.not_full.signal(self.io);
            return item;
        }

        /// Pop without waiting: null when the queue is empty.
        pub fn tryPop(self: *Self) ?T {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            const item = self.ring.pop() orelse return null;
            self.not_full.signal(self.io);
            return item;
        }

        /// Close the queue and wake every waiter. Idempotent.
        /// Queued items still pop out; new pushes fail.
        pub fn close(self: *Self) void {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            self.closed.store(true, .release);
            self.not_full.broadcast(self.io);
            self.not_empty.broadcast(self.io);
        }

        pub fn len(self: *const Self) usize {
            return self.ring.len();
        }

        pub fn capacity(self: *const Self) usize {
            return self.ring.capacity();
        }

        pub fn isFull(self: *const Self) bool {
            return self.len() >= self.capacity();
        }

        pub fn isEmpty(self: *const Self) bool {
            return self.len() == 0;
        }
    };
}

test "bounded queue blocks the producer while full and resumes on pop" {
    const alloc = std.testing.allocator;
    var q = try BoundedQueue(u32).init(alloc, std.testing.io, 2);
    defer q.deinit(alloc);
    try q.push(1);
    try q.push(2);
    try std.testing.expect(q.isFull());
    // A producer thread pushes a third item: it must block until
    // the main thread pops one.
    const Producer = struct {
        q: *BoundedQueue(u32),
        started_ns: i64 = 0,
        ended_ns: i64 = 0,
        fn nowNs() i64 {
            const ts = std.Io.Clock.Timestamp.now(std.testing.io, .awake);
            return @intCast(ts.raw.nanoseconds);
        }
        fn run(self: *@This()) void {
            self.started_ns = nowNs();
            self.q.push(3) catch {};
            self.ended_ns = nowNs();
        }
    };
    var producer = Producer{ .q = &q };
    const thread = try std.Thread.spawn(.{}, Producer.run, .{&producer});
    // Give the producer time to start and block on the full queue.
    std.Io.sleep(std.testing.io, .fromMilliseconds(50), .awake) catch {};
    const popped_at = Producer.nowNs();
    try std.testing.expectEqual(@as(?u32, 1), q.tryPop());
    thread.join();
    // The push started before the pop and finished after it: it
    // was blocked across the pop, not just slow to start.
    try std.testing.expect(producer.started_ns < popped_at);
    try std.testing.expect(producer.ended_ns > popped_at);
    try std.testing.expectEqual(@as(?u32, 2), q.tryPop());
    try std.testing.expectEqual(@as(?u32, 3), q.tryPop());
    try std.testing.expect(q.tryPop() == null);
}

test "bounded queue pop waits while empty and returns the pushed item" {
    const alloc = std.testing.allocator;
    var q = try BoundedQueue(u32).init(alloc, std.testing.io, 2);
    defer q.deinit(alloc);
    const Consumer = struct {
        q: *BoundedQueue(u32),
        got: ?u32 = null,
        fn run(self: *@This()) void {
            self.got = self.q.pop();
        }
    };
    var consumer = Consumer{ .q = &q };
    const thread = try std.Thread.spawn(.{}, Consumer.run, .{&consumer});
    std.Io.sleep(std.testing.io, .fromMilliseconds(50), .awake) catch {};
    try q.push(42);
    thread.join();
    try std.testing.expectEqual(@as(?u32, 42), consumer.got);
}

test "bounded queue tryPush fails when full, tryPop is null when empty, close drains" {
    const alloc = std.testing.allocator;
    var q = try BoundedQueue(u32).init(alloc, std.testing.io, 2);
    defer q.deinit(alloc);
    try std.testing.expect(q.tryPop() == null);
    try std.testing.expect(q.tryPush(1));
    try std.testing.expect(q.tryPush(2));
    try std.testing.expect(!q.tryPush(3)); // full
    try std.testing.expectEqual(@as(usize, 2), q.len());
    q.close();
    try std.testing.expectError(error.QueueClosed, q.push(4));
    try std.testing.expect(!q.tryPush(4));
    // Close drains: the queued items still pop out.
    try std.testing.expectEqual(@as(?u32, 1), q.pop());
    try std.testing.expectEqual(@as(?u32, 2), q.pop());
    try std.testing.expect(q.pop() == null); // closed and empty
    try std.testing.expect(q.tryPop() == null);
}

test "audio arena allocator: bump alloc, free reclaims only the last, reset reclaims all" {
    const alloc = std.testing.allocator;
    var arena = try AudioArena.init(alloc, 64);
    defer arena.deinit(alloc);
    const scratch = arena.allocator();
    const a = try scratch.alloc(u8, 16);
    try std.testing.expectEqual(@as(usize, 16), arena.usedBytes());
    const b = try scratch.alloc(u8, 16);
    try std.testing.expectEqual(@as(usize, 32), arena.usedBytes());
    scratch.free(a); // not the last allocation: no reclaim (bump)
    try std.testing.expectEqual(@as(usize, 32), arena.usedBytes());
    scratch.free(b); // last allocation: reclaimed
    try std.testing.expectEqual(@as(usize, 16), arena.usedBytes());
    arena.reset();
    try std.testing.expectEqual(@as(usize, 0), arena.usedBytes());
    // Exhaustion fails honestly instead of growing the block.
    try std.testing.expectError(error.OutOfMemory, scratch.alloc(u8, 65));
}
