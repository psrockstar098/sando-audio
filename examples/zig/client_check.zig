//! zig-client-check — Zig SDK example + live check: talk to Sando
//! over the OneAPI with the client module (src/client.zig).
//!
//! Start the server first (from the repo root):
//!   ./zig-out/bin/sando-audio serve --port 8080
//! Then:
//!   cd examples/zig && zig build -j1 -Dcpu=baseline && ./zig-out/bin/zig-client-check
//! With a key (when the server was started with SANDO_API_KEY set):
//!   SANDO_URL=http://127.0.0.1:8080 SANDO_API_KEY=<redacted> ./zig-out/bin/zig-client-check
//!
//! Every check prints PASS/FAIL and the program exits non-zero on
//! the first failure, so it doubles as the Zig client's live test.
//! TTS is expected to answer 503 tts_unavailable on a small VM
//! (2 GB model) — that counts as PASS: the honest 503, surfaced.
//! vocab/pronounce need a dataset dir (--data-dir); without one
//! the server answers 503 and that counts as PASS too.

const std = @import("std");
const sando = @import("sando");

var failures: usize = 0;

fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print("FAIL " ++ fmt ++ "\n", args);
    std.process.exit(1);
}

fn pass(comptime fmt: []const u8, args: anytype) void {
    std.debug.print("PASS " ++ fmt ++ "\n", args);
}

fn getString(parsed: std.json.Value, key: []const u8) ?[]const u8 {
    const v = parsed.object.get(key) orelse return null;
    if (v != .string) return null;
    return v.string;
}

fn jsonText(alloc: std.mem.Allocator, value: std.json.Value) ![]u8 {
    return std.json.Stringify.valueAlloc(alloc, value, .{});
}

fn getBool(parsed: std.json.Value, key: []const u8) ?bool {
    const v = parsed.object.get(key) orelse return null;
    if (v != .bool) return null;
    return v.bool;
}

pub fn main(init: std.process.Init) void {
    const alloc = init.gpa;
    const io = init.io;

    const url = init.environ_map.get("SANDO_URL") orelse "http://127.0.0.1:8080";
    const key = init.environ_map.get("SANDO_API_KEY");

    var client = sando.client.Client.init(alloc, io, url, key) catch |err| {
        std.debug.print("client init failed: {t}\n", .{err});
        std.process.exit(1);
    };
    defer client.deinit();

    {
        var h = client.health() catch |err| fail("health: {t} ({s})", .{ err, client.lastError() });
        defer h.deinit();
        if (!std.mem.eql(u8, getString(h.value, "status") orelse "", "ok"))
            fail("health status not ok", .{});
        pass("health", .{});
    }
    {
        var v = client.version() catch |err| fail("version: {t} ({s})", .{ err, client.lastError() });
        defer v.deinit();
        if (!std.mem.eql(u8, getString(v.value, "version") orelse "", "0.5.0"))
            fail("version not 0.5.0", .{});
        pass("version", .{});
    }
    {
        var m = client.models() catch |err| fail("models: {t} ({s})", .{ err, client.lastError() });
        defer m.deinit();
        const mtext = jsonText(alloc, m.value) catch fail("models stringify", .{});
        defer alloc.free(mtext);
        if (!std.mem.containsAtLeast(u8, mtext, 1, "moonshine-small"))
            fail("models list moonshine-small", .{});
        pass("models list moonshine-small", .{});
    }
    {
        var l = client.languages() catch |err| fail("languages: {t} ({s})", .{ err, client.lastError() });
        defer l.deinit();
        const langs = l.value.object.get("languages") orelse fail("languages shape", .{});
        if (langs.array.items.len < 11) fail("languages < 11", .{});
        pass("languages ({d})", .{langs.array.items.len});
    }
    {
        var d = client.audioDevices() catch |err| fail("audio devices: {t} ({s})", .{ err, client.lastError() });
        defer d.deinit();
        if (d.value.object.get("sample_rate") == null) fail("audio devices shape", .{});
        pass("audio devices: {s}", .{getString(d.value, "device") orelse "?"});
    }
    {
        var id = client.identify("They fini fool we pekin them.") catch |err| fail("identify: {t} ({s})", .{ err, client.lastError() });
        defer id.deinit();
        if (!std.mem.eql(u8, getString(id.value, "language") orelse "", "kq"))
            fail("identify not kq", .{});
        pass("identify kq", .{});
    }
    {
        var r = client.route("hello") catch |err| fail("route: {t} ({s})", .{ err, client.lastError() });
        defer r.deinit();
        if (r.value.object.get("language") == null) fail("route shape", .{});
        pass("route", .{});
    }
    {
        if (client.vocab("hello", "kq")) |v| {
            defer v.deinit();
            pass("vocab", .{});
        } else |err| {
            if (err == error.SandoHttp and client.lastStatus() == 503) {
                pass("vocab honest 503 (no dataset dir)", .{});
            } else fail("vocab: {t} ({s})", .{ err, client.lastError() });
        }
    }
    {
        if (client.pronounce("hello", "kq")) |v| {
            defer v.deinit();
            pass("pronounce", .{});
        } else |err| {
            if (err == error.SandoHttp and client.lastStatus() == 503) {
                pass("pronounce honest 503 (no dataset dir)", .{});
            } else fail("pronounce: {t} ({s})", .{ err, client.lastError() });
        }
    }

    var conv_id: []u8 = undefined;
    {
        var c = client.createConversation("en-lr", "v1") catch |err| fail("create: {t} ({s})", .{ err, client.lastError() });
        defer c.deinit();
        const id = getString(c.value, "id") orelse fail("create shape", .{});
        conv_id = alloc.dupe(u8, id) catch fail("create dupe id", .{});
        pass("create conversation", .{});
    }
    defer alloc.free(conv_id);
    {
        var t = client.ask(conv_id, "hello") catch |err| fail("ask: {t} ({s})", .{ err, client.lastError() });
        defer t.deinit();
        const reply = getString(t.value, "reply") orelse fail("ask shape", .{});
        if (!std.mem.startsWith(u8, reply, "Hey!")) fail("ask reply unexpected: {s}", .{reply});
        pass("ask reply", .{});
    }
    {
        var i = client.interrupt(conv_id) catch |err| fail("interrupt: {t} ({s})", .{ err, client.lastError() });
        defer i.deinit();
        if (getBool(i.value, "interrupted") != true) fail("interrupt shape", .{});
        pass("interrupt", .{});
    }
    {
        if (client.interrupt("does-not-exist-0123456789")) |v| {
            defer v.deinit();
            fail("interrupt unknown id did not 404", .{});
        } else |err| {
            if (err == error.SandoHttp and client.lastStatus() == 404) {
                pass("interrupt unknown id 404", .{});
            } else fail("interrupt unknown id: {t} ({s})", .{ err, client.lastError() });
        }
    }
    {
        var g = client.getConversation(conv_id) catch |err| fail("get: {t} ({s})", .{ err, client.lastError() });
        defer g.deinit();
        if (g.value.object.get("turns") == null) fail("get shape", .{});
        pass("get conversation", .{});
    }
    {
        var l = client.listConversations() catch |err| fail("list: {t} ({s})", .{ err, client.lastError() });
        defer l.deinit();
        const text = jsonText(alloc, l.value) catch fail("list stringify", .{});
        defer alloc.free(text);
        if (!std.mem.containsAtLeast(u8, text, 1, conv_id)) fail("list missing conversation", .{});
        pass("list conversations", .{});
    }
    {
        var d = client.deleteConversation(conv_id) catch |err| fail("delete: {t} ({s})", .{ err, client.lastError() });
        defer d.deinit();
        if (getBool(d.value, "deleted") != true) fail("delete shape", .{});
        pass("delete conversation", .{});
    }

    const wav = std.Io.Dir.cwd().readFileAlloc(io, "examples/test-tone.wav", alloc, .limited(16 * 1024 * 1024)) catch
        std.Io.Dir.cwd().readFileAlloc(io, "/home/hatch/workspace/sando-audio/examples/test-tone.wav", alloc, .limited(16 * 1024 * 1024)) catch
        fail("test-tone.wav not found", .{});
    defer alloc.free(wav);
    pass("test-tone.wav loaded ({d} bytes)", .{wav.len});
    {
        var v = client.inferVad(wav) catch |err| fail("vad: {t} ({s})", .{ err, client.lastError() });
        defer v.deinit();
        if (!std.mem.eql(u8, getString(v.value, "task") orelse "", "vad")) fail("vad shape", .{});
        pass("vad", .{});
    }
    {
        var a = client.inferAsr(wav, "en") catch |err| fail("asr: {t} ({s})", .{ err, client.lastError() });
        defer a.deinit();
        if (!std.mem.eql(u8, getString(a.value, "task") orelse "", "asr")) fail("asr shape", .{});
        pass("asr", .{});
    }
    {
        var r = client.inferAsrStreaming(wav, "en") catch |err| fail("asr streaming: {t} ({s})", .{ err, client.lastError() });
        defer r.deinit(alloc);
        var lines = sando.client.NdjsonLines.init(r.body);
        var saw_final = false;
        while (lines.next()) |line| {
            const ev = std.json.parseFromSlice(std.json.Value, alloc, line, .{}) catch continue;
            defer ev.deinit();
            if (std.mem.eql(u8, getString(ev.value, "type") orelse "", "final")) saw_final = true;
        }
        if (!saw_final) fail("asr streaming: no final event", .{});
        pass("asr streaming final", .{});
    }
    {
        if (client.inferTtsStreaming("Hello Sando", "en")) |r| {
            var resp = r;
            defer resp.deinit(alloc);
            if (resp.body.len == 0) fail("tts streaming empty", .{});
            pass("tts streaming bytes: {d}", .{resp.body.len});
        } else |err| {
            if (err == error.SandoHttp and client.lastStatus() == 503) {
                pass("tts streaming honest 503 tts_unavailable", .{});
            } else fail("tts streaming: {t} ({s})", .{ err, client.lastError() });
        }
    }
    {
        if (client.inferTts("Hello Sando", "en")) |r| {
            var resp = r;
            defer resp.deinit(alloc);
            if (resp.body.len == 0) fail("tts empty", .{});
            pass("tts wav bytes: {d}", .{resp.body.len});
        } else |err| {
            if (err == error.SandoHttp and client.lastStatus() == 503) {
                pass("tts honest 503 tts_unavailable", .{});
            } else fail("tts: {t} ({s})", .{ err, client.lastError() });
        }
    }
    {
        if (client.installModel("/nonexistent/model.gguf", "nope", "stt")) |v| {
            defer v.deinit();
            fail("install bad path did not 404", .{});
        } else |err| {
            if (err == error.SandoHttp and client.lastStatus() == 404) {
                pass("install bad path 404 model_not_found", .{});
            } else fail("install bad path: {t} ({s})", .{ err, client.lastError() });
        }
    }
    {
        if (client.removeModel("nope")) |v| {
            defer v.deinit();
            fail("remove unknown model did not 404", .{});
        } else |err| {
            if (err == error.SandoHttp and client.lastStatus() == 404) {
                pass("remove unknown model 404", .{});
            } else fail("remove unknown model: {t} ({s})", .{ err, client.lastError() });
        }
    }

    // WebSocket: ready -> text -> final -> reply.
    {
        var stream = client.connectStream() catch |err| fail("websocket connect: {t}", .{err});
        defer stream.deinit();
        pass("websocket connect", .{});
        var saw_ready = false;
        var saw_reply = false;
        var guard: usize = 0;
        // The reply JSON comes after the TTS audio frames, and a
        // few seconds of speech is hundreds of 480-byte frames —
        // so the guard counts messages, generously.
        while (guard < 5000 and !saw_reply) : (guard += 1) {
            var ev = stream.recv() catch |err| fail("websocket recv: {t}", .{err});
            defer ev.deinit(alloc);
            switch (ev) {
                .json => |parsed| {
                    const t = getString(parsed.value, "type") orelse "?";
                    std.debug.print("  ws: {s}\n", .{t});
                    if (std.mem.eql(u8, t, "ready")) {
                        saw_ready = true;
                        stream.sendText("hello over the wire") catch |err| fail("ws send text: {t}", .{err});
                        pass("ws send text", .{});
                    }
                    if (std.mem.eql(u8, t, "reply")) saw_reply = true;
                },
                .audio => |pcm| std.debug.print("  ws: audio {d} bytes\n", .{pcm.len}),
                .close => break,
            }
        }
        if (!saw_ready or !saw_reply) fail("websocket ready + reply", .{});
        pass("websocket ready + reply", .{});
    }

    _ = failures;
    std.debug.print("ZIG LIVE DONE\n", .{});
}
