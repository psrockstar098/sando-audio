//! SANDO Audio library root.
//!
//! Phase 1 modules. The engine is assembled in engine.zig; the CLI in
//! main.zig drives it. audio.cpp bindings live in audiocpp.zig and are
//! compiled against the prebuilt C ABI when linked (see build.zig).

pub const hardware = @import("hardware.zig");
pub const memory = @import("memory.zig");
pub const config = @import("config.zig");
pub const audiocpp = @import("audiocpp.zig");
pub const runtime = @import("runtime.zig");
pub const models = @import("models.zig");
pub const plugin = @import("plugin.zig");
pub const engine = @import("engine.zig");
pub const audio = @import("audio.zig");
pub const c_api = @import("c_api.zig");

// Force the C API's `export` functions into the library object.
// Without a reference, Zig's lazy analysis never looks at c_api.zig
// and the sando_* symbols are missing from libsando.a entirely
// (found 2026-11-15 when the C example failed to link).
comptime {
    _ = c_api;
}
pub const cli = @import("cli.zig");
pub const doctor = @import("doctor.zig");
pub const bench = @import("bench.zig");
pub const vad = @import("vad.zig");
pub const streaming = @import("streaming.zig");
pub const live_audio = @import("live_audio.zig");
pub const audiosense = @import("audiosense.zig");
pub const voicedna = @import("voicedna.zig");
pub const cache = @import("cache.zig");
pub const reflex = @import("reflex.zig");
pub const brain = @import("brain.zig");
pub const persona = @import("persona.zig");
pub const conversation = @import("conversation.zig");
pub const pulse = @import("pulse.zig");
pub const language = @import("language.zig");
pub const vocabulary = @import("vocabulary.zig");
pub const pronunciation = @import("pronunciation.zig");
pub const adaptive_ear = @import("adaptive_ear.zig");
pub const languageforge = @import("languageforge.zig");
pub const evaluate = @import("evaluate.zig");
pub const oneapi = @import("oneapi.zig");
pub const server = @import("server.zig");
pub const client = @import("client.zig");

pub const version = "0.5.0";
pub const version_string = "sando-audio 0.5.0 (Phase 5: Developer Ecosystem, Production & Applications)";

test {
    // Zig 0.17 only collects test blocks from files referenced inside a
    // test block, not from plain re-exports above.
    _ = @import("hardware.zig");
    _ = @import("memory.zig");
    _ = @import("config.zig");
    _ = @import("audiocpp.zig");
    _ = @import("runtime.zig");
    _ = @import("models.zig");
    _ = @import("plugin.zig");
    _ = @import("engine.zig");
    _ = @import("audio.zig");
    _ = @import("c_api.zig");
    _ = @import("cli.zig");
    _ = @import("doctor.zig");
    _ = @import("bench.zig");
    _ = @import("vad.zig");
    _ = @import("streaming.zig");
    _ = @import("audiosense.zig");
    _ = @import("voicedna.zig");
    _ = @import("cache.zig");
    _ = @import("reflex.zig");
    _ = @import("brain.zig");
    _ = @import("persona.zig");
    _ = @import("conversation.zig");
    _ = @import("pulse.zig");
    _ = @import("language.zig");
    _ = @import("vocabulary.zig");
    _ = @import("pronunciation.zig");
    _ = @import("adaptive_ear.zig");
    _ = @import("languageforge.zig");
    _ = @import("evaluate.zig");
    _ = @import("oneapi.zig");
    _ = @import("server.zig");
    _ = @import("client.zig");
}
