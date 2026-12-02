# SANDO Audio — a voice engine

SANDO Audio is a voice engine, nothing more. It hears speech, speaks
text, and lets a brain talk through it. The thinking — what to say —
comes from a brain you plug in (any LLM or agent); the engine is the
voice. It is not a chatbot, a virtual assistant, or an app. It is the
part that talks.

Engineered in Zig. It speaks Liberian English and Koloqua, and any
language its models support. This repository is the Zig
orchestration/runtime layer over
[audio.cpp](https://github.com/0xShug0/audio.cpp) via its public C ABI.

All 5 phases of the roadmap are complete (see [STATUS.md](STATUS.md)):
Phase 1 Core Engine, Phase 2 Real-Time Speech, Phase 3 Conversational
AI, Phase 4 Liberian Language, Phase 5 Developer Ecosystem. audio.cpp
0.9.5 is in (148 model families) and CI runs the full suite plus a
live TTS smoke test on every push.

Phase 5 is the developer surface: the OneAPI REST server
(`sando-audio serve`, 127.0.0.1 by default, env-only API key,
multi-session, metrics, static WebUI), ModelHub install/remove
(CLI + HTTP, SHA-256 manifests), and SDKs for C (26 exports),
JavaScript/TypeScript, Python, and Zig — all verified live against
the running server. Nothing is faked — when a model or a language
capability is missing, the engine says so instead of simulating
success.

## Status

All 5 phases are complete, independently verified from clean
worktrees, and pushed (origin/main). See [STATUS.md](STATUS.md) for
the per-item checklist with exact verification results.

- Zig 0.17.1, `-Dcpu=baseline` (portable binaries)
- audio.cpp 0.9.5 source-built on this VM (ABI 0.3.0), 17 tasks, 148 model families
  (was the 0.9.3 prebuilt, 133 families — 0.9.5 landed 2026-11-15, see STATUS.md)
- **126 unit tests, all passing, no leaks** (was 109 in Phase 4)
- OneAPI live: health/version/languages/identify/vocab/pronounce/
  route, full conversation lifecycle, metrics, WebUI, VAD, real ASR
  ("Hello, this is sandos speaking." — 5,977 ms cold, 1,112 ms
  warmed), TTS honest 503, auth 401/200, ModelHub install/remove
- SDKs run green against the live server: C, JS, Python, Zig
- Measured on the real dataset (38,494 entries, 17 languages):
  identification **76.9%** (846/1100, limit 100) — wordlist
  languages 65–100%, Koloqua 27% (mostly ≤3-word glosses; sentences
  with markers pass), English 59%; code-switch 8/100 boundaries
  (precision 0.03, recall 0.08 — honest gap, see STATUS.md)
- Live `converse` verified with Moonshine-Streaming-small (287 MB):
  real speech → exact transcript → mock brain reply, language-aware
  prompt, AdaptiveEar routing report; `talk` answers Koloqua in
  Koloqua with verbatim dataset replies (cited)
- TTS is still not runnable on this VM: the size guard refuses the
  1.9 GB model load honestly ("only 672 MB is free"). CI proves TTS
  on a 16 GB GitHub runner instead — see Continuous integration
  below
- Library `libsando.a` + CLI `sando-audio` + C API (26 exports) +
  sample plugin

## What we need next

- **A real brain.** `converse` still answers through a mock brain. Any
  model can be plugged in now — stock Qwen3-TTS base, Moonshine or
  Whisper for hearing, any LLM as the brain. The fine-tuned Koloqua
  voice swaps in later as a config change, not a rebuild.
- **Real tests, on a machine with a mic and RAM:** a live-mic
  end-to-end test (speak, get a spoken reply, measure the full loop);
  a real conversation test with a real brain; a Koloqua conversation
  test (speak Koloqua, get Koloqua back); a listen test of the stock
  TTS voice.
- **Own stack only.** No LiveKit, Pipecat, Haru-4B, or any other
  external framework as an extension.

## Build

```sh
zig build -j1 -Dcpu=baseline            # null backend (no audio.cpp)
zig build -j1 -Dcpu=baseline -Daudiocpp-dir=third-party/audiocpp
zig build test -j1 -Dcpu=baseline       # unit tests
```

The build auto-detects `third-party/audiocpp` (include/ + lib/) when it
exists. The prebuilt is NOT committed — see `.gitignore`. The version in
use is recorded in [STATUS.md](STATUS.md).

> Prebuilt compatibility: audio.cpp 0.9.4/0.9.5 require glibc 2.43 and do
> NOT load on Ubuntu 24.04 (glibc 2.39). The vendored library is the
> 0.9.5 SOURCE build (built on this VM, max glibc 2.39) — it loads.
> The bindings target ABI 0.2.0, which is also present in ABI 0.3.0
> (0.9.5 only adds `audiocpp_log_set` and
> `audiocpp_session_create_with_impl`).

## Continuous integration

`.github/workflows/ci.yml` runs on every push to main (and on pull
requests): Ubuntu 24.04, 4 vCPU, 16 GB RAM. It builds audio.cpp
v0.9.5 from source, builds the engine with `-Dcpu=baseline`,
downloads the Moonshine ASR + Qwen3-TTS models, runs the full test
suite, checks `doctor` (ABI 0x300, build 0.9.5, 148 families),
then proves TTS end to end — it synthesizes "Hello, this is
Sando." and transcribes the result back through ASR. Runs:
https://github.com/psrockstar098/sando-audio/actions

The CI run tests just the engine, with the stock Qwen3-TTS base
model the config points at. The real voice is the fine-tuned
Qwen3-TTS-0.6B LoRA, which is not finished yet — swapping it in
later is a config/model change, not a workflow change.

## Configure

```sh
cp config/sando.example.toml config/sando.toml
sando-audio config validate config/sando.toml
sando-audio doctor
```

Place GGUF/ONNX weights in `models/` and list them in the config.
The engine never downloads weights.

## Use

```sh
sando-audio version
sando-audio doctor
sando-audio models list
sando-audio run --task tts --text "Hello, this is Sando." --out out.wav
sando-audio run --task asr --wav in.wav
sando-audio run --task asr --wav in.wav --mode streaming
sando-audio run --task asr --wav in.wav --cache        # TTS/ASR result cache
sando-audio run --task tts --text "Hello" --voice smoke-voice-01
sando-audio stream --wav in.wav                        # LiveStream Engine: partials + VAD
sando-audio vad --wav in.wav                           # model VAD, else labelled energy fallback
sando-audio converse --wav turn.wav                    # speech-to-brain-to-speech, mock brain
sando-audio converse --wav turn.wav --interrupt cut.wav  # barge-in: interrupt mid-reply
sando-audio converse --wav a.wav --wav b.wav --cache   # multi-turn, SmartCache on both legs
sando-audio converse --wav turn.wav --brain http --brain-url http://127.0.0.1:11434/v1/chat/completions
                                                       # OpenAI-compatible brain, local only, no key
sando-audio voices list
sando-audio voices enroll-synthetic my-voice "My Voice"   # synthetic reference audio only
sando-audio voices delete my-voice
sando-audio bench --iterations 100
sando-audio bench --model qwen3-tts-0.6b --task tts --iterations 10
sando-audio plugins list
sando-audio plugins load zig-out/lib/libsando-plugin-noop.so
sando-audio plugins load --manifest examples/plugins/noop/manifest.toml
```

## Layout

```
src/
  root.zig      library root
  main.zig      CLI entry point
  hardware.zig  CPU detection + backend probes/selection
  memory.zig    frame pool, lock-free ring, bump arena
  config.zig    strict TOML config (validated, reloadable)
  audiocpp.zig  audio.cpp C ABI bindings (ABI 0.2.0)
  runtime.zig   sessions, requests, responses, streaming, latency
  models.zig    model registry (ModelHub + SmartCache, LRU)
  plugin.zig    .so plugin loader (sando_plugin descriptor ABI)
  engine.zig    the Engine: owns everything, start/stop/reload
  audio.zig     WAV file I/O + null device (offline mode)
  c_api.zig     C API for embedding (lifecycle, introspection, inference)
  cli.zig       command-line interface
  doctor.zig    never-fails system report
  bench.zig     memory-path + inference benchmarks
  streaming.zig LiveStream Engine: turn machine, StreamPump, barge-in
  vad.zig       VAD state machine + labelled energy fallback detector
  audiosense.zig capability-first audio separation/diarization/VAD
  voicedna.zig  voice profiles, consent-gated synthetic/bundled references
  cache.zig     SmartCache: voice/language/context-aware TTS + ASR cache
  reflex.zig    ReflexEngine: turn-end heuristic, speculative planner
  brain.zig     BrainLink: mock, in-process agent, OpenAI-compatible HTTP brains
  conversation.zig Session, sentence chunker, conversation orchestration, barge-in
config/         sando.example.toml
examples/       plugins/noop — sample passthrough plugin
                test-tone.wav — 3 s test fixture (1 s 440 Hz tone)
docs/           API.md — library, C API, plugin ABI, config schema
```

## Design rules

- **Real data only.** No fake backends, no simulated inference. A
  missing library, device, or model is an error with a reason.
- **Zero-copy audio path.** Frames are preallocated, moved by pointer
  through lock-free rings. Nothing in the audio path allocates.
- **Source build for audio.cpp.** The 0.9.4/0.9.5 prebuilts need
  glibc 2.43 and do not load on Ubuntu 24.04 (glibc 2.39), so the
  vendored library is the 0.9.5 SOURCE build (see STATUS.md and the
  CI workflow, which builds it from the v0.9.5 tag). A prebuilt
  still works wherever it loads.
- **Config is strict.** Unknown sections and keys are errors, so
  `config validate` catches typos instead of ignoring them.
- **Reload is conservative.** Changing mode, sample rate, channels, or
  the model list requires a restart; backend and flag changes reload
  live. The engine refuses to dangle pointers instead of guessing.

## Honest gaps

- Koloqua ASR and TTS do not exist yet — Koloqua conversation is
  text only in this phase; `route` says so and falls back to
  Moonshine (English) honestly. No Koloqua audio has been generated
  or transcribed by a Koloqua model.
- Koloqua identification is 27% on the dataset's attested entries
  (mostly ≤3-word glosses; only 6% carry a strong marker). Full
  sentences with markers identify correctly.
- Code-switch detection is poor on constructed examples (8/100
  boundaries, precision 0.03, recall 0.08) — it over-predicts
  switches because Koloqua halves contain English words.
- TTS inference is NOT yet verified live on this VM: the Qwen3-TTS weight is
  1.86 GiB and this VM has ~0.4–1.1 GB free, so the size guard
  refuses the load instead of OOMing (see STATUS.md). ASR, the brain,
  and barge-in are verified live. The first live TTS proof is the CI
  run on a 16 GB runner — see Continuous integration.
- No real cloud brain has been called — the HTTP brain was proven only
  against a local mock server. A real provider needs a key.
- No live microphone/speaker capture — WAV files (offline) and the null
  device only.
- No WASM build verified — no emcc/emsdk on the build machine.
- Enhancement (noise/echo) has NO dedicated model family in the linked
  audio.cpp build, so AudioSense reports it unavailable instead of
  faking it.
- `stream` uses model VAD events only; with no VAD model loaded it
  reports zero segments (the `vad` command's energy fallback is not
  wired into the stream path).
- Speech-to-speech, music generation, and audio separation are
  implemented against the C ABI but untested without weights.
- The Whisper-small weight the brief named does not exist as a
  standalone GGUF in the audio.cpp hub; Moonshine-Streaming-small
  substitutes for ASR (see STATUS.md).

## Consent rule (VoiceDNA)

Voice cloning tests use synthetic reference audio (generated sine
sweep) or bundled test WAVs only. `enrollFromPath` refuses any other
path with `RealVoiceNotAllowed`, and there is no code path that
accepts a real person's recording. See STATUS.md.

## License

MIT — see [LICENSE](LICENSE).
