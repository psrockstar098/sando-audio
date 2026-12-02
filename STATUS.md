# SANDO Audio — Phase 5 STATUS

Phase 5 (Developer Ecosystem, Production & Applications): **COMPLETE,
verified independently by D from a clean worktree**, 2026-11-15 — the
last phase of the 5-phase roadmap. Built and tested on this VM
(Zig 0.17.1, `-Dcpu=baseline`, `-j1`). Pushed by D after verification.

D re-ran everything from a clean worktree with a clean cache: `zig
build` exit 0; test binary run directly = **All 126 tests passed,
exit 0**. Live REST server: health ok, identify "They fini fool we
pekin them." → kq 1.00, conversation lifecycle, metrics, WebUI,
real ASR ("Hello, this is sandos speaking.", Moonshine), TTS honest
503, VAD, auth 401/200, Python SDK green, all 26 `sando_*` symbols
in `libsando.a`. Warmed ASR 1,112 ms. All four SDK examples run green
against the live server (C, JS, Python, Zig).

## What we need next (2026-12-02)

- **A real brain.** Live `converse` still uses a mock brain. Any model
  can be used now — the fine-tuned Koloqua LoRA is not ready yet, and
  swapping it in later is a config change, not a rebuild.
- **Real tests:** live-mic end-to-end on a machine with a mic and RAM;
  a real conversation with a real brain; a Koloqua conversation test;
  a listen test of the stock TTS voice.
- **Own stack only.** No LiveKit, Pipecat, Haru-4B, or any other
  external framework as an extension.

## Continuous integration — LIVE 2026-11-15

`.github/workflows/ci.yml` runs on every push to main: ubuntu-24.04,
16 GB RAM. Builds audio.cpp v0.9.5 from source, runs the full test
suite, checks `doctor`, then proves TTS end to end (synthesize
"Hello, this is Sando." → transcribe back through ASR). Runs:
https://github.com/psrockstar098/sando-audio/actions

The first CI TTS run failed and taught us something real: Qwen3-TTS
Base requires voice-clone reference audio. Fixed 2026-11-15: the TTS
path now carries `reference_wav` + `reference_text` (both-or-neither)
on each `[[models]]` entry; the shipped config points at
`assets/voices/demo-voice.wav` (synthetic demo voice). Verified here:
build 0, **all 157 tests passed**, live ASR regression green.

CI tests just the engine with the stock Qwen3-TTS base model. The real
voice is the fine-tuned Qwen3-TTS-0.6B LoRA, not finished yet —
swapping it in later is a config change, not a workflow change.

## Persona: talk real out of the box — BUILT 2026-11-15

Default brain prompt: natural Liberian English, Koloqua where it
fits, warm and free-flowing, short turns. A banned-phrase tripwire
(blocks "As an AI language model" and similar stiff lines) is
unit-tested. Wired through `Session.renderPrompt`, so every brain
path gets it. MockBrain replies rewritten in persona style; Koloqua
verbatim dataset replies untouched. Whether a real LLM stays natural
in persona can only be shown with a live brain — the mock proves the
plumbing, not the model.

## audio.cpp 0.9.5 — LANDED 2026-11-15

Source-built on this VM (the prebuilt needs glibc 2.43, the VM has
2.39). ABI 0.2.0 → 0.3.0, 148 model families (was 133). Doctor:
**audio.cpp linked (abi 0x300, build 0.9.5, 17 tasks, 148 families)**.

## Phase 5 verification summary

| Check | Result |
|---|---|
| `zig build -j1 -Dcpu=baseline` | clean, exit 0 |
| test binary run directly (repo root) | **126/126 tests pass, exit 0, no leaks** (was 109/109) |
| `serve` live (port 18222, `--data-dir` datasets) | health ok, version 0.5.0, audio_cpp_linked true, 17 tasks |
| `GET /v1/languages` live | 11 languages, en-lr supported / rest partial |
| `POST /v1/language/identify` live | "They fini fool we pekin them." → **kq, 1.00** |
| `POST /v1/language/vocab` live | `fini` (kq) → real cited entries (koloqua_00005 etc.) |
| `POST /v1/language/pronounce` live | `pekin` (kq) → attested form, syllables heuristic |
| `POST /v1/language/route` live | "I de go." → kq, asr none, fallback moonshine-small, honest report |
| Conversation lifecycle live | create 201 (`en` → `en-lr`), ask → mock reply, get/list show 2 turns, delete 200, get after delete 404 `session_not_found` |
| `GET /v1/metrics` live | uptime, total_requests, sessions, ASR count 2 / p50 1112 / p95 1112, per-route counts |
| `GET /` WebUI live | 200, text/html |
| `POST /v1/infer?task=vad` live | tone fixture → energy segments 1.0–2.3 s, `source: "energy"` |
| `POST /v1/infer?task=asr` live | **real speech → "Hello, this is sandos speaking."**, Moonshine, 5,977 ms cold / 1,112 ms warmed |
| `POST /v1/infer?task=tts` live | **503 `tts_unavailable`** — "tts model qwen3-tts-0.6b is 1898 MB but only 672 MB is free" |
| Auth live (port 18223, `SANDO_API_KEY=test-key-123`) | no key → 401, wrong key → 401, right key → 200; WebUI stays public |
| ModelHub CLI live | install 300 MB Moonshine copy → 201-equivalent, sha256 verified byte-identical; remove → `removed p5-test-model` |
| ModelHub HTTP live | install → 201, remove → 200, server stayed up |
| C example live | `examples/c/converse.c` → 0.5.0, 11 languages, identify "kq", 2-turn mock conversation, history 4 |
| JS example live | `examples/js/talk.mjs` → health/identify/conversation/VAD/TTS-503/metrics, exit 0 |
| Python example live | `examples/python/talk.py` → same flow, exit 0 |
| Zig example live | `examples/zig/` builds + runs → 0.5.0, identify kq 1.00, 2-turn conversation, history 4 |
| Weights / dataset in git | none — `models/` gitignored; dataset read-only outside the repo |

## Phase 5 honest gaps

- **WebSocket not built.** HTTP streaming covers the live path.
- **No WebRTC, telephony/SIP, distributed inference, load balancing,
  cloud hosting, voice marketplace, or game NPC voices** — explicitly out.
- **Rust/Go SDKs not shipped** — the C header is the interop path.
- **TTS and Koloqua ASR do not run on this VM** (503s above).
- **Sessions in-memory only**; a restart forgets conversations.
- **Install uses the source file's basename** — same-basename files collide.
- **Install copy is slow**: ~33 s for 300 MB on this VM.

## Earlier phases (record)

- Phase 4 (Liberian Language & Voice Intelligence): COMPLETE, verified
  2026-11-15, 109/109 tests. Koloqua 11,780 entries (840 attested);
  identification 76.9%, kq 27%, code-switch 8/100.
- Phase 3 (Conversational AI): COMPLETE, verified 2026-11-15, 91/91
  tests. Live `converse`, barge-in, multi-turn, `--brain http` proven
  against a local mock server.
- Phase 2 (Real-Time Speech): COMPLETE, verified 2026-11-15, 68/68
  tests. Live ASR with Moonshine-Streaming-small; stream/VAD/voices.
- Phase 1 (Core Engine): COMPLETE, verified 2026-11-15, 42/42 tests.
  Engine, runtime, config, audio.cpp bindings, C API, CLI.

Full per-phase records live in git history (commit 2778658 and earlier).

## How to verify from a clean checkout

```sh
zig build -j1 -Dcpu=baseline
zig build test -j1 -Dcpu=baseline   # then run the test binary directly
./zig-out/bin/sando-audio version   # 0.5.0
./zig-out/bin/sando-audio serve --port 8080 --data-dir <datasets>
curl http://127.0.0.1:8080/v1/health
curl -X POST http://127.0.0.1:8080/v1/language/identify -d '{"text":"They fini fool we pekin them."}'
```
