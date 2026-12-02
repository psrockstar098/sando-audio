# SANDO Audio — a voice engine

SANDO Audio is a voice engine, nothing more. It hears speech, speaks
text, and lets a brain talk through it. The thinking — what to say —
comes from a brain you plug in (any LLM or agent); the engine is the
voice. It is not a chatbot, a virtual assistant, or an app. It is the
part that talks.

Engineered in Zig. It speaks any language its models support. This
repository is the Zig orchestration/runtime layer over
[audio.cpp](https://github.com/0xShug0/audio.cpp) via its public C ABI.

All 5 phases of the roadmap are complete (see [STATUS.md](STATUS.md)).
audio.cpp 0.9.5 is in (148 model families) and CI runs the full suite
plus a live TTS smoke test on every push.

Phase 5 is the developer surface: the OneAPI REST server
(`sando-audio serve`, 127.0.0.1 by default, env-only API key,
multi-session, metrics, static WebUI), ModelHub install/remove
(CLI + HTTP, SHA-256 manifests), and SDKs for C (26 exports),
JavaScript/TypeScript, Python, and Zig — all verified live against
the running server. Nothing is faked — when a model or a language
capability is missing, the engine says so instead of simulating
success.

## Status

All 5 phases complete, verified, and pushed. See [STATUS.md](STATUS.md)
for the verification results.

- Zig 0.17.1, `-Dcpu=baseline` (portable binaries)
- audio.cpp 0.9.5, 17 tasks, 148 model families
- **126 unit tests, all passing, no leaks**
- OneAPI live: health, languages, identify, vocab, pronounce, route,
  conversation lifecycle, metrics, WebUI, VAD, real ASR, ModelHub
- SDKs green against the live server: C, JS, Python, Zig
- Language identification 76.9% on a real multilingual dataset
  (38,494 entries, 17 languages); short-phrase identification and
  code-switch detection still weak — honest gaps, see below
- Live `converse` verified with real speech and a mock brain;
  TTS proven by CI on a 16 GB runner (not runnable on a small VM)

## What we need next

- **A real brain.** `converse --brain http` answers through any
  OpenAI-compatible LLM now — local Ollama by default, or a cloud
  endpoint with `SANDO_BRAIN_API_KEY` (environment or a `.env`
  file) and the model, temperature, and max_tokens set in
  `[brain]` (`config/sando.example.toml`). The system prompt goes
  as a real `system` message. A fine-tuned voice swaps in later
  as a config change, not a rebuild.
- **Real tests, on a machine with a mic and RAM:** a live-mic
  end-to-end test (speak, get a spoken reply, measure the full loop);
  a real conversation test with a real brain; a second-language
  conversation test (speak it, get it back); a listen test of the stock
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

## Continuous integration

`.github/workflows/ci.yml` runs on every push to main: Ubuntu 24.04,
16 GB RAM. It builds audio.cpp v0.9.5 from source, runs the full test
suite, then proves TTS end to end — it synthesizes "Hello, this is
Sando." and transcribes the result back through ASR. Runs:
https://github.com/psrockstar098/sando-audio/actions

CI tests the engine with the stock Qwen3-TTS base model. The real voice
is the fine-tuned Qwen3-TTS-0.6B LoRA, which is not finished yet —
swapping it in later is a config/model change, not a workflow change.

## Configure

```sh
cp config/sando.example.toml config/sando.toml
sando-audio config validate config/sando.toml
sando-audio doctor
```

Place GGUF/ONNX weights in `models/` and list them in the config.
The engine never downloads weights.

Keys go in the environment, or in a `.env` file in the run
directory (`SANDO_API_KEY`, `SANDO_BRAIN_API_KEY` — one
`KEY=value` per line, `#` comments, quotes stripped; the real
environment wins over `.env`). Never in the config file:
`.env` is gitignored, so it can never be committed.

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
                                                       # OpenAI-compatible brain (local Ollama by default)
sando-audio converse --wav turn.wav --brain http --brain-url https://api.openai.com/v1/chat/completions --brain-model gpt-4o-mini
                                                       # cloud brain: SANDO_BRAIN_API_KEY in the env or a .env file
sando-audio voices list
sando-audio voices enroll-synthetic my-voice "My Voice"   # synthetic reference audio only
sando-audio voices delete my-voice
sando-audio bench --iterations 100
sando-audio bench --model qwen3-tts-0.6b --task tts --iterations 10
sando-audio plugins list
sando-audio plugins load zig-out/lib/libsando-plugin-noop.so
sando-audio plugins load --manifest examples/plugins/noop/manifest.toml
```

## Honest gaps

- Some languages have no ASR or TTS model yet — conversation in those
  languages is text only; `route` says so and falls back to an English
  model honestly.
- Identification is 27% on short glosses in the weakest language;
  code-switch detection is poor (8/100 boundaries).
- TTS is not verified live on a small VM — the 1.9 GB model cannot
  load there. CI proves it on a 16 GB runner.
- No real cloud brain has been called — the HTTP brain was proven only
  against a local mock endpoint (header + body shape verified);
  a real key now works, but that live call is the owner's step.
- Live microphone/speaker capture exists (`live listen` / `talk` /
  `converse`, `GET /v1/audio/devices`) but is proven only through
  a virtual audio rig on this VM, with frame drops on 2 cores —
  real mic/speaker proof still needs a machine with audio hardware.
- No WASM build verified. Speech-to-speech, music generation, and audio
  separation are implemented but untested without weights.

## Consent rule (VoiceDNA)

Voice cloning tests use synthetic reference audio or bundled test WAVs
only. `enrollFromPath` refuses any other path, and there is no code
path that accepts a real person's recording.

## License

MIT — see [LICENSE](LICENSE).
