# SANDO Audio — OneAPI Reference (Phase 5)

Zig 0.17.1. Version `0.5.0`. OneAPI is the single HTTP contract for
SANDO Audio: every capability the library has — inference, language,
conversation, models — is reachable over the same routes, with the
same error shape, from any language. The server is `sando-audio serve`
(`src/server.zig`, contract in `src/oneapi.zig`).

Start it:

```sh
./zig-out/bin/sando-audio serve [--config config/sando.toml] \
  [--host 127.0.0.1] [--port 8080] [--max-sessions 32] \
  [--data-dir <datasets>]
```

`--data-dir` points at the language dataset directory (the
`datasets/` folder with one JSON file per language). Without it the
language endpoints that need real entries (`vocab`, `pronounce`)
answer `asr_unavailable`; `identify` still works (marker-based) and
`route` still answers (it says when no model exists).

## Auth

`SANDO_API_KEY` (environment only — never a flag, never a file).
When set, every `/v1/*` route requires
`Authorization: Bearer <key>` and answers `401 unauthorized`
otherwise. When unset, the server runs in **open dev mode** and says
so at startup. The WebUI at `GET /` is always public (it has its own
key box). Comparison is fixed-length; there is no per-user auth, no
token issuance, no scopes.

## Errors

Every error is JSON with HTTP status:

```json
{"error": {"code": "session_not_found", "message": "no conversation with that id"}}
```

| code | status | meaning |
| --- | --- | --- |
| `bad_request` | 400 | malformed JSON, missing field, unknown language code, bad task/kind |
| `unauthorized` | 401 | missing or wrong API key |
| `not_found` | 404 | unknown route, unknown model name, unknown language dataset |
| `method_not_allowed` | 405 | method the API does not serve |
| `too_large` | 413 | JSON body over 64 KiB, WAV body over 8 MiB |
| `model_not_found` | 404 | no such model file / name |
| `model_loaded` | 409 | refusing to remove/replace a loaded model |
| `registry_full` | 409 | model registry is full |
| `asr_unavailable` | 503 | no ASR model / ASR cannot load or run |
| `tts_unavailable` | 503 | no TTS model / TTS model does not fit in RAM |
| `engine_unavailable` | 503 | no engine configured |
| `session_not_found` | 404 | no conversation with that id |
| `session_full` | 409 | session cap reached and nothing evictable (unused today: oldest evicts) |
| `internal` | 500 | anything else |

## Endpoints

### Meta

`GET /v1/health` → `{"status":"ok","version":"0.5.0","phase":5,"auth":false}`

`GET /v1/version` →
`{"version":"0.5.0","audio_cpp_linked":true,"tasks":["vad","asr","diar","sep","gen","tts","clon","vc","s2s","align","vdes","spk","svc","midi","turn","wake","cls"]}`

`GET /v1/metrics` →
`{"uptime_ms":12319,"total_requests":14,"sessions":0,"asr":{"count":2,"p50_ms":1112,"p95_ms":1112},"last_error":"tts_unavailable","routes":[{"route":"GET /v1/health","count":1}, ...]}`.
Per-route counts collapse ids (`POST /v1/conversation/:id/ask`), so
cardinality stays bounded. ASR percentiles are over the last 64
latencies; null until the first ASR run.

`GET /` → the static WebUI (health / identify / conversation /
models / metrics, with an API-key box). No JavaScript framework, no
build step, no external requests.

### Models (ModelHub)

`GET /v1/models` →
`{"models":[{"name":"moonshine-small","kind":"stt","file":"models/moonshine-streaming-small-q8_0.gguf","loaded":true,"size_bytes":300622464}, ...]}`.
Listed from the config; `loaded` is the live registry state;
`size_bytes` is 0 when the file is absent (e.g. silero-vad, which
has no weights on disk).

`POST /v1/models/install` `{"path":"/tmp/m.gguf","name":"m","kind":"stt"}` → 201
`{"name":"m","kind":"stt","file":"models/m.gguf","size_bytes":300622464,"loaded":false}`.
Installs a model from a local file **on the server's machine** — the
engine never downloads weights. `.gguf` is stt/tts, `.onnx` is vad
only; anything else is 400. A manifest sidecar
`models/<name>.json` is written with sha256/size/source/installed_ms.
Refuses when a loaded model with that name already exists (409).

`DELETE /v1/models/<name>` → `{"deleted":true}`. Refuses a loaded
model (409). A model installed by an earlier process is removed via
its manifest even though the in-memory registry never saw it.

CLI equivalents: `sando-audio models install <path> [--name n]
[--kind stt|tts|vad]` and `sando-audio models remove <name>`.
Measured: installing the 300 MB Moonshine file takes ~33 s on this
VM (copy + SHA-256 in one streaming pass).

### Languages (Phase 4)

`GET /v1/languages` → `{"languages":[{"code":"en","name":"English","status":"supported","script":"Latin","asr_model":"moonshine-small","tts_available":false}, ...]}` — 11 languages.

`POST /v1/language/identify` `{"text":"Hello, how are you doing today?"}` →
`{"language":"en","name":"English","confidence":1,"scored":3,"tokens":6}`.
Marker-based, no model. Measured on a real multilingual dataset: 76.9%
identification accuracy (846/1,100); the weakest language only 27% —
most attested entries are 3-word glosses with no strong marker.

`POST /v1/language/vocab` `{"word":"hello","language":"en"}` → real
cited entries (`id`, `side`, `input`, `response`,
`standard_english`, `source`) from the dataset, max 8. Needs
`--data-dir`, else `asr_unavailable`.

`POST /v1/language/pronounce` `{"word":"hello","language":"en"}` →
`{"word":"hello","form":"...","meaning":"...","id":"...","syllables":[...],"heuristic":true,"source":"..."}`.
Syllables are a heuristic split unless attested. Needs `--data-dir`.

`POST /v1/language/route` `{"text":"Bonjour, comment ça va?"}` →
`{"language":"fr","confidence":1,"asr":"none","report":"language: fr — asr: none, fallback moonshine-small (...)"}`.
Honest about a missing ASR model for the language: the fallback is
English Moonshine, and the report says the transcript is partial.

### Conversations (Phase 3)

`POST /v1/conversation` `{"language":"en","voice":"v1"}` → 201
`{"id":"fbcab9760c625bbd","language":"en","voice":"v1","turns":0}`.
Unknown codes are 400.
Sessions are in-memory, capped at `--max-sessions` (default 32);
the oldest evicts when the cap is hit. The brain behind the
server's ask endpoint is the configured brain: the server talks
to the `[brain]` endpoint when `SANDO_BRAIN_API_KEY` is set in
the environment (or a `.env` file in the run directory) OR the
`[brain] url` differs from the local-Ollama default
(`http://127.0.0.1:11434/v1/chat/completions`); otherwise it
answers from the local mock brain. A key alone selects HTTP even
at the default URL; a non-default URL alone selects HTTP even
without a key. The same selection — and the same sessions — back
the `/v1/stream` duplex endpoint, so a streamed turn uses the
same brain as an ask.

`POST /v1/conversation/<id>/ask` `{"text":"hello"}` →
`{"id":"...","transcript":"hello","reply":"Hey! Good to hear you. What's going on?","asr":"skipped","brain":"ran","brain_note":null,"tts":"unavailable","pulse":"skipped","pulse_note":null,"pulse_context":null,"barged_in":false,"turns":2,"partial_reply":null,"interrupt_text":null}`.

`brain` is the brain leg: `"ran"` when the configured brain
answered, `"unavailable"` when the configured HTTP brain failed
mid-turn (unreachable, 401, bad SSE, ...) and the local mock
brain answered instead — the reply is the mock's, and
`brain_note` says so plainly, e.g. `"brain failed
(ConnectionRefused) — answered from the local mock brain"`. The
turn still returns 200; the engine never claims the real brain
answered when it did not. `brain_note` is `null` when the
configured brain answered.

When the turn asks something knowledge-needing and Pulse is on, the ask goes to Pulse first and the answer rides in the brain's prompt: `pulse` is `"ran"` with `pulse_note` like `"Pulse: 2 sources, confidence 0.82"` and `pulse_context` carrying the formatted knowledge the brain saw. When Pulse is unreachable or has nothing on the question, `pulse` is `"unavailable"`, `pulse_note` says so plainly, and the turn still runs without knowledge — the engine never fakes an answer. `pulse` is `"skipped"` when Pulse is disabled or the turn is not a question. Pulse is configured in the `[pulse]` section of `config/sando.toml` (`url`, default `http://127.0.0.1:9000`; `enabled`, default `true`) and the brain in `[brain]` (`url`, default the local Ollama chat-completions endpoint; `model`, default `"local"`; `temperature`, default `0.7`; `max_tokens`, optional — omitted when unset so the server default applies). `converse` accepts `--pulse-url`, `--no-pulse`, `--brain-url`, `--brain-model`, `--brain-temperature`, `--brain-max-tokens` for one run. The brain key is never in the file: set `SANDO_BRAIN_API_KEY` in the environment, or drop it in a `.env` file in the run directory (real environment wins over `.env`). The brain sends the session's system prompt as a real `{"role":"system",...}` message first, then the turn as the `user` message.
`asr`/`brain`/`tts` are leg statuses (`skipped`/`ran`/`unavailable`
for text turns; `tts` is `unavailable` on this VM).

`GET /v1/conversation/<id>` → `{"id":"...","language":"en","voice":"v1","turns":[{"role":"user","text":"hello"},{"role":"assistant","text":"..."}]}`.

`GET /v1/conversations` → `{"sessions":[{"id":"...","language":"en","voice":"v1","turns":2}]}`.

`DELETE /v1/conversation/<id>` → `{"deleted":true}`; a second GET
is 404 `session_not_found`.

### Inference (Phase 2)

`POST /v1/infer?task=asr[&language=en]` with a WAV body →
`{"task":"asr","model":"moonshine_asr","text":"Hello, this is sandos speaking.","language":"en","latency_ms":5977}`.
First call includes model load (~6 s); warmed calls ~1.1 s.
Recorded in metrics (count + p50/p95). 503 `asr_unavailable` when
no ASR model can load.

`POST /v1/infer?task=vad` with a WAV body →
`{"task":"vad","source":"energy","segments":[{"start_s":1,"end_s":2.3}]}`.
Energy fallback (no silero weights on disk); `source` says so.

`POST /v1/infer?task=tts[&language=en]` with `{"text":"..."}` (or
`?text=...`) → raw `audio/wav` bytes on success. On this VM it is
503 `tts_unavailable`: `tts model qwen3-tts-0.6b is 1898 MB but only
672 MB is free — this machine cannot load it`. The size check runs
before any load, and the message carries the measured numbers.

Unknown `task` is 400. WAV bodies are capped at 8 MiB (413);
JSON bodies at 64 KiB.

### Streaming & live (added 2026-12-02)

`POST /v1/infer?task=asr&mode=streaming` with a WAV body →
NDJSON lines (`partial` / `vad` / `final`); time-to-first-result is
recorded in metrics. Moonshine emits no partial transcripts, so the
first result is the full inference time (measured 2,849 ms on this
VM).

`POST /v1/infer?task=tts&mode=streaming` with `{"text":"..."}` →
raw PCM16 audio streamed per chunk. Qwen3-TTS is a final-result
backend, so with this model the audio arrives as one block at the
end; incremental chunks flow if a future backend emits them.

`POST /v1/conversation/<id>/interrupt` →
`{"interrupted":true,"discarded":N}`; unknown id is 404. Stops the
TTS worker and flushes the output ring; the partial reply stays in
history.

`GET /v1/stream` upgrades to a WebSocket (RFC 6455, stdlib — no
library). Binary s16 PCM (24 kHz mono, ≤ 4 KB frames) in; JSON
(`ready` / `partial` / `final` / `reply` / `interrupted` / `error`)
plus binary s16 PCM TTS audio out. Text JSON controls: `text`,
`interrupt`, `close`. A `reply` message carries the turn result
— `transcript`, `reply`, the `asr` / `brain` / `tts` leg
statuses, `brain_note` (null unless the configured HTTP brain
failed and the local mock brain answered instead — same rule as
`/ask`), `barged_in`, and `partial_reply`. A plain GET without
the upgrade is an honest 400. One request per connection still
applies to the HTTP routes; the WebSocket is the long-lived
connection.

`GET /v1/audio/devices` →
`{"device":"alsa","has_alsa":true,"sample_rate":24000,"channels":1,"frame_ms":10,"target_latency_ms":50}`.
Reports `null_device` when no audio backend is present.

All four SDKs cover every endpoint above — `interrupt`,
`audioDevices`, streaming infer, and the WebSocket stream — with
no new dependencies (see SDKs below).

## SDKs

| SDK | Path | Notes |
| --- | --- | --- |
| C | `sdk/c/sando_audio.h` (engine, 26 `sando_*` exports) + `sdk/c/sando_client.h` / `sdk/c/sando_client.c` (HTTP + WebSocket client, POSIX sockets only) | The engine API covers engine/version/config/inference/streaming/conversation/language in-process. The HTTP client covers every OneAPI endpoint, including `interrupt`, `audioDevices`, streaming ASR (chunked NDJSON) + streaming TTS (raw PCM), and a raw-socket WebSocket client (`sando_ws_*`, SHA-1 in-file). Only plain http://. Examples: `examples/c/converse.c` (engine), `examples/c/http_talk.c` (HTTP client, doubles as the live check) |
| JS/TS | `sdk/js/sando.mjs` | `SandoClient` (fetch, Node 18+). New-endpoint coverage: `interrupt`, `audioDevices`, `inferAsrStreaming` + `readNdjson`, `inferTtsStreaming`, `connectStream` (global WebSocket). Example: `examples/js/talk.mjs` |
| Python | `sdk/python/sando.py` | `SandoClient` (urllib, stdlib only). New-endpoint coverage: `interrupt`, `audio_devices`, `stream_asr_events` / `infer_asr_streaming`, `infer_tts_streaming`, `SandoStream` (minimal raw-socket WebSocket, stdlib only). Example: `examples/python/talk.py` |
| Zig | `src/client.zig` (`sando.client`) | `Client` (std.http.Client) + `Stream` (raw-socket WebSocket: SHA-1 + base64 from the stdlib — Zig 0.17.1's http client has no WebSocket support). Every endpoint, including `interrupt`, `audioDevices`, streaming ASR (NDJSON via `NdjsonLines`) + streaming TTS, and the WebSocket. Only plain http://. Example + live check: `examples/zig/client_check.zig` |

**Browser WebSocket auth (JS only):** a browser WebSocket cannot
set an `Authorization` header, so `connectStream()` works in a
browser only when the server runs in open dev mode (no
`SANDO_API_KEY`). In Node, when the client was constructed with
an apiKey, the key is sent on the upgrade when the runtime
supports WebSocket headers. The C, Python, and Zig WebSocket
clients are raw-socket clients and CAN set the header, so they
work with a keyed server too.

Rust/Go: **not shipped** — neither toolchain exists on this VM
(`rustc`/`go` absent, re-verified 2026-12-03) and writing them
blind, without building and testing them here, would ship
unverified code. The C header is the interop path for those
languages today.

## Library, C API, plugins (Phases 1–4, unchanged by Phase 5)

The library (`src/root.zig`, `libsando.a`) still exports every
module (`hardware`, `memory`, `config`, `audiocpp`, `runtime`,
`models`, `plugin`, `engine`, `audio`, `c_api`, `cli`, `doctor`,
`bench`, `streaming`, `vad`, `audiosense`, `voicedna`, `cache`,
`reflex`, `brain`, `conversation`, `language`, `vocabulary`,
`pronunciation`, `adaptive_ear`, `languageforge`, `evaluate`,
`oneapi`, `server`, `client`). The C API (`src/c_api.zig`, 26 exports, header
`sdk/c/sando_audio.h`) covers engine/version/config/inference/
streaming/conversation/language. The network half of the C SDK is
separate: `sdk/c/sando_client.h` / `sando_client.c` is a standalone
HTTP + WebSocket client (no `libsando.a` needed) covering every
OneAPI endpoint. The Zig SDK's network half is `src/client.zig`
(`sando.client`). The plugin ABI (`src/plugin.zig`)
loads `.so` descriptors; `examples/plugins/` has the passthrough
sample.

## What OneAPI does NOT do (honest gaps)

- **No WebRTC, telephony/SIP, distributed inference, load
  balancing, cloud hosting, voice marketplace, business/calling
  agents, AI video voice, or game NPC voices.** All explicitly out
  of Phase 5; the server is a local dev server, not a production
  deployment (see `docs/DEPLOY.md`).
- **No real cloud LLM calls.** The HTTP brain is proven against
  a local mock endpoint only (unit tests + a live server check
  against a mock endpoint on this VM); a real key works now
  (`SANDO_BRAIN_API_KEY` in the environment or a `.env` file),
  but no real cloud call has been made from this VM yet — that
  live test is the owner's step.
- **TTS and some ASR models do not run on this VM** (see the 503s
  above). The API reports that instead of simulating it.
- **Sessions and jobs are in-memory.** A restart forgets
  conversations; there is no persistence, no queue, no retry.
- **Install uses the source file's basename** for the destination,
  so two different files with the same basename collide in
  `models/`. Pass `--name` / `"name"` to disambiguate the registry
  entry; the file itself still takes the basename.
