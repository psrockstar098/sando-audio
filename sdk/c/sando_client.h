/* sando_client.h — HTTP + WebSocket client for the SANDO Audio OneAPI.
 *
 * This is the network half of the C SDK. The engine half
 * (sdk/c/sando_audio.h, libsando.a) drives models in-process; this
 * file talks to a running `sando-audio serve` over HTTP, so a C
 * program gets every endpoint the JS/Python SDKs have — including
 * the ones the engine API cannot express: interrupt, audio
 * devices, streaming inference, and the full-duplex WebSocket.
 *
 * Stdlib + POSIX sockets only. No libcurl, no OpenSSL: the
 * WebSocket handshake hashes with the SHA-1 in sando_client.c.
 * Only plain http:// (ws://) is supported — the server is
 * local-first, and TLS is out of scope for this client.
 *
 *   cc main.c sdk/c/sando_client.c -o main
 *
 * Ownership: every function returning `char *` hands you an owned
 * string — free it with sando_client_free(). Byte buffers from
 * sando_http_tts / sando_http_tts_streaming / sando_ws_recv are
 * owned too; free them with free(). A NULL return means failure —
 * see sando_http_last_error() / sando_http_status().
 *
 * Error bodies: on a non-2xx status the client parses the server's
 * {"error": {"code", "message"}} when present, so last_error()
 * reports e.g. "404 session_not_found: ..." rather than a bare
 * status. TTS honestly reports 503 tts_unavailable when the model
 * does not fit in RAM — the client surfaces it, never fakes audio.
 */
#ifndef SANDO_CLIENT_H
#define SANDO_CLIENT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sando_http sando_http_t;
typedef struct sando_ws sando_ws_t;

/* Create a client for a base URL like "http://127.0.0.1:8080".
 * api_key may be NULL (open dev mode). Only http:// is accepted.
 * NULL on failure (bad URL, https URL). */
sando_http_t *sando_http_create(const char *base_url, const char *api_key);
void sando_http_destroy(sando_http_t *c);

/* Human-readable detail for the most recent failure on this
 * client, e.g. "404 session_not_found: unknown conversation".
 * Static per-client string, never NULL. */
const char *sando_http_last_error(sando_http_t *c);
/* HTTP status of the most recent request (0 = no request yet, or
 * a transport failure before any status arrived). */
int sando_http_status(sando_http_t *c);

/* Free a string returned as owned by any sando_http_* function. */
void sando_client_free(char *s);

/* One raw request. `body` may be NULL (no body); `body_len` is its
 * byte length. `content_type` may be NULL (defaults to
 * application/json when a body is present). Returns the response
 * body (owned, NUL-terminated; binary bodies are NUL-terminated
 * too but use sando_http_request_bin for their length). NULL on
 * transport failure or non-2xx status. */
char *sando_http_request(sando_http_t *c, const char *method,
                         const char *path, const void *body,
                         size_t body_len, const char *content_type);
/* Like sando_http_request, but returns the raw body bytes and
 * length (for WAV / PCM responses). Returns 0 on success, -1 on
 * failure. */
int sando_http_request_bin(sando_http_t *c, const char *method,
                           const char *path, const void *body,
                           size_t body_len, const char *content_type,
                           unsigned char **out, size_t *out_len);

/* --- meta --- */
char *sando_http_health(sando_http_t *c);
char *sando_http_version(sando_http_t *c);
char *sando_http_metrics(sando_http_t *c);
char *sando_http_models(sando_http_t *c);

/* --- languages --- */
char *sando_http_languages(sando_http_t *c);
char *sando_http_identify(sando_http_t *c, const char *text);
char *sando_http_vocab(sando_http_t *c, const char *word,
                       const char *language);
char *sando_http_pronounce(sando_http_t *c, const char *word,
                           const char *language);
char *sando_http_route(sando_http_t *c, const char *text);

/* --- conversations --- */
char *sando_http_create_conversation(sando_http_t *c,
                                     const char *language,
                                     const char *voice);
char *sando_http_list_conversations(sando_http_t *c);
char *sando_http_get_conversation(sando_http_t *c, const char *id);
char *sando_http_ask(sando_http_t *c, const char *id, const char *text);
/* Stop the turn in flight and flush the queued output audio.
 * Returns {"id", "interrupted": true, "discarded": N}; unknown id
 * is a 404 (NULL return, status 404). */
char *sando_http_interrupt(sando_http_t *c, const char *id);
char *sando_http_delete_conversation(sando_http_t *c, const char *id);

/* --- live audio ---
 * Returns {"device", "has_alsa", "sample_rate", "channels",
 * "frame_ms", "target_latency_ms"}; "null_device" when the server
 * has no audio backend. */
char *sando_http_audio_devices(sando_http_t *c);

/* --- inference --- */
/* wav: bytes of a WAV file. Returns the ASR result JSON
 * { task, model, text, language, latency_ms }. */
char *sando_http_infer_asr(sando_http_t *c, const unsigned char *wav,
                           size_t wav_len, const char *language);
/* Returns { task: "vad", source: "energy", segments: [...] }. */
char *sando_http_infer_vad(sando_http_t *c, const unsigned char *wav,
                           size_t wav_len);
/* TTS: writes the raw WAV bytes into out/out_len. Returns 0 on
 * success, -1 with status 503 tts_unavailable when the model does
 * not fit in RAM. */
int sando_http_infer_tts(sando_http_t *c, const char *text,
                         const char *language, unsigned char **out,
                         size_t *out_len);
/* Streaming ASR: NDJSON text ({"type":"partial"|"vad"|"final"})
 * as one owned string; split it on newlines and parse each line.
 * Moonshine emits no partials, so the first event is the final
 * transcript after the full inference time. */
char *sando_http_infer_asr_streaming(sando_http_t *c,
                                     const unsigned char *wav,
                                     size_t wav_len,
                                     const char *language);
/* Streaming TTS: raw PCM16 bytes (s16le, 24 kHz mono) into
 * out/out_len. Qwen3-TTS is a final-result backend, so the audio
 * arrives as one block. 503 tts_unavailable when the model does
 * not fit. */
int sando_http_infer_tts_streaming(sando_http_t *c, const char *text,
                                   const char *language,
                                   unsigned char **out, size_t *out_len);

/* --- ModelHub --- */
/* Install a model from a local file path ON THE SERVER's machine.
 * The engine never downloads weights. `name` may be NULL. */
char *sando_http_install_model(sando_http_t *c, const char *path,
                               const char *name, const char *kind);
char *sando_http_remove_model(sando_http_t *c, const char *name);

/* --- full-duplex WebSocket (GET /v1/stream) ---
 * Minimal raw-socket client, stdlib only. Unlike a browser
 * WebSocket, this CAN set the Authorization header, so it works
 * with a keyed server too. Server messages: {"type": "ready",
 * "conversation_id"}, {"type": "partial"|"final", "text"},
 * {"type": "reply", ...}, {"type": "interrupted", "discarded"},
 * {"type": "error", "message"}; binary frames are s16 PCM
 * (24 kHz mono, 10 ms = 480 bytes). The client sends binary PCM
 * audio and JSON controls. */
sando_ws_t *sando_ws_connect(sando_http_t *c);
void sando_ws_destroy(sando_ws_t *ws);

/* Send s16le 24 kHz mono audio (samples = int16 count). Split
 * into <= 4 KB frames. Returns 0 on success, -1 on failure. */
int sando_ws_send_audio(sando_ws_t *ws, const short *pcm,
                        size_t samples);
int sando_ws_send_text(sando_ws_t *ws, const char *text);
int sando_ws_interrupt(sando_ws_t *ws);
int sando_ws_close(sando_ws_t *ws);

typedef enum {
    SANDO_WS_JSON,   /* *json_out holds an owned JSON string */
    SANDO_WS_AUDIO,  /* audio_out/audio_len hold owned s16le PCM */
    SANDO_WS_CLOSE   /* server closed; no payload */
} sando_ws_kind_t;

/* Block for one server message. Returns 0 on success (kind set),
 * -1 on transport failure. Server pings are answered with a pong
 * automatically. */
int sando_ws_recv(sando_ws_t *ws, sando_ws_kind_t *kind,
                  char **json_out, unsigned char **audio_out,
                  size_t *audio_len);

#ifdef __cplusplus
}
#endif

#endif /* SANDO_CLIENT_H */
