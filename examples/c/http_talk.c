/* http_talk.c — C SDK example + live check: talk to Sando over the
 * OneAPI with the HTTP client (sdk/c/sando_client.h).
 *
 * Start the server first (from the repo root):
 *   ./zig-out/bin/sando-audio serve --port 8080
 * Then:
 *   cc -Wall -Wextra -I sdk/c examples/c/http_talk.c sdk/c/sando_client.c -o /tmp/http_talk
 *   SANDO_URL=http://127.0.0.1:8080 /tmp/http_talk
 * With a key (when the server was started with SANDO_API_KEY set):
 *   SANDO_URL=http://127.0.0.1:8080 SANDO_API_KEY=<redacted> /tmp/http_talk
 *
 * Every check prints PASS/FAIL and the program exits non-zero on
 * the first failure, so it doubles as the C client's live test.
 * TTS is expected to answer 503 tts_unavailable on a small VM
 * (2 GB model) — that counts as PASS: the honest 503, surfaced.
 * vocab/pronounce need a dataset dir (--data-dir); without one
 * the server answers 503 and that counts as PASS too.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sando_client.h"

static sando_http_t *http;
static int failures = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (cond) {                                                          \
            printf("PASS " __VA_ARGS__);                                     \
            printf("\n");                                                    \
        } else {                                                             \
            printf("FAIL " __VA_ARGS__);                                     \
            printf("  (last_error: %s, status: %d)\n",                       \
                   sando_http_last_error(http), sando_http_status(http));    \
            failures++;                                                      \
            return 1;                                                        \
        }                                                                    \
    } while (0)

/* Does haystack contain needle? */
static int contains(const char *haystack, const char *needle) {
    return haystack && needle && strstr(haystack, needle) != NULL;
}

/* Pull the string value of "id" out of a {"id": "..."} body. */
static char *extract_id(const char *json) {
    const char *p = strstr(json, "\"id\"");
    if (!p) return NULL;
    p = strchr(p, ':');
    if (!p) return NULL;
    while (*++p == ' ' || *p == '"') {
        if (*p == '"') {
            p++;
            break;
        }
    }
    const char *end = strchr(p, '"');
    if (!end) return NULL;
    char *id = malloc((size_t)(end - p) + 1);
    memcpy(id, p, (size_t)(end - p));
    id[end - p] = '\0';
    return id;
}

static unsigned char *read_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc((size_t)n + 1);
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(buf);
        return NULL;
    }
    fclose(f);
    buf[n] = '\0';
    *len_out = (size_t)n;
    return buf;
}

int main(void) {
    const char *url = getenv("SANDO_URL");
    if (!url) url = "http://127.0.0.1:8080";
    http = sando_http_create(url, getenv("SANDO_API_KEY"));
    if (!http) {
        fprintf(stderr, "bad base URL: %s\n", url);
        return 1;
    }

    char *s;

    s = sando_http_health(http);
    CHECK(s && contains(s, "\"ok\""), "health: %s", s ? s : "(null)");
    sando_client_free(s);

    s = sando_http_version(http);
    CHECK(s && contains(s, "0.5.0"), "version: %s", s ? s : "(null)");
    sando_client_free(s);

    s = sando_http_models(http);
    CHECK(s && contains(s, "moonshine-small"), "models list moonshine-small");
    sando_client_free(s);

    s = sando_http_languages(http);
    CHECK(s && contains(s, "kq"), "languages list kq");
    sando_client_free(s);

    s = sando_http_metrics(http);
    CHECK(s && contains(s, "total_requests"), "metrics");
    sando_client_free(s);

    s = sando_http_audio_devices(http);
    CHECK(s && contains(s, "sample_rate"), "audio devices: %s", s ? s : "(null)");
    sando_client_free(s);

    s = sando_http_identify(http, "They fini fool we pekin them.");
    CHECK(s && contains(s, "\"kq\""), "identify kq: %s", s ? s : "(null)");
    sando_client_free(s);

    s = sando_http_route(http, "hello");
    CHECK(s && contains(s, "language"), "route: %s", s ? s : "(null)");
    sando_client_free(s);

    /* vocab/pronounce need a dataset dir; a 503 there is the
     * server's honest answer, not a client failure. */
    s = sando_http_vocab(http, "hello", "kq");
    if (s) {
        CHECK(contains(s, "hello") || contains(s, "word"), "vocab: %s", s);
        sando_client_free(s);
    } else {
        CHECK(sando_http_status(http) == 503, "vocab honest 503 (no dataset dir)");
    }
    s = sando_http_pronounce(http, "hello", "kq");
    if (s) {
        CHECK(1, "pronounce: %s", s);
        sando_client_free(s);
    } else {
        CHECK(sando_http_status(http) == 503, "pronounce honest 503 (no dataset dir)");
    }

    s = sando_http_create_conversation(http, "en-lr", "v1");
    CHECK(s && contains(s, "\"id\""), "create conversation: %s", s ? s : "(null)");
    char *id = extract_id(s);
    sando_client_free(s);
    CHECK(id != NULL, "conversation id extracted");

    s = sando_http_ask(http, id, "hello");
    CHECK(s && contains(s, "Hey!"), "ask reply: %s", s ? s : "(null)");
    sando_client_free(s);

    s = sando_http_interrupt(http, id);
    CHECK(s && contains(s, "\"interrupted\":true"), "interrupt: %s", s ? s : "(null)");
    sando_client_free(s);

    s = sando_http_interrupt(http, "does-not-exist-0123456789");
    CHECK(s == NULL && sando_http_status(http) == 404, "interrupt unknown id 404");

    s = sando_http_get_conversation(http, id);
    CHECK(s && contains(s, "\"turns\""), "get conversation");
    sando_client_free(s);

    s = sando_http_list_conversations(http);
    CHECK(s && contains(s, id), "list conversations");
    sando_client_free(s);

    s = sando_http_delete_conversation(http, id);
    CHECK(s && contains(s, "\"deleted\":true"), "delete conversation");
    sando_client_free(s);
    free(id);

    size_t wav_len = 0;
    unsigned char *wav = read_file("examples/test-tone.wav", &wav_len);
    if (!wav) wav = read_file("/home/hatch/workspace/sando-audio/examples/test-tone.wav", &wav_len);
    CHECK(wav != NULL, "test-tone.wav loaded (%zu bytes)", wav_len);

    s = sando_http_infer_vad(http, wav, wav_len);
    CHECK(s && contains(s, "\"vad\""), "vad: %s", s ? s : "(null)");
    sando_client_free(s);

    s = sando_http_infer_asr(http, wav, wav_len, "en");
    CHECK(s && contains(s, "\"task\":\"asr\""), "asr: %s", s ? s : "(null)");
    sando_client_free(s);

    s = sando_http_infer_asr_streaming(http, wav, wav_len, "en");
    CHECK(s && contains(s, "\"type\":\"final\""), "asr streaming final: %s", s ? s : "(null)");
    sando_client_free(s);

    unsigned char *pcm = NULL;
    size_t pcm_len = 0;
    int rc = sando_http_infer_tts_streaming(http, "Hello Sando", "en", &pcm, &pcm_len);
    if (rc == 0) {
        CHECK(pcm_len > 0, "tts streaming bytes: %zu", pcm_len);
        free(pcm);
    } else {
        CHECK(sando_http_status(http) == 503, "tts streaming honest 503 tts_unavailable");
    }
    rc = sando_http_infer_tts(http, "Hello Sando", "en", &pcm, &pcm_len);
    if (rc == 0) {
        CHECK(pcm_len > 0, "tts wav bytes: %zu", pcm_len);
        free(pcm);
    } else {
        CHECK(sando_http_status(http) == 503, "tts honest 503 tts_unavailable");
    }
    free(wav);

    s = sando_http_install_model(http, "/nonexistent/model.gguf", "nope", "stt");
    CHECK(s == NULL && sando_http_status(http) == 404, "install bad path 404 model_not_found");

    s = sando_http_remove_model(http, "nope");
    CHECK(s == NULL && sando_http_status(http) == 404, "remove unknown model 404");

    /* WebSocket: ready -> text -> final -> reply. */
    sando_ws_t *ws = sando_ws_connect(http);
    CHECK(ws != NULL, "websocket connect");
    sando_ws_kind_t kind;
    char *json = NULL;
    unsigned char *audio = NULL;
    size_t audio_len = 0;
    int saw_ready = 0, saw_reply = 0;
    int guard = 0;
    while (guard++ < 20 && !saw_reply) {
        if (sando_ws_recv(ws, &kind, &json, &audio, &audio_len) != 0) break;
        if (kind == SANDO_WS_JSON && json) {
            printf("  ws: %s\n", json);
            if (contains(json, "\"ready\"")) {
                saw_ready = 1;
                CHECK(sando_ws_send_text(ws, "hello over the wire") == 0, "ws send text");
            }
            if (contains(json, "\"reply\"")) saw_reply = 1;
            sando_client_free(json);
            json = NULL;
        } else if (kind == SANDO_WS_AUDIO) {
            printf("  ws: audio %zu bytes\n", audio_len);
            free(audio);
            audio = NULL;
        } else if (kind == SANDO_WS_CLOSE) {
            break;
        }
    }
    CHECK(saw_ready && saw_reply, "websocket ready + reply");
    CHECK(sando_ws_close(ws) == 0, "websocket close");
    sando_ws_destroy(ws);

    sando_http_destroy(http);
    printf(failures ? "C LIVE: %d FAILURES\n" : "C LIVE DONE\n", failures);
    return failures ? 1 : 0;
}
