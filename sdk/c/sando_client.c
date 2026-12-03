/* sando_client.c — HTTP + WebSocket client for the SANDO Audio OneAPI.
 *
 * POSIX sockets + libc only. See sando_client.h for the API and the
 * ownership rules. Only plain http:// is supported; https is
 * refused rather than silently downgraded.
 */
#define _POSIX_C_SOURCE 200809L

#include "sando_client.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netdb.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define SANDO_TIMEOUT_S 120
#define SANDO_WS_GUID "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

struct sando_http {
    char *host;
    int port;
    char *api_key; /* NULL when open dev mode */
    char err[512];
    int status;
};

static void set_err(sando_http_t *c, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->err, sizeof(c->err), fmt, ap);
    va_end(ap);
}

/* --- small helpers --- */

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) abort();
    return p;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = xmalloc(n);
    memcpy(p, s, n);
    return p;
}

static char *xstrndup(const char *s, size_t n) {
    char *p = xmalloc(n + 1);
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

/* JSON-escape s into a fresh buffer (quotes, backslashes, control
 * chars). Returned string is NOT wrapped in quotes. */
static char *json_escape(const char *s) {
    size_t cap = strlen(s) * 2 + 1, len = 0;
    char *out = xmalloc(cap);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        char tmp[8];
        int n = 0;
        switch (*p) {
        case '"': n = snprintf(tmp, sizeof(tmp), "\\\""); break;
        case '\\': n = snprintf(tmp, sizeof(tmp), "\\\\"); break;
        case '\n': n = snprintf(tmp, sizeof(tmp), "\\n"); break;
        case '\r': n = snprintf(tmp, sizeof(tmp), "\\r"); break;
        case '\t': n = snprintf(tmp, sizeof(tmp), "\\t"); break;
        case '\b': n = snprintf(tmp, sizeof(tmp), "\\b"); break;
        case '\f': n = snprintf(tmp, sizeof(tmp), "\\f"); break;
        default:
            if (*p < 0x20) n = snprintf(tmp, sizeof(tmp), "\\u%04x", *p);
            else { tmp[0] = (char)*p; tmp[1] = '\0'; n = 1; }
        }
        if (len + (size_t)n + 1 > cap) {
            cap = (cap + (size_t)n) * 2;
            out = realloc(out, cap);
            if (!out) abort();
        }
        memcpy(out + len, tmp, (size_t)n);
        len += (size_t)n;
    }
    out[len] = '\0';
    return out;
}

/* Percent-encode a path segment (everything except unreserved). */
static char *url_encode(const char *s) {
    static const char hex[] = "0123456789ABCDEF";
    size_t cap = strlen(s) * 3 + 1, len = 0;
    char *out = xmalloc(cap);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (isalnum(*p) || *p == '-' || *p == '_' || *p == '.' || *p == '~') {
            out[len++] = (char)*p;
        } else {
            out[len++] = '%';
            out[len++] = hex[*p >> 4];
            out[len++] = hex[*p & 0xF];
        }
    }
    out[len] = '\0';
    return out;
}

/* --- SHA-1 (FIPS 180-1, for the WebSocket handshake only) --- */

typedef struct {
    uint32_t h[5];
    uint64_t len;
    unsigned char buf[64];
    size_t buflen;
} sha1_ctx;

static uint32_t rol32(uint32_t v, int n) { return (v << n) | (v >> (32 - n)); }

static void sha1_block(sha1_ctx *c, const unsigned char *p) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)p[i * 4] << 24) | ((uint32_t)p[i * 4 + 1] << 16) |
               ((uint32_t)p[i * 4 + 2] << 8) | (uint32_t)p[i * 4 + 3];
    for (int i = 16; i < 80; i++)
        w[i] = rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = c->h[0], b = c->h[1], d = c->h[3], e = c->h[4], f, k, tmp;
    uint32_t cc = c->h[2];
    for (int i = 0; i < 80; i++) {
        if (i < 20) { f = (b & cc) | (~b & d); k = 0x5A827999; }
        else if (i < 40) { f = b ^ cc ^ d; k = 0x6ED9EBA1; }
        else if (i < 60) { f = (b & cc) | (b & d) | (cc & d); k = 0x8F1BBCDC; }
        else { f = b ^ cc ^ d; k = 0xCA62C1D6; }
        tmp = rol32(a, 5) + f + e + k + w[i];
        e = d; d = cc; cc = rol32(b, 30); b = a; a = tmp;
    }
    c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d; c->h[4] += e;
}

static void sha1_init(sha1_ctx *c) {
    c->h[0] = 0x67452301; c->h[1] = 0xEFCDAB89; c->h[2] = 0x98BADCFE;
    c->h[3] = 0x10325476; c->h[4] = 0xC3D2E1F0;
    c->len = 0; c->buflen = 0;
}

static void sha1_update(sha1_ctx *c, const unsigned char *data, size_t len) {
    c->len += len;
    while (len) {
        size_t take = 64 - c->buflen;
        if (take > len) take = len;
        memcpy(c->buf + c->buflen, data, take);
        c->buflen += take;
        data += take;
        len -= take;
        if (c->buflen == 64) { sha1_block(c, c->buf); c->buflen = 0; }
    }
}

static void sha1_final(sha1_ctx *c, unsigned char out[20]) {
    uint64_t bits = c->len * 8;
    unsigned char pad = 0x80;
    sha1_update(c, &pad, 1);
    unsigned char zero = 0;
    while (c->buflen != 56) sha1_update(c, &zero, 1);
    unsigned char lenbuf[8];
    for (int i = 0; i < 8; i++) lenbuf[i] = (unsigned char)(bits >> (56 - 8 * i));
    /* Feed the length without counting it: update() would grow len,
     * but only buflen matters now (56 -> 64 triggers the block). */
    memcpy(c->buf + c->buflen, lenbuf, 8);
    sha1_block(c, c->buf);
    for (int i = 0; i < 5; i++) {
        out[i * 4] = (unsigned char)(c->h[i] >> 24);
        out[i * 4 + 1] = (unsigned char)(c->h[i] >> 16);
        out[i * 4 + 2] = (unsigned char)(c->h[i] >> 8);
        out[i * 4 + 3] = (unsigned char)c->h[i];
    }
}

static void sha1(const unsigned char *data, size_t len, unsigned char out[20]) {
    sha1_ctx c;
    sha1_init(&c);
    sha1_update(&c, data, len);
    sha1_final(&c, out);
}

static char *base64_encode(const unsigned char *data, size_t len) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char *out = xmalloc(((len + 2) / 3) * 4 + 1);
    size_t o = 0;
    for (size_t i = 0; i < len; i += 3) {
        size_t rem = len - i;
        uint32_t v = (uint32_t)data[i] << 16;
        if (rem > 1) v |= (uint32_t)data[i + 1] << 8;
        if (rem > 2) v |= data[i + 2];
        out[o++] = tbl[(v >> 18) & 63];
        out[o++] = tbl[(v >> 12) & 63];
        out[o++] = rem > 1 ? tbl[(v >> 6) & 63] : '=';
        out[o++] = rem > 2 ? tbl[v & 63] : '=';
    }
    out[o] = '\0';
    return out;
}

/* --- socket helpers --- */

static int set_timeouts(int fd) {
    struct timeval tv = { .tv_sec = SANDO_TIMEOUT_S, .tv_usec = 0 };
    if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0) return -1;
    if (setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0) return -1;
    return 0;
}

static int connect_host(sando_http_t *c) {
    char portstr[16];
    snprintf(portstr, sizeof(portstr), "%d", c->port);
    struct addrinfo hints = { .ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM };
    struct addrinfo *res = NULL;
    if (getaddrinfo(c->host, portstr, &hints, &res) != 0) {
        set_err(c, "connection_failed: cannot resolve %s", c->host);
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        if (set_timeouts(fd) != 0) { close(fd); fd = -1; continue; }
        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) set_err(c, "connection_failed: cannot connect to %s:%d", c->host, c->port);
    return fd;
}

static int send_all(int fd, const void *buf, size_t len) {
    const char *p = buf;
    while (len) {
        ssize_t n = send(fd, p, len, 0);
        if (n <= 0) return -1;
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

/* Buffered reader over a socket (bytes past the header split stay
 * buffered — the server often sends the first WS frame in the same
 * segment as the 101 headers, and dropping it loses the message). */
typedef struct {
    int fd;
    unsigned char buf[8192];
    size_t len, pos;
} reader_t;

static int reader_fill(reader_t *r) {
    if (r->pos < r->len) return 0;
    ssize_t n = recv(r->fd, r->buf, sizeof(r->buf), 0);
    if (n <= 0) return -1;
    r->len = (size_t)n;
    r->pos = 0;
    return 0;
}

/* Read exactly n bytes (or -1). */
static int reader_exact(reader_t *r, void *out, size_t n) {
    unsigned char *p = out;
    while (n) {
        if (reader_fill(r) != 0) return -1;
        size_t avail = r->len - r->pos;
        size_t take = avail < n ? avail : n;
        memcpy(p, r->buf + r->pos, take);
        r->pos += take;
        p += take;
        n -= take;
    }
    return 0;
}

/* Read one byte; -1 on EOF/error. */
static int reader_byte(reader_t *r) {
    if (reader_fill(r) != 0) return -1;
    return r->buf[r->pos++];
}

/* --- client lifecycle --- */

sando_http_t *sando_http_create(const char *base_url, const char *api_key) {
    if (!base_url || strncmp(base_url, "http://", 7) != 0) return NULL;
    const char *rest = base_url + 7;
    if (*rest == '\0') return NULL;
    sando_http_t *c = xmalloc(sizeof(*c));
    memset(c, 0, sizeof(*c));
    c->port = 80;
    const char *slash = strchr(rest, '/');
    size_t hostlen = slash ? (size_t)(slash - rest) : strlen(rest);
    const char *colon = memchr(rest, ':', hostlen);
    if (colon) {
        c->host = xstrndup(rest, (size_t)(colon - rest));
        c->port = atoi(colon + 1);
        if (c->port <= 0 || c->port > 65535) { free(c->host); free(c); return NULL; }
    } else {
        c->host = xstrndup(rest, hostlen);
    }
    if (api_key && *api_key) c->api_key = xstrdup(api_key);
    snprintf(c->err, sizeof(c->err), "no error");
    return c;
}

void sando_http_destroy(sando_http_t *c) {
    if (!c) return;
    free(c->host);
    free(c->api_key);
    free(c);
}

const char *sando_http_last_error(sando_http_t *c) {
    return c ? c->err : "no error";
}

int sando_http_status(sando_http_t *c) {
    return c ? c->status : 0;
}

void sando_client_free(char *s) {
    free(s);
}

/* --- response parsing --- */

/* Extract the string value of "key" from a flat JSON object body.
 * Returns a fresh string or NULL. Good enough for the server's
 * {"error": {"code": "...", "message": "..."}} shape. */
static char *json_string_field(const char *body, const char *key) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(body, pat);
    if (!p) return NULL;
    p = strchr(p + strlen(pat), ':');
    if (!p) return NULL;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '"') return NULL;
    p++;
    const char *end = p;
    while (*end && (*end != '"' || *(end - 1) == '\\')) end++;
    return xstrndup(p, (size_t)(end - p));
}

/* Read the header block (up to \r\n\r\n) into a fresh buffer.
 * Returns NULL on failure. Any bytes already read past the split
 * are left in r for the body reader. */
static char *read_headers(sando_http_t *c, reader_t *r) {
    size_t cap = 8192, len = 0;
    char *head = xmalloc(cap + 1);
    while (1) {
        int b = reader_byte(r);
        if (b < 0) { free(head); set_err(c, "connection_failed: server closed the response"); return NULL; }
        if (len + 2 > cap) { cap *= 2; head = realloc(head, cap + 1); if (!head) abort(); }
        head[len++] = (char)b;
        head[len] = '\0';
        if (len >= 4 && memcmp(head + len - 4, "\r\n\r\n", 4) == 0) break;
        if (len >= cap) { free(head); set_err(c, "connection_failed: response headers too large"); return NULL; }
    }
    return head;
}

static const char *header_value(const char *head, const char *name) {
    size_t nlen = strlen(name);
    for (const char *p = head; *p; p++) {
        if ((p == head || (p[-1] == '\n')) && strncasecmp(p, name, nlen) == 0 && p[nlen] == ':') {
            p += nlen + 1;
            while (*p == ' ' || *p == '\t') p++;
            return p;
        }
        p = strchr(p, '\n');
        if (!p) break;
    }
    return NULL;
}

static int header_long(const char *head, const char *name, long *out) {
    const char *v = header_value(head, name);
    if (!v) return 0;
    char *end = NULL;
    long n = strtol(v, &end, 10);
    if (end == v) return 0;
    *out = n;
    return 1;
}

/* Read one chunked body. `head` is the header block (already read).
 * Returns 0 with out/out_len set, -1 on failure. */
static int read_body(sando_http_t *c, reader_t *r, const char *head,
                     unsigned char **out, size_t *out_len) {
    size_t cap = 65536, len = 0;
    unsigned char *body = xmalloc(cap + 1);
    long clen = -1;
    int chunked = 0;
    const char *te = header_value(head, "Transfer-Encoding");
    if (te && strncasecmp(te, "chunked", 7) == 0) chunked = 1;
    if (!chunked) header_long(head, "Content-Length", &clen);

    if (chunked) {
        while (1) {
            /* chunk-size line */
            char line[64];
            size_t li = 0;
            while (1) {
                int b = reader_byte(r);
                if (b < 0) goto fail;
                if (b == '\n') break;
                if (b != '\r' && li + 1 < sizeof(line)) line[li++] = (char)b;
            }
            line[li] = '\0';
            long chunk = strtol(line, NULL, 16);
            if (chunk < 0) goto fail;
            if (chunk == 0) {
                /* Trailer: lines up to the blank line (usually
                 * just the blank line itself). */
                while (1) {
                    size_t tl = 0;
                    char tline[256];
                    int b;
                    while ((b = reader_byte(r)) >= 0) {
                        if (b == '\n') break;
                        if (b != '\r' && tl + 1 < sizeof(tline)) tline[tl++] = (char)b;
                    }
                    if (b < 0) goto fail;
                    if (tl == 0) break;
                }
                break;
            }
            if (len + (size_t)chunk + 1 > cap) {
                while (len + (size_t)chunk + 1 > cap) cap *= 2;
                body = realloc(body, cap + 1);
                if (!body) abort();
            }
            if (reader_exact(r, body + len, (size_t)chunk) != 0) goto fail;
            len += (size_t)chunk;
            /* trailing CRLF */
            unsigned char crlf[2];
            if (reader_exact(r, crlf, 2) != 0) goto fail;
        }
    } else if (clen >= 0) {
        if (len + (size_t)clen + 1 > cap) {
            cap = len + (size_t)clen + 1;
            body = realloc(body, cap + 1);
            if (!body) abort();
        }
        if (reader_exact(r, body + len, (size_t)clen) != 0) goto fail;
        len += (size_t)clen;
    } else {
        /* No length: read until the server closes. */
        while (1) {
            if (reader_fill(r) != 0) break;
            size_t avail = r->len - r->pos;
            if (len + avail + 1 > cap) {
                while (len + avail + 1 > cap) cap *= 2;
                body = realloc(body, cap + 1);
                if (!body) abort();
            }
            memcpy(body + len, r->buf + r->pos, avail);
            len += avail;
            r->pos += avail;
        }
    }
    body[len] = '\0';
    *out = body;
    *out_len = len;
    return 0;
fail:
    free(body);
    set_err(c, "connection_failed: truncated response body");
    return -1;
}

/* Core request. Returns 0 on 2xx with body set, -1 otherwise. */
static int do_request(sando_http_t *c, const char *method, const char *path,
                      const void *body, size_t body_len, const char *content_type,
                      unsigned char **out, size_t *out_len, int *status_out) {
    c->status = 0;
    int fd = connect_host(c);
    if (fd < 0) return -1;
    reader_t r = { .fd = fd, .len = 0, .pos = 0 };

    /* Request line + headers (always Content-Length; the server
     * rejects chunked request bodies). */
    size_t req_cap = strlen(method) + strlen(path) + strlen(c->host) + 512 +
                     (c->api_key ? strlen(c->api_key) : 0) + body_len;
    char *req = xmalloc(req_cap);
    int n = snprintf(req, req_cap,
                     "%s %s HTTP/1.1\r\nHost: %s:%d\r\nConnection: close\r\n",
                     method, path, c->host, c->port);
    if (c->api_key)
        n += snprintf(req + n, req_cap - (size_t)n, "Authorization: Bearer %s\r\n", c->api_key);
    if (body_len > 0 || body != NULL)
        n += snprintf(req + n, req_cap - (size_t)n, "Content-Type: %s\r\nContent-Length: %zu\r\n",
                      content_type ? content_type : "application/json", body_len);
    else
        n += snprintf(req + n, req_cap - (size_t)n, "Content-Length: 0\r\n");
    n += snprintf(req + n, req_cap - (size_t)n, "\r\n");
    if (send_all(fd, req, (size_t)n) != 0 ||
        (body_len > 0 && send_all(fd, body, body_len) != 0)) {
        free(req);
        close(fd);
        set_err(c, "connection_failed: send failed");
        return -1;
    }
    free(req);

    char *head = read_headers(c, &r);
    if (!head) { close(fd); return -1; }
    int status = 0;
    if (sscanf(head, "HTTP/%*d.%*d %d", &status) != 1) {
        free(head);
        close(fd);
        set_err(c, "connection_failed: bad status line");
        return -1;
    }
    c->status = status;
    if (status_out) *status_out = status;
    unsigned char *resp = NULL;
    size_t resp_len = 0;
    if (read_body(c, &r, head, &resp, &resp_len) != 0) {
        free(head);
        close(fd);
        return -1;
    }
    free(head);
    close(fd);
    if (status < 200 || status >= 300) {
        char *code = json_string_field((const char *)resp, "code");
        char *msg = json_string_field((const char *)resp, "message");
        if (code && msg) set_err(c, "%d %s: %s", status, code, msg);
        else if (code) set_err(c, "%d %s", status, code);
        else set_err(c, "%d %.*s", status, (int)(resp_len < 200 ? resp_len : 200), resp);
        free(code);
        free(msg);
        free(resp);
        return -1;
    }
    *out = resp;
    *out_len = resp_len;
    return 0;
}

char *sando_http_request(sando_http_t *c, const char *method, const char *path,
                         const void *body, size_t body_len, const char *content_type) {
    unsigned char *out = NULL;
    size_t len = 0;
    if (do_request(c, method, path, body, body_len, content_type, &out, &len, NULL) != 0)
        return NULL;
    return (char *)out;
}

int sando_http_request_bin(sando_http_t *c, const char *method, const char *path,
                           const void *body, size_t body_len, const char *content_type,
                           unsigned char **out, size_t *out_len) {
    return do_request(c, method, path, body, body_len, content_type, out, out_len, NULL);
}

/* --- endpoint wrappers --- */

/* Build a small JSON object {"k": "v", ...} from alternating
 * key/value pairs (values JSON-escaped). Pass NULL value to emit
 * null. Terminate the list with NULL. */
static char *json_obj(const char *first_key, ...) {
    size_t cap = 256, len = 0;
    char *out = xmalloc(cap);
    out[0] = '{'; out[1] = '\0'; len = 1;
    va_list ap;
    va_start(ap, first_key);
    const char *key = first_key;
    int first = 1;
    while (key) {
        const char *val = va_arg(ap, const char *);
        char *esc = val ? json_escape(val) : NULL;
        size_t need = strlen(key) + (esc ? strlen(esc) : 4) + 8;
        if (len + need + 2 > cap) {
            while (len + need + 2 > cap) cap *= 2;
            out = realloc(out, cap);
            if (!out) abort();
        }
        if (!first) out[len++] = ',';
        first = 0;
        len += (size_t)snprintf(out + len, cap - len, "\"%s\":", key);
        if (esc) len += (size_t)snprintf(out + len, cap - len, "\"%s\"", esc);
        else len += (size_t)snprintf(out + len, cap - len, "null");
        free(esc);
        key = va_arg(ap, const char *);
    }
    va_end(ap);
    if (len + 2 > cap) { cap = len + 2; out = realloc(out, cap); if (!out) abort(); }
    out[len++] = '}';
    out[len] = '\0';
    return out;
}

static char *get_json(sando_http_t *c, const char *path) {
    return sando_http_request(c, "GET", path, NULL, 0, NULL);
}

static char *post_json(sando_http_t *c, const char *path, const char *body) {
    return sando_http_request(c, "POST", path, body, strlen(body), "application/json");
}

char *sando_http_health(sando_http_t *c) { return get_json(c, "/v1/health"); }
char *sando_http_version(sando_http_t *c) { return get_json(c, "/v1/version"); }
char *sando_http_metrics(sando_http_t *c) { return get_json(c, "/v1/metrics"); }
char *sando_http_models(sando_http_t *c) { return get_json(c, "/v1/models"); }
char *sando_http_languages(sando_http_t *c) { return get_json(c, "/v1/languages"); }

char *sando_http_identify(sando_http_t *c, const char *text) {
    char *body = json_obj("text", text, NULL);
    char *res = post_json(c, "/v1/language/identify", body);
    free(body);
    return res;
}

char *sando_http_vocab(sando_http_t *c, const char *word, const char *language) {
    char *body = json_obj("word", word, "language", language ? language : "kq", NULL);
    char *res = post_json(c, "/v1/language/vocab", body);
    free(body);
    return res;
}

char *sando_http_pronounce(sando_http_t *c, const char *word, const char *language) {
    char *body = json_obj("word", word, "language", language ? language : "kq", NULL);
    char *res = post_json(c, "/v1/language/pronounce", body);
    free(body);
    return res;
}

char *sando_http_route(sando_http_t *c, const char *text) {
    char *body = json_obj("text", text, NULL);
    char *res = post_json(c, "/v1/language/route", body);
    free(body);
    return res;
}

char *sando_http_create_conversation(sando_http_t *c, const char *language, const char *voice) {
    char *body = json_obj("language", language ? language : "en-lr",
                          "voice", voice ? voice : "v1", NULL);
    char *res = post_json(c, "/v1/conversation", body);
    free(body);
    return res;
}

char *sando_http_list_conversations(sando_http_t *c) {
    return get_json(c, "/v1/conversations");
}

char *sando_http_get_conversation(sando_http_t *c, const char *id) {
    char *enc = url_encode(id);
    size_t n = strlen(enc) + 32;
    char *path = xmalloc(n);
    snprintf(path, n, "/v1/conversation/%s", enc);
    free(enc);
    char *res = get_json(c, path);
    free(path);
    return res;
}

char *sando_http_ask(sando_http_t *c, const char *id, const char *text) {
    char *enc = url_encode(id);
    size_t n = strlen(enc) + 32;
    char *path = xmalloc(n);
    snprintf(path, n, "/v1/conversation/%s/ask", enc);
    free(enc);
    char *body = json_obj("text", text, NULL);
    char *res = post_json(c, path, body);
    free(body);
    free(path);
    return res;
}

char *sando_http_interrupt(sando_http_t *c, const char *id) {
    char *enc = url_encode(id);
    size_t n = strlen(enc) + 32;
    char *path = xmalloc(n);
    snprintf(path, n, "/v1/conversation/%s/interrupt", enc);
    free(enc);
    char *res = sando_http_request(c, "POST", path, NULL, 0, NULL);
    free(path);
    return res;
}

char *sando_http_delete_conversation(sando_http_t *c, const char *id) {
    char *enc = url_encode(id);
    size_t n = strlen(enc) + 32;
    char *path = xmalloc(n);
    snprintf(path, n, "/v1/conversation/%s", enc);
    free(enc);
    char *res = sando_http_request(c, "DELETE", path, NULL, 0, NULL);
    free(path);
    return res;
}

char *sando_http_audio_devices(sando_http_t *c) {
    return get_json(c, "/v1/audio/devices");
}

char *sando_http_infer_asr(sando_http_t *c, const unsigned char *wav,
                           size_t wav_len, const char *language) {
    char *enc = url_encode(language ? language : "en");
    size_t n = strlen(enc) + 64;
    char *path = xmalloc(n);
    snprintf(path, n, "/v1/infer?task=asr&language=%s", enc);
    free(enc);
    char *res = sando_http_request(c, "POST", path, wav, wav_len, "audio/wav");
    free(path);
    return res;
}

char *sando_http_infer_vad(sando_http_t *c, const unsigned char *wav,
                           size_t wav_len) {
    return sando_http_request(c, "POST", "/v1/infer?task=vad", wav, wav_len, "audio/wav");
}

int sando_http_infer_tts(sando_http_t *c, const char *text,
                         const char *language, unsigned char **out,
                         size_t *out_len) {
    char *enc = url_encode(language ? language : "en");
    size_t n = strlen(enc) + 64;
    char *path = xmalloc(n);
    snprintf(path, n, "/v1/infer?task=tts&language=%s", enc);
    free(enc);
    char *body = json_obj("text", text, NULL);
    int rc = sando_http_request_bin(c, "POST", path, body, strlen(body),
                                    "application/json", out, out_len);
    free(body);
    free(path);
    return rc;
}

char *sando_http_infer_asr_streaming(sando_http_t *c,
                                     const unsigned char *wav,
                                     size_t wav_len,
                                     const char *language) {
    char *enc = url_encode(language ? language : "en");
    size_t n = strlen(enc) + 96;
    char *path = xmalloc(n);
    snprintf(path, n, "/v1/infer?task=asr&mode=streaming&language=%s", enc);
    free(enc);
    char *res = sando_http_request(c, "POST", path, wav, wav_len, "audio/wav");
    free(path);
    return res;
}

int sando_http_infer_tts_streaming(sando_http_t *c, const char *text,
                                   const char *language,
                                   unsigned char **out, size_t *out_len) {
    char *enc = url_encode(language ? language : "en");
    size_t n = strlen(enc) + 96;
    char *path = xmalloc(n);
    snprintf(path, n, "/v1/infer?task=tts&mode=streaming&language=%s", enc);
    free(enc);
    char *body = json_obj("text", text, NULL);
    int rc = sando_http_request_bin(c, "POST", path, body, strlen(body),
                                    "application/json", out, out_len);
    free(body);
    free(path);
    return rc;
}

char *sando_http_install_model(sando_http_t *c, const char *path,
                               const char *name, const char *kind) {
    char *body = json_obj("path", path, "name", name,
                          "kind", kind ? kind : "stt", NULL);
    char *res = post_json(c, "/v1/models/install", body);
    free(body);
    return res;
}

char *sando_http_remove_model(sando_http_t *c, const char *name) {
    char *enc = url_encode(name);
    size_t n = strlen(enc) + 32;
    char *path = xmalloc(n);
    snprintf(path, n, "/v1/models/%s", enc);
    free(enc);
    char *res = sando_http_request(c, "DELETE", path, NULL, 0, NULL);
    free(path);
    return res;
}

/* --- WebSocket client --- */

struct sando_ws {
    sando_http_t *http; /* borrowed */
    int fd;
    reader_t r;
    unsigned char *frag; /* accumulated fragmented payload */
    size_t frag_len, frag_cap;
    int frag_opcode;
    int closed;
};

/* 16 random bytes from /dev/urandom, base64-encoded. */
static char *ws_make_key(void) {
    unsigned char raw[16];
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f) return NULL;
    size_t got = fread(raw, 1, sizeof(raw), f);
    fclose(f);
    if (got != sizeof(raw)) return NULL;
    return base64_encode(raw, sizeof(raw));
}

static char *ws_expected_accept(const char *key) {
    size_t klen = strlen(key), glen = strlen(SANDO_WS_GUID);
    char *joined = xmalloc(klen + glen + 1);
    memcpy(joined, key, klen);
    memcpy(joined + klen, SANDO_WS_GUID, glen + 1);
    unsigned char digest[20];
    sha1((const unsigned char *)joined, klen + glen, digest);
    free(joined);
    return base64_encode(digest, sizeof(digest));
}

sando_ws_t *sando_ws_connect(sando_http_t *c) {
    int fd = connect_host(c);
    if (fd < 0) return NULL;
    char *key = ws_make_key();
    if (!key) { close(fd); set_err(c, "websocket_failed: no randomness for Sec-WebSocket-Key"); return NULL; }
    size_t req_cap = strlen(c->host) + strlen(key) + 512 + (c->api_key ? strlen(c->api_key) : 0);
    char *req = xmalloc(req_cap);
    int n = snprintf(req, req_cap,
                     "GET /v1/stream HTTP/1.1\r\nHost: %s:%d\r\n"
                     "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                     "Sec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n",
                     c->host, c->port, key);
    if (c->api_key)
        n += snprintf(req + n, req_cap - (size_t)n, "Authorization: Bearer %s\r\n", c->api_key);
    n += snprintf(req + n, req_cap - (size_t)n, "\r\n");
    if (send_all(fd, req, (size_t)n) != 0) {
        free(req); free(key); close(fd);
        set_err(c, "websocket_failed: upgrade send failed");
        return NULL;
    }
    free(req);
    reader_t r = { .fd = fd, .len = 0, .pos = 0 };
    char *head = read_headers(c, &r);
    if (!head) { free(key); close(fd); return NULL; }
    int status = 0;
    int ok = sscanf(head, "HTTP/%*d.%*d %d", &status) == 1 && status == 101;
    const char *accept = ok ? header_value(head, "Sec-WebSocket-Accept") : NULL;
    char *expect = ok ? ws_expected_accept(key) : NULL;
    /* header_value points into head; the value runs to end-of-line. */
    int accept_ok = 0;
    if (accept && expect) {
        size_t elen = strlen(expect);
        accept_ok = strncmp(accept, expect, elen) == 0 &&
                    (accept[elen] == '\r' || accept[elen] == '\n' || accept[elen] == '\0');
    }
    free(expect);
    free(key);
    if (!ok || !accept_ok) {
        free(head);
        close(fd);
        set_err(c, "websocket_failed: upgrade rejected (status %d)", status);
        return NULL;
    }
    free(head);
    sando_ws_t *ws = xmalloc(sizeof(*ws));
    memset(ws, 0, sizeof(*ws));
    ws->http = c;
    ws->fd = fd;
    ws->r = r;
    return ws;
}

void sando_ws_destroy(sando_ws_t *ws) {
    if (!ws) return;
    close(ws->fd);
    free(ws->frag);
    free(ws);
}

static int ws_send_frame(sando_ws_t *ws, int opcode, const unsigned char *payload, size_t len) {
    unsigned char mask[4];
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f) return -1;
    size_t got = fread(mask, 1, 4, f);
    fclose(f);
    if (got != 4) return -1;
    unsigned char head[10];
    size_t hlen = 0;
    head[hlen++] = (unsigned char)(0x80 | opcode);
    if (len < 126) {
        head[hlen++] = (unsigned char)(0x80 | len);
    } else if (len < 65536) {
        head[hlen++] = 0x80 | 126;
        head[hlen++] = (unsigned char)(len >> 8);
        head[hlen++] = (unsigned char)len;
    } else {
        head[hlen++] = 0x80 | 127;
        for (int i = 7; i >= 0; i--) head[hlen++] = (unsigned char)(len >> (8 * i));
    }
    memcpy(head + hlen, mask, 4);
    hlen += 4;
    if (send_all(ws->fd, head, hlen) != 0) return -1;
    /* Mask in 4 KB pieces so a long audio frame needs no copy. */
    unsigned char buf[4096];
    size_t off = 0;
    while (off < len) {
        size_t take = len - off < sizeof(buf) ? len - off : sizeof(buf);
        for (size_t i = 0; i < take; i++)
            buf[i] = (unsigned char)(payload[off + i] ^ mask[(off + i) % 4]);
        if (send_all(ws->fd, buf, take) != 0) return -1;
        off += take;
    }
    return 0;
}

int sando_ws_send_audio(sando_ws_t *ws, const short *pcm, size_t samples) {
    if (!ws || ws->closed) return -1;
    const unsigned char *bytes = (const unsigned char *)pcm;
    size_t total = samples * 2, off = 0;
    while (off < total) {
        size_t take = total - off < 4096 ? total - off : 4096;
        if (ws_send_frame(ws, 0x2, bytes + off, take) != 0) return -1;
        off += take;
    }
    return 0;
}

static int ws_send_json(sando_ws_t *ws, const char *json) {
    return ws_send_frame(ws, 0x1, (const unsigned char *)json, strlen(json));
}

int sando_ws_send_text(sando_ws_t *ws, const char *text) {
    if (!ws || ws->closed) return -1;
    char *esc = json_escape(text);
    size_t n = strlen(esc) + 32;
    char *msg = xmalloc(n);
    snprintf(msg, n, "{\"type\": \"text\", \"text\": \"%s\"}", esc);
    free(esc);
    int rc = ws_send_json(ws, msg);
    free(msg);
    return rc;
}

int sando_ws_interrupt(sando_ws_t *ws) {
    if (!ws || ws->closed) return -1;
    return ws_send_json(ws, "{\"type\": \"interrupt\"}");
}

int sando_ws_close(sando_ws_t *ws) {
    if (!ws || ws->closed) return -1;
    ws->closed = 1;
    int rc = ws_send_frame(ws, 0x8, NULL, 0);
    close(ws->fd);
    return rc;
}

/* Read one raw frame: opcode, FIN, payload (owned). Handles the
 * 126/127 length forms. Server frames are unmasked; a masked
 * frame is unmasked here anyway. */
static int ws_read_frame(sando_ws_t *ws, int *opcode, int *fin,
                         unsigned char **payload, size_t *plen) {
    unsigned char h[2];
    if (reader_exact(&ws->r, h, 2) != 0) return -1;
    *fin = (h[0] & 0x80) != 0;
    *opcode = h[0] & 0x0F;
    uint64_t len = h[1] & 0x7F;
    if (len == 126) {
        unsigned char ext[2];
        if (reader_exact(&ws->r, ext, 2) != 0) return -1;
        len = ((uint64_t)ext[0] << 8) | ext[1];
    } else if (len == 127) {
        unsigned char ext[8];
        if (reader_exact(&ws->r, ext, 8) != 0) return -1;
        len = 0;
        for (int i = 0; i < 8; i++) len = (len << 8) | ext[i];
    }
    unsigned char mask[4];
    int masked = (h[1] & 0x80) != 0;
    if (masked && reader_exact(&ws->r, mask, 4) != 0) return -1;
    if (len > (uint64_t)SIZE_MAX - 1) return -1;
    unsigned char *buf = xmalloc((size_t)len + 1);
    if (reader_exact(&ws->r, buf, (size_t)len) != 0) { free(buf); return -1; }
    if (masked)
        for (uint64_t i = 0; i < len; i++) buf[i] ^= mask[i % 4];
    buf[len] = '\0';
    *payload = buf;
    *plen = (size_t)len;
    return 0;
}

static int ws_deliver(sando_ws_t *ws, int opcode, unsigned char *payload,
                      size_t len, sando_ws_kind_t *kind, char **json_out,
                      unsigned char **audio_out, size_t *audio_len) {
    (void)ws;
    if (opcode == 0x1) {
        *kind = SANDO_WS_JSON;
        *json_out = (char *)payload;
        return 0;
    }
    if (opcode == 0x2) {
        *kind = SANDO_WS_AUDIO;
        *audio_out = payload;
        *audio_len = len;
        return 0;
    }
    free(payload);
    *kind = SANDO_WS_JSON;
    char *msg = xmalloc(64);
    snprintf(msg, 64, "{\"type\": \"error\", \"message\": \"unknown opcode %d\"}", opcode);
    *json_out = msg;
    return 0;
}

int sando_ws_recv(sando_ws_t *ws, sando_ws_kind_t *kind,
                  char **json_out, unsigned char **audio_out,
                  size_t *audio_len) {
    if (!ws || ws->closed) return -1;
    if (json_out) *json_out = NULL;
    if (audio_out) *audio_out = NULL;
    if (audio_len) *audio_len = 0;
    while (1) {
        int opcode = 0, fin = 0;
        unsigned char *payload = NULL;
        size_t len = 0;
        if (ws_read_frame(ws, &opcode, &fin, &payload, &len) != 0) {
            set_err(ws->http, "connection_failed: server closed the websocket");
            return -1;
        }
        if (opcode == 0x9) { /* ping -> pong */
            ws_send_frame(ws, 0xA, payload, len);
            free(payload);
            continue;
        }
        if (opcode == 0x8) { /* close */
            free(payload);
            ws->closed = 1;
            *kind = SANDO_WS_CLOSE;
            return 0;
        }
        if (opcode == 0x0) { /* continuation */
            if (ws->frag_len + len > ws->frag_cap) {
                ws->frag_cap = (ws->frag_len + len) * 2 + 64;
                ws->frag = realloc(ws->frag, ws->frag_cap);
                if (!ws->frag) abort();
            }
            memcpy(ws->frag + ws->frag_len, payload, len);
            ws->frag_len += len;
            free(payload);
            if (!fin) continue;
            int op = ws->frag_opcode;
            unsigned char *data = ws->frag;
            size_t dlen = ws->frag_len;
            ws->frag = NULL;
            ws->frag_len = ws->frag_cap = 0;
            return ws_deliver(ws, op, data, dlen, kind, json_out, audio_out, audio_len);
        }
        if (!fin) {
            free(ws->frag);
            ws->frag = payload;
            ws->frag_len = len;
            ws->frag_cap = len;
            ws->frag_opcode = opcode;
            continue;
        }
        return ws_deliver(ws, opcode, payload, len, kind, json_out, audio_out, audio_len);
    }
}
