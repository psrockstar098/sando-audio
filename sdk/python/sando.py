# sando.py — Python client for the SANDO Audio OneAPI.
#
# Stdlib only (urllib). No dependencies.
#
#   from sando import SandoClient
#   sando = SandoClient("http://127.0.0.1:8080", api_key=None)
#   conv = sando.create_conversation("en-lr")
#   turn = sando.ask(conv["id"], "hello")
#   print(turn["reply"])
#
# The server is local-first: it binds 127.0.0.1 by default. When a
# SANDO_API_KEY is set on the server, every /v1/* call needs it
# (Authorization: Bearer <key>); without a key the server runs in
# open dev mode. TTS and Koloqua ASR honestly report as unavailable
# on machines that cannot run them — the client surfaces the 503,
# it never fakes a result.

import base64
import hashlib
import json
import os
import socket
import struct
import urllib.error
import urllib.parse
import urllib.request


class SandoError(Exception):
    """An error answer from the OneAPI (or a transport failure)."""

    def __init__(self, status, code, message):
        super().__init__(message or code or "HTTP %s" % status)
        self.status = status
        self.code = code
        self.message = message


class SandoClient:
    def __init__(self, base_url="http://127.0.0.1:8080", api_key=None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _headers(self, content_type="application/json"):
        headers = {}
        if content_type:
            headers["Content-Type"] = content_type
        if self.api_key:
            headers["Authorization"] = "Bearer %s" % self.api_key
        return headers

    def _fetch(self, method, path, body=None, raw_body=None, content_type="application/json"):
        """One request. Returns (content_type, payload_bytes)."""
        url = self.base_url + path
        data = None
        if raw_body is not None:
            data = raw_body
        elif body is not None:
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, method=method,
                                     headers=self._headers(content_type))
        try:
            with urllib.request.urlopen(req, timeout=120) as res:
                return res.headers.get_content_type(), res.read()
        except urllib.error.HTTPError as e:
            payload = e.read()
            try:
                data = json.loads(payload)
                err = data.get("error") or {}
                code = err.get("code") if isinstance(err, dict) else err
                message = err.get("message") if isinstance(err, dict) else None
            except (ValueError, AttributeError):
                code, message = None, payload.decode("utf-8", "replace")
            raise SandoError(e.code, code, message) from None
        except urllib.error.URLError as e:
            raise SandoError(0, "connection_failed", str(e.reason)) from None

    def request(self, method, path, body=None, raw_body=None, content_type="application/json"):
        content_type, payload = self._fetch(method, path, body, raw_body, content_type)
        if content_type == "audio/wav":
            return payload
        return json.loads(payload) if payload else None

    def request_raw(self, method, path, body=None, raw_body=None, content_type="application/json"):
        """Like request(), but returns the raw response bytes instead
        of parsing JSON — for NDJSON and raw PCM streams."""
        _, payload = self._fetch(method, path, body, raw_body, content_type)
        return payload

    # --- meta ---
    def health(self):
        return self.request("GET", "/v1/health")

    def version(self):
        return self.request("GET", "/v1/version")

    def metrics(self):
        return self.request("GET", "/v1/metrics")

    def models(self):
        return self.request("GET", "/v1/models")

    # --- languages (Phase 4) ---
    def languages(self):
        return self.request("GET", "/v1/languages")

    def identify(self, text):
        return self.request("POST", "/v1/language/identify", {"text": text})

    def vocab(self, word, language="kq"):
        return self.request("POST", "/v1/language/vocab", {"word": word, "language": language})

    def pronounce(self, word, language="kq"):
        return self.request("POST", "/v1/language/pronounce", {"word": word, "language": language})

    def route(self, text):
        return self.request("POST", "/v1/language/route", {"text": text})

    # --- conversations (Phase 3, mock brain only over HTTP) ---
    def create_conversation(self, language="en-lr", voice="v1"):
        return self.request("POST", "/v1/conversation", {"language": language, "voice": voice})

    def list_conversations(self):
        return self.request("GET", "/v1/conversations")

    def get_conversation(self, conv_id):
        return self.request("GET", "/v1/conversation/%s" % urllib.parse.quote(conv_id))

    def ask(self, conv_id, text):
        return self.request("POST", "/v1/conversation/%s/ask" % urllib.parse.quote(conv_id),
                            {"text": text})

    # Stop the turn in flight and flush the queued output audio.
    # No body. Returns {"id", "interrupted": true, "discarded": N}.
    # Unknown id raises SandoError 404.
    def interrupt(self, conv_id):
        return self.request("POST", "/v1/conversation/%s/interrupt" % urllib.parse.quote(conv_id))

    def delete_conversation(self, conv_id):
        return self.request("DELETE", "/v1/conversation/%s" % urllib.parse.quote(conv_id))

    # --- live audio (2026-12-02) ---
    # What the server sees: {"device", "has_alsa", "sample_rate",
    # "channels", "frame_ms", "target_latency_ms"}. "null_device"
    # when the server has no audio backend.
    def audio_devices(self):
        return self.request("GET", "/v1/audio/devices")

    # --- inference (Phase 2) ---
    # wav_bytes: bytes of a WAV file. Returns the ASR result
    # { task, model, text, language, latency_ms }.
    def infer_asr(self, wav_bytes, language="en"):
        path = "/v1/infer?task=asr&language=%s" % urllib.parse.quote(language)
        return self.request("POST", path, raw_body=wav_bytes, content_type="audio/wav")

    # Returns { task: "vad", source: "energy", segments: [...] }.
    def infer_vad(self, wav_bytes):
        return self.request("POST", "/v1/infer?task=vad", raw_body=wav_bytes,
                            content_type="audio/wav")

    # TTS returns raw WAV bytes. Raises SandoError 503 with code
    # "tts_unavailable" when the model does not fit in RAM.
    def infer_tts(self, text, language="en"):
        path = "/v1/infer?task=tts&language=%s" % urllib.parse.quote(language)
        return self.request("POST", path, {"text": text})

    # --- streaming inference (2026-12-02) ---
    # Streaming ASR: NDJSON lines ({"type": "partial"|"vad"|"final"}).
    # Yields parsed events as they arrive. Moonshine emits no
    # partials, so the first event is the final transcript after
    # the full inference time.
    def stream_asr_events(self, wav_bytes, language="en"):
        path = "/v1/infer?task=asr&mode=streaming&language=%s" % urllib.parse.quote(language)
        url = self.base_url + path
        req = urllib.request.Request(url, data=wav_bytes, method="POST",
                                     headers=self._headers("audio/wav"))
        try:
            with urllib.request.urlopen(req, timeout=120) as res:
                for line in res:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except ValueError:
                        continue
        except urllib.error.HTTPError as e:
            payload = e.read()
            try:
                data = json.loads(payload)
                err = data.get("error") or {}
                code = err.get("code") if isinstance(err, dict) else err
                message = err.get("message") if isinstance(err, dict) else None
            except (ValueError, AttributeError):
                code, message = None, payload.decode("utf-8", "replace")
            raise SandoError(e.code, code, message) from None
        except urllib.error.URLError as e:
            raise SandoError(0, "connection_failed", str(e.reason)) from None

    # Collect streaming ASR into a list of parsed events.
    def infer_asr_streaming(self, wav_bytes, language="en"):
        return list(self.stream_asr_events(wav_bytes, language))

    # Streaming TTS: raw PCM16 bytes (s16le, 24 kHz mono), one
    # chunk per synthesis piece. Qwen3-TTS is a final-result
    # backend, so the audio arrives as one block.
    def infer_tts_streaming(self, text, language="en"):
        path = "/v1/infer?task=tts&mode=streaming&language=%s" % urllib.parse.quote(language)
        return self.request_raw("POST", path, {"text": text})

    # --- full-duplex WebSocket (2026-12-02) ---
    # Minimal raw-socket client for GET /v1/stream (stdlib only).
    # Unlike a browser WebSocket, this CAN set the Authorization
    # header, so it works with a keyed server too.
    def connect_stream(self):
        return SandoStream(self)

    # --- ModelHub (Phase 5) ---
    # Install a model from a local file path ON THE SERVER's machine.
    # The engine never downloads weights.
    def install_model(self, path, name=None, kind="stt"):
        return self.request("POST", "/v1/models/install",
                            {"path": path, "name": name, "kind": kind})

    def remove_model(self, name):
        return self.request("DELETE", "/v1/models/%s" % urllib.parse.quote(name))


class SandoStream:
    """Minimal WebSocket client for GET /v1/stream (stdlib only).

    Server messages: {"type": "ready", "conversation_id"},
    {"type": "partial"|"final", "text"}, {"type": "reply", ...},
    {"type": "interrupted", "discarded"},
    {"type": "error", "message"}; binary frames are s16 PCM
    (24 kHz mono, 10 ms = 480 bytes). The client sends binary
    PCM audio and JSON controls. Only ws:// is supported (the
    server is local-first); an https base URL raises SandoError.
    Unlike a browser WebSocket, this CAN set the Authorization
    header, so it works with a keyed server too.
    """

    GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    def __init__(self, client, timeout=120):
        url = urllib.parse.urlparse(client.base_url)
        if url.scheme not in ("http", "ws"):
            raise SandoError(0, "unsupported_scheme",
                             "SandoStream needs a ws:// (http) base URL")
        host = url.hostname or "127.0.0.1"
        port = url.port or 80
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        lines = [
            "GET /v1/stream HTTP/1.1",
            "Host: %s:%d" % (host, port),
            "Upgrade: websocket",
            "Connection: Upgrade",
            "Sec-WebSocket-Key: %s" % key,
            "Sec-WebSocket-Version: 13",
        ]
        if client.api_key:
            lines.append("Authorization: Bearer %s" % client.api_key)
        lines += ["", ""]
        self.sock.sendall("\r\n".join(lines).encode("ascii"))
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise SandoError(0, "connection_failed", "server closed the upgrade")
            head += chunk
        # The server sends the first frame right after the 101
        # headers, often in the same TCP segment — keep any bytes
        # past the header split for the frame parser instead of
        # dropping them (dropping them loses the ready message and
        # the next read blocks forever).
        head, _, rest = head.partition(b"\r\n\r\n")
        self._buf = bytearray(rest)
        head = head.decode("latin-1")
        status = head.split("\r\n", 1)[0]
        if "101" not in status:
            raise SandoError(0, "websocket_failed", status)
        accept = None
        for line in head.split("\r\n")[1:]:
            if line.lower().startswith("sec-websocket-accept:"):
                accept = line.split(":", 1)[1].strip()
        expect = base64.b64encode(
            hashlib.sha1((key + self.GUID).encode("ascii")).digest()).decode("ascii")
        if accept != expect:
            raise SandoError(0, "websocket_failed", "bad Sec-WebSocket-Accept")
        self._frag = bytearray()
        self._frag_opcode = None
        self.closed = False

    def _send_frame(self, opcode, payload):
        mask = os.urandom(4)
        n = len(payload)
        head = bytearray([0x80 | opcode])
        if n < 126:
            head.append(0x80 | n)
        elif n < 65536:
            head.append(0x80 | 126)
            head += struct.pack(">H", n)
        else:
            head.append(0x80 | 127)
            head += struct.pack(">Q", n)
        head += mask
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(head) + masked)

    def send_audio(self, pcm_bytes):
        """Send s16le 24 kHz mono audio, in <= 4 KB frames."""
        for i in range(0, len(pcm_bytes), 4096):
            self._send_frame(0x2, pcm_bytes[i:i + 4096])

    def send_text(self, text):
        self._send_frame(0x1, json.dumps({"type": "text", "text": text}).encode("utf-8"))

    def interrupt(self):
        self._send_frame(0x1, b'{"type": "interrupt"}')

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self._send_frame(0x8, b"")
            self.sock.close()
        except OSError:
            pass

    def _recv_exact(self, n):
        buf = bytearray()
        while len(buf) < n:
            if self._buf:
                take = min(n - len(buf), len(self._buf))
                buf += self._buf[:take]
                del self._buf[:take]
                continue
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise SandoError(0, "connection_failed", "server closed the socket")
            buf += chunk
        return bytes(buf)

    def recv_event(self):
        """Block for one server message. Returns ("json", dict),
        ("audio", bytes), or ("close", None). Server pings are
        answered with a pong automatically. Raises socket.timeout
        when nothing arrives within the timeout."""
        while True:
            head = self._recv_exact(2)
            fin = head[0] & 0x80
            opcode = head[0] & 0x0F
            length = head[1] & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if head[1] & 0x80 else None
            payload = self._recv_exact(length)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if opcode == 0x9:  # ping -> pong
                self._send_frame(0xA, payload)
                continue
            if opcode == 0x8:
                self.closed = True
                return ("close", None)
            if opcode == 0x0:  # continuation
                self._frag += payload
                if fin:
                    data = bytes(self._frag)
                    op = self._frag_opcode
                    self._frag = bytearray()
                    self._frag_opcode = None
                    return self._deliver(op, data)
                continue
            if not fin:
                self._frag = bytearray(payload)
                self._frag_opcode = opcode
                continue
            return self._deliver(opcode, payload)

    def _deliver(self, opcode, payload):
        if opcode == 0x1:
            try:
                return ("json", json.loads(payload))
            except ValueError:
                return ("json", {"type": "error",
                                 "message": "unparsable server message"})
        if opcode == 0x2:
            return ("audio", payload)
        return ("json", {"type": "error",
                         "message": "unknown opcode %d" % opcode})
