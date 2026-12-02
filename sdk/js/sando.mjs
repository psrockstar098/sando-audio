// sando.mjs — JavaScript/TypeScript client for the SANDO Audio OneAPI.
//
// Stdlib only (global fetch, Node 18+ / browsers). No dependencies.
//
//   import { SandoClient } from "./sdk/js/sando.mjs";
//   const sando = new SandoClient("http://127.0.0.1:8080", process.env.SANDO_API_KEY);
//   const conv = await sando.createConversation("en-lr");
//   const turn = await sando.ask(conv.id, "hello");
//   console.log(turn.reply);
//
// The server is local-first: it binds 127.0.0.1 by default. When a
// SANDO_API_KEY is set on the server, every /v1/* call needs it
// (Authorization: Bearer <key>); without a key the server runs in
// open dev mode. TTS and Koloqua ASR honestly report as unavailable
// on machines that cannot run them — the client surfaces the 503,
// it never fakes a result.

export class SandoError extends Error {
  constructor(status, code, message) {
    super(message || code || `HTTP ${status}`);
    this.name = "SandoError";
    this.status = status;
    this.code = code;
  }
}

export class SandoClient {
  constructor(baseUrl = "http://127.0.0.1:8080", apiKey = null) {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.apiKey = apiKey || null;
  }

  headers(json = true) {
    const h = {};
    if (json) h["Content-Type"] = "application/json";
    if (this.apiKey) h["Authorization"] = `Bearer ${this.apiKey}`;
    return h;
  }

  async request(method, path, body = undefined, { rawBody = null, contentType = null } = {}) {
    const opts = { method, headers: this.headers(contentType !== "audio/wav") };
    if (rawBody !== null) {
      opts.body = rawBody;
      opts.headers["Content-Type"] = contentType || "application/octet-stream";
    } else if (body !== undefined) {
      opts.body = JSON.stringify(body);
    }
    const res = await fetch(`${this.baseUrl}${path}`, opts);
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = text;
    }
    if (!res.ok) {
      const errObj = data && typeof data === "object" ? data.error : null;
      const code = errObj && typeof errObj === "object" ? errObj.code : errObj;
      const msg = errObj && typeof errObj === "object" ? errObj.message : text;
      throw new SandoError(res.status, code, msg);
    }
    return data;
  }

  async rawRequest(method, path, body, contentType) {
    const headers = this.headers(false);
    if (contentType) headers["Content-Type"] = contentType;
    const res = await fetch(`${this.baseUrl}${path}`, {
      method,
      headers,
      body,
    });
    if (!res.ok) {
      const text = await res.text();
      let data = null;
      try {
        data = JSON.parse(text);
      } catch {
        data = null;
      }
      const errObj = data && typeof data === "object" ? data.error : null;
      const code = errObj && typeof errObj === "object" ? errObj.code : errObj;
      const msg = errObj && typeof errObj === "object" ? errObj.message : text;
      throw new SandoError(res.status, code, msg);
    }
    return res;
  }

  // --- meta ---
  health() {
    return this.request("GET", "/v1/health");
  }
  version() {
    return this.request("GET", "/v1/version");
  }
  metrics() {
    return this.request("GET", "/v1/metrics");
  }
  models() {
    return this.request("GET", "/v1/models");
  }

  // --- languages (Phase 4) ---
  languages() {
    return this.request("GET", "/v1/languages");
  }
  identify(text) {
    return this.request("POST", "/v1/language/identify", { text });
  }
  vocab(word, language = "kq") {
    return this.request("POST", "/v1/language/vocab", { word, language });
  }
  pronounce(word, language = "kq") {
    return this.request("POST", "/v1/language/pronounce", { word, language });
  }
  route(text) {
    return this.request("POST", "/v1/language/route", { text });
  }

  // --- conversations (Phase 3, mock brain only over HTTP) ---
  createConversation(language = "en-lr", voice = "v1") {
    return this.request("POST", "/v1/conversation", { language, voice });
  }
  listConversations() {
    return this.request("GET", "/v1/conversations");
  }
  getConversation(id) {
    return this.request("GET", `/v1/conversation/${encodeURIComponent(id)}`);
  }
  ask(id, text) {
    return this.request("POST", `/v1/conversation/${encodeURIComponent(id)}/ask`, { text });
  }
  // Stop the turn in flight and flush the queued output audio.
  // No body. Returns { id, interrupted: true, discarded: N }.
  // Unknown id throws SandoError 404.
  interrupt(id) {
    return this.request("POST", `/v1/conversation/${encodeURIComponent(id)}/interrupt`);
  }
  deleteConversation(id) {
    return this.request("DELETE", `/v1/conversation/${encodeURIComponent(id)}`);
  }

  // --- live audio (2026-12-02) ---
  // What the server sees: { device, has_alsa, sample_rate,
  // channels, frame_ms, target_latency_ms }. "null_device" when
  // the server has no audio backend.
  audioDevices() {
    return this.request("GET", "/v1/audio/devices");
  }

  // --- inference (Phase 2) ---
  // wavBytes: Uint8Array/ArrayBuffer of a WAV file. Returns the ASR
  // result { task, model, text, language, latency_ms }.
  async inferAsr(wavBytes, language = "en") {
    return this.request("POST", `/v1/infer?task=asr&language=${encodeURIComponent(language)}`, undefined, {
      rawBody: wavBytes,
      contentType: "audio/wav",
    });
  }
  // Returns { task: "vad", source: "energy", segments: [...] }.
  async inferVad(wavBytes) {
    return this.request("POST", "/v1/infer?task=vad", undefined, {
      rawBody: wavBytes,
      contentType: "audio/wav",
    });
  }
  // TTS returns raw WAV bytes (a Response). Throws SandoError 503
  // with code "tts_unavailable" when the model does not fit in RAM.
  async inferTts(text, language = "en") {
    const res = await this.rawRequest(
      "POST",
      `/v1/infer?task=tts&language=${encodeURIComponent(language)}`,
      JSON.stringify({ text }),
      "application/json",
    );
    return res.arrayBuffer();
  }

  // --- streaming inference (2026-12-02) ---
  // Streaming ASR: NDJSON lines ({type:"partial"|"vad"|"final"}).
  // Returns the Response so the caller can read lines as they
  // arrive; use readNdjson(response) to collect parsed events.
  // Moonshine emits no partials, so the first event is the final
  // transcript after the full inference time.
  async inferAsrStreaming(wavBytes, language = "en") {
    return this.rawRequest(
      "POST",
      `/v1/infer?task=asr&mode=streaming&language=${encodeURIComponent(language)}`,
      wavBytes,
      "audio/wav",
    );
  }
  // Collect NDJSON lines from a streaming response into parsed
  // events. For live reading, use the Response body directly.
  async readNdjson(response) {
    const text = await response.text();
    const events = [];
    for (const line of text.split("\n")) {
      const t = line.trim();
      if (!t) continue;
      try {
        events.push(JSON.parse(t));
      } catch {
        // Skip a truncated trailing line; the events before it
        // are complete.
      }
    }
    return events;
  }
  // Streaming TTS: raw PCM16 (s16le, 24 kHz mono) streamed per
  // chunk. Returns an ArrayBuffer of samples. Qwen3-TTS is a
  // final-result backend, so the audio arrives as one block.
  async inferTtsStreaming(text, language = "en") {
    const res = await this.rawRequest(
      "POST",
      `/v1/infer?task=tts&mode=streaming&language=${encodeURIComponent(language)}`,
      JSON.stringify({ text }),
      "application/json",
    );
    return res.arrayBuffer();
  }

  // --- full-duplex WebSocket (2026-12-02) ---
  // Global WebSocket (browsers, Node 21+). Server messages:
  // {type:"ready",conversation_id}, {type:"partial"|"final",text},
  // {type:"reply",...}, {type:"interrupted",discarded},
  // {type:"error",message}; binary frames are s16 PCM (24 kHz
  // mono, 10 ms = 480 bytes). The client sends binary PCM audio
  // and JSON controls. Auth: a browser WebSocket cannot set an
  // Authorization header, so this works when the server runs in
  // open dev mode (no SANDO_API_KEY). In Node, when the client
  // was constructed with an apiKey, the key is sent on the
  // upgrade when the runtime supports WebSocket headers.
  connectStream({ onJson, onAudio, onClose, onError } = {}) {
    const url = this.baseUrl.replace(/^http/, "ws") + "/v1/stream";
    let ws;
    if (this.apiKey && typeof process !== "undefined") {
      try {
        ws = new WebSocket(url, { headers: { Authorization: `Bearer ${this.apiKey}` } });
      } catch {
        ws = new WebSocket(url);
      }
    } else {
      ws = new WebSocket(url);
    }
    ws.binaryType = "arraybuffer";
    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") {
        try {
          if (onJson) onJson(JSON.parse(ev.data));
        } catch {
          if (onError) onError(new Error("unparsable server message"));
        }
      } else if (onAudio) {
        onAudio(new Int16Array(ev.data));
      }
    };
    if (onClose) ws.onclose = () => onClose();
    if (onError) ws.onerror = (ev) => onError(ev);
    return {
      ws,
      // pcm: Int16Array / ArrayBuffer / Uint8Array, s16le 24 kHz mono.
      sendAudio(pcm) {
        ws.send(pcm);
      },
      sendText(text) {
        ws.send(JSON.stringify({ type: "text", text }));
      },
      interrupt() {
        ws.send(JSON.stringify({ type: "interrupt" }));
      },
      close() {
        try {
          ws.send(JSON.stringify({ type: "close" }));
        } catch {
          // Already closing; fall through to close().
        }
        ws.close();
      },
    };
  }

  // --- ModelHub (Phase 5) ---
  // Install a model from a local file path ON THE SERVER's machine.
  // The engine never downloads weights.
  installModel(path, name = null, kind = "stt") {
    return this.request("POST", "/v1/models/install", { path, name, kind });
  }
  removeModel(name) {
    return this.request("DELETE", `/v1/models/${encodeURIComponent(name)}`);
  }
}
