// talk.mjs — JS example: talk to Sando over the OneAPI.
//
// Start the server first (from the repo root):
//   ./zig-out/bin/sando-audio serve --port 8080
// Then:
//   SANDO_URL=http://127.0.0.1:8080 node examples/js/talk.mjs
// With a key (when the server was started with SANDO_API_KEY set):
//   SANDO_URL=http://127.0.0.1:8080 SANDO_API_KEY=... node examples/js/talk.mjs

import { readFile } from "node:fs/promises";
import { SandoClient, SandoError } from "../../sdk/js/sando.mjs";

const url = process.env.SANDO_URL || "http://127.0.0.1:8080";
const key = process.env.SANDO_API_KEY || null;
const sando = new SandoClient(url, key);

try {
  const health = await sando.health();
  console.log("health:", JSON.stringify(health));

  const id = await sando.identify("They fini fool we pekin them.");
  console.log("identify:", id.language, `(${id.name}, confidence ${id.confidence})`);

  const conv = await sando.createConversation("en-lr");
  console.log("conversation:", conv.id);
  const turn = await sando.ask(conv.id, "hello");
  console.log("you: hello");
  console.log("sando:", turn.reply, `(asr=${turn.asr} brain=${turn.brain} tts=${turn.tts})`);
  const got = await sando.getConversation(conv.id);
  console.log("history turns:", got.turns.length);
  await sando.deleteConversation(conv.id);
  console.log("deleted:", conv.id);

  // VAD over the bundled tone fixture (energy fallback, no model).
  const wav = await readFile(new URL("../../examples/test-tone.wav", import.meta.url));
  const vad = await sando.inferVad(wav);
  console.log("vad:", vad.source, "segments:", JSON.stringify(vad.segments));

  // TTS honestly reports unavailable on this VM (2 GB model, ~1 GB free).
  try {
    await sando.inferTts("Hello, this is Sando speaking.");
    console.log("tts: unexpectedly available");
  } catch (err) {
    if (err instanceof SandoError) {
      console.log(`tts: ${err.status} ${err.code} — ${err.message}`);
    } else throw err;
  }

  const metrics = await sando.metrics();
  console.log("metrics: total_requests =", metrics.total_requests);

  // Live audio devices: what the server sees.
  const devices = await sando.audioDevices();
  console.log("audio devices:", devices.device, `(alsa=${devices.has_alsa}, ${devices.sample_rate} Hz)`);

  // Interrupt: stop a turn in flight (here the turn already
  // finished, so nothing is discarded — still a live round-trip).
  const conv2 = await sando.createConversation("en-lr");
  await sando.ask(conv2.id, "hello");
  const stopped = await sando.interrupt(conv2.id);
  console.log("interrupt:", stopped.interrupted, "discarded:", stopped.discarded);
  await sando.deleteConversation(conv2.id);
  try {
    await sando.interrupt("does-not-exist-0123456789");
  } catch (err) {
    if (err instanceof SandoError) {
      console.log(`interrupt unknown id: ${err.status} ${err.code}`);
    } else throw err;
  }

  // Streaming ASR over the same tone fixture: NDJSON events.
  const streamRes = await sando.inferAsrStreaming(wav);
  const events = await sando.readNdjson(streamRes);
  console.log("streaming asr events:", JSON.stringify(events));

  // Streaming TTS (raw PCM16). Honest 503 when the model does
  // not fit in RAM — same as the offline call above.
  try {
    const pcm = await sando.inferTtsStreaming("Hello, this is Sando speaking.");
    console.log("streaming tts pcm bytes:", pcm.byteLength);
  } catch (err) {
    if (err instanceof SandoError) {
      console.log(`streaming tts: ${err.status} ${err.code} — ${err.message}`);
    } else throw err;
  }

  // Full-duplex WebSocket: ready -> text -> final -> reply.
  // Note: a browser WebSocket cannot set an Authorization header,
  // so with a keyed server this only works in open dev mode (or
  // from Node, where the SDK sends the key on the upgrade).
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("websocket timed out")), 30000);
    const stream = sando.connectStream({
      onJson: (msg) => {
        if (msg.type === "ready") stream.sendText("hello over the wire");
        if (msg.type === "reply") {
          clearTimeout(timer);
          console.log("websocket reply:", msg.reply);
          stream.close();
          resolve();
        }
      },
      onError: (err) => {
        clearTimeout(timer);
        reject(err);
      },
    });
  });
} catch (err) {
  if (err instanceof SandoError) {
    console.error(`SandoError ${err.status} ${err.code}: ${err.message}`);
  } else {
    console.error(err);
  }
  console.error(`Is the server running? Start it with: ./zig-out/bin/sando-audio serve --port 8080`);
  process.exit(1);
}
