# talk.py — Python example: talk to Sando over the OneAPI.
#
# Start the server first (from the repo root):
#   ./zig-out/bin/sando-audio serve --port 8080
# Then:
#   SANDO_URL=http://127.0.0.1:8080 python3 examples/python/talk.py
# With a key (when the server was started with SANDO_API_KEY set):
#   SANDO_URL=http://127.0.0.1:8080 SANDO_API_KEY=... python3 examples/python/talk.py

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "sdk", "python"))

from sando import SandoClient, SandoError


def main():
    url = os.environ.get("SANDO_URL", "http://127.0.0.1:8080")
    key = os.environ.get("SANDO_API_KEY")
    sando = SandoClient(url, api_key=key)
    try:
        print("health:", sando.health())

        ident = sando.identify("They fini fool we pekin them.")
        print("identify:", ident["language"],
              "(%s, confidence %s)" % (ident["name"], ident["confidence"]))

        conv = sando.create_conversation("en-lr")
        print("conversation:", conv["id"])
        turn = sando.ask(conv["id"], "hello")
        print("you: hello")
        print("sando:", turn["reply"],
              "(asr=%s brain=%s tts=%s)" % (turn["asr"], turn["brain"], turn["tts"]))
        got = sando.get_conversation(conv["id"])
        print("history turns:", len(got["turns"]))
        sando.delete_conversation(conv["id"])
        print("deleted:", conv["id"])

        # VAD over the bundled tone fixture (energy fallback, no model).
        tone_path = os.path.join(os.path.dirname(__file__), "..", "test-tone.wav")
        with open(tone_path, "rb") as f:
            wav = f.read()
        vad = sando.infer_vad(wav)
        print("vad:", vad["source"], "segments:", vad["segments"])

        # TTS honestly reports unavailable on this VM (2 GB model, ~1 GB free).
        try:
            sando.infer_tts("Hello, this is Sando speaking.")
            print("tts: unexpectedly available")
        except SandoError as e:
            print("tts: %s %s — %s" % (e.status, e.code, e.message))

        metrics = sando.metrics()
        print("metrics: total_requests =", metrics["total_requests"])

        # Live audio devices: what the server sees.
        devices = sando.audio_devices()
        print("audio devices:", devices["device"],
              "(alsa=%s, %s Hz)" % (devices["has_alsa"], devices["sample_rate"]))

        # Interrupt: stop a turn in flight (here the turn already
        # finished, so nothing is discarded — still a live round-trip).
        conv2 = sando.create_conversation("en-lr")
        sando.ask(conv2["id"], "hello")
        stopped = sando.interrupt(conv2["id"])
        print("interrupt:", stopped["interrupted"], "discarded:", stopped["discarded"])
        sando.delete_conversation(conv2["id"])
        try:
            sando.interrupt("does-not-exist-0123456789")
        except SandoError as e:
            print("interrupt unknown id: %s %s" % (e.status, e.code))

        # Streaming ASR over the same tone fixture: NDJSON events.
        events = sando.infer_asr_streaming(wav)
        print("streaming asr events:", events)

        # Streaming TTS (raw PCM16). Honest 503 when the model does
        # not fit in RAM — same as the offline call above.
        try:
            pcm = sando.infer_tts_streaming("Hello, this is Sando speaking.")
            print("streaming tts pcm bytes:", len(pcm))
        except SandoError as e:
            print("streaming tts: %s %s — %s" % (e.status, e.code, e.message))

        # Full-duplex WebSocket: ready -> text -> final -> reply.
        # Unlike a browser WebSocket, this CAN set the Authorization
        # header, so it works with a keyed server too.
        stream = sando.connect_stream()
        try:
            while True:
                kind, payload = stream.recv_event()
                if isinstance(payload, dict) and payload.get("type") == "ready":
                    stream.send_text("hello over the wire")
                if isinstance(payload, dict) and payload.get("type") == "reply":
                    print("websocket reply:", payload["reply"])
                    break
                if kind == "close":
                    break
        finally:
            stream.close()
    except SandoError as e:
        print("SandoError %s %s: %s" % (e.status, e.code, e.message), file=sys.stderr)
        print("Is the server running? Start it with: "
              "./zig-out/bin/sando-audio serve --port 8080", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
