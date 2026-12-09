import array
import asyncio
import json
import math
import os
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from dotenv import load_dotenv
from websockets.asyncio.client import connect as ws_connect

from voice_engine import ask_llm_stream, speech_to_text, text_to_speech_stream

load_dotenv()  # reads DEEPGRAM_API_KEY from .env

VOICE_LEVEL = 500   # loudness (RMS of 16-bit samples) above which a 0.1 s piece counts as speech


def loudness(audio: bytes) -> float:
    """How loud a piece of 16-bit audio is (root mean square). Silence is close to 0."""
    samples = array.array("h", audio[: len(audio) - len(audio) % 2])
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


DEEPGRAM_URL = (
    "wss://api.deepgram.com/v1/listen"
    "?model=nova-3&language=en&smart_format=true"
    "&encoding=linear16&sample_rate=16000&channels=1"   # raw 16 kHz microphone audio from the browser
    "&interim_results=true&endpointing=300"             # 300 ms of silence = "the speaker finished"
)

app = FastAPI(title="Real-Time Multimodal Voice Assistant")

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Voice Assistant (Phase 3 — Resilience & Replay)</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 780px; margin: 40px auto; padding: 0 16px; }
    .status { font-weight: bold; margin: 12px 0; padding: 8px 12px; background: #f2f4f8; border-radius: 6px; }
    .box { border: 1px solid #ddd; border-radius: 6px; padding: 12px; min-height: 220px; white-space: pre-wrap; background: #fafafa; }
    input { width: 46%; padding: 8px; }
    button { padding: 8px 12px; cursor: pointer; margin-left: 4px; }
  </style>
</head>
<body>
  <h2>Real-Time Voice Assistant — Phase 3 (Resilience & Replay)</h2>
  <div id="status" class="status">Status: Disconnected</div>

  <div style="margin-bottom: 12px;">
    <input id="phraseInput" type="text" value="Hello, can you help me with a quick question?" />
    <button id="sendBtn" onclick="sendVoiceTurn()">Send Text</button>
    <button id="micBtn" onclick="toggleMic()">Speak with Mic</button>
    <button id="replayBtn" onclick="replayLastTurn()">Replay Last Turn</button>
  </div>

  <div id="log" class="box"></div>

  <script>
    const statusEl = document.getElementById("status");
    const logEl = document.getElementById("log");
    const phraseEl = document.getElementById("phraseInput");
    const micBtn = document.getElementById("micBtn");

    let audioCtx = null;
    let nextPlayTime = 0;
    let currentAssistantLine = null;
    let liveTranscriptLine = null;   // the "hearing..." line, updated in place while you speak

    // 🎤 microphone state
    let micOn = false;
    let micStream = null;
    let micCtx = null;
    let micNode = null;
    let micBuffer = [];
    let resamplePos = 0;            // leftover fraction carried between pieces, so no sound is lost
    let assistantBusy = false;      // true from the first answer word until "done"

    function setStatus(text) {
      statusEl.textContent = "Status: " + text;
    }

    function addLog(line) {
      logEl.textContent += line + "\\n";
      logEl.scrollTop = logEl.scrollHeight;
    }

    function appendAssistantToken(token) {
      if (!currentAssistantLine) {
        currentAssistantLine = document.createElement("div");
        currentAssistantLine.textContent = "[Assistant] ";
        logEl.appendChild(currentAssistantLine);
      }
      currentAssistantLine.textContent += token;
      logEl.scrollTop = logEl.scrollHeight;
    }

    function unlockAudio() {
      if (!audioCtx) {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        nextPlayTime = audioCtx.currentTime;
      }
      if (audioCtx.state === "suspended") {
        audioCtx.resume();
      }
    }

    function playPcm16Chunk(arrayBuffer, sampleRate = 16000) {
      unlockAudio();
      const int16 = new Int16Array(arrayBuffer);
      if (int16.length === 0) return;

      const float32 = new Float32Array(int16.length);
      for (let i = 0; i < int16.length; i++) {
        float32[i] = int16[i] / 32768;
      }

      const buffer = audioCtx.createBuffer(1, float32.length, sampleRate);
      buffer.copyToChannel(float32, 0);

      const source = audioCtx.createBufferSource();
      source.buffer = buffer;
      source.connect(audioCtx.destination);

      const startAt = Math.max(audioCtx.currentTime, nextPlayTime);
      source.start(startAt);
      nextPlayTime = startAt + buffer.duration;
    }

    const wsProtocol = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${wsProtocol}//${location.host}/ws`);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => setStatus("Connected (Idle)");
    ws.onclose = () => setStatus("Disconnected");
    ws.onerror = () => setStatus("Connection Error");

    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        playPcm16Chunk(event.data, 16000);
        return;
      }
      const msg = JSON.parse(event.data);
      if (msg.type === "status") {
        setStatus(msg.value);
      } else if (msg.type === "transcript") {
        if (!liveTranscriptLine) {
          liveTranscriptLine = document.createElement("div");
          logEl.appendChild(liveTranscriptLine);
        }
        liveTranscriptLine.textContent = (msg.is_final ? "[You] " : "[Hearing...] ") + msg.text;
        if (msg.is_final) liveTranscriptLine = null;   // keep it, start a new line next time
        logEl.scrollTop = logEl.scrollHeight;
      } else if (msg.type === "assistant_token") {
        assistantBusy = true;
        appendAssistantToken(msg.text);
      } else if (msg.type === "latency") {
        currentAssistantLine = null;
        const m = msg.metrics;
        addLog(
          `[Latency] ASR: ${m.asr_ms}ms (<200ms) | ` +
          `LLM TTFT: ${m.llm_ttft_ms}ms (<500ms) | ` +
          `TTS TTFB: ${m.tts_ttfb_ms}ms (<200ms) | ` +
          `Total: ${m.total_ms}ms (<1200ms)`
        );
      } else if (msg.type === "notice") {
        addLog("[Notice] " + msg.text);
      } else if (msg.type === "done") {
        assistantBusy = false;
        currentAssistantLine = null;
        addLog("--- Turn Complete ---");
      }
    };

    function sendPhrase(text) {
      if (ws.readyState !== WebSocket.OPEN) {
        addLog("WebSocket is not connected yet.");
        return;
      }
      unlockAudio();
      currentAssistantLine = null;
      const clean = (text || "").trim() || "Hello!";
      ws.send(JSON.stringify({ type: "voice_turn", text: clean }));
    }

    function sendVoiceTurn() {
      sendPhrase(phraseEl.value);
    }

    function replayLastTurn() {
      if (ws.readyState !== WebSocket.OPEN) {
        addLog("WebSocket is not connected yet.");
        return;
      }
      unlockAudio();
      currentAssistantLine = null;
      ws.send(JSON.stringify({ type: "replay_last_turn" }));
    }

    // 🎤 Real microphone: capture sound, turn it into 16 kHz 16-bit audio, send it to the server.
    // The server passes it on to Deepgram, and answers when you pause.
    const CAPTURE_CODE = "class Capture extends AudioWorkletProcessor {" +
      " process(inputs) { const ch = inputs[0][0]; if (ch) this.port.postMessage(ch.slice(0)); return true; } }" +
      " registerProcessor('capture', Capture);";

    function assistantIsSpeaking() {
      // Muted for the whole answer, and 0.6 s after the voice stops (room echo fades)
      return assistantBusy || (audioCtx !== null && audioCtx.currentTime < nextPlayTime + 0.6);
    }

    function sendMicAudio(float32, inputRate) {
      // 1. Shrink 48 kHz (or 44.1 kHz) microphone sound down to the 16 kHz Deepgram expects.
      //    resamplePos carries the leftover fraction to the next piece, so the audio clock
      //    never drifts away from real time.
      const ratio = inputRate / 16000;
      let pos = resamplePos;
      while (pos + ratio <= float32.length) {
        const from = Math.floor(pos);
        const to = Math.floor(pos + ratio);
        let sum = 0;
        for (let j = from; j < to; j++) sum += float32[j];
        micBuffer.push(sum / Math.max(1, to - from));
        pos += ratio;
      }
      resamplePos = pos - float32.length;
      // 2. Every 0.1 s (1,600 samples), send one piece as 16-bit numbers
      while (micBuffer.length >= 1600) {
        const piece = micBuffer.splice(0, 1600);
        const int16 = new Int16Array(1600);
        // While the assistant is talking, send silence instead, so it doesn't hear itself
        if (!assistantIsSpeaking()) {
          for (let i = 0; i < 1600; i++) {
            const v = Math.max(-1, Math.min(1, piece[i]));
            int16[i] = v < 0 ? v * 32768 : v * 32767;
          }
        }
        if (ws.readyState === WebSocket.OPEN) ws.send(int16.buffer);
      }
    }

    async function startMic() {
      if (ws.readyState !== WebSocket.OPEN) {
        addLog("WebSocket is not connected yet.");
        return;
      }
      unlockAudio();
      try {
        micStream = await navigator.mediaDevices.getUserMedia({
          audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true }
        });
      } catch (err) {
        addLog("[Mic Error] " + err.message + " (allow microphone access, or use Send Text)");
        return;
      }
      micCtx = new AudioContext();
      const url = URL.createObjectURL(new Blob([CAPTURE_CODE], { type: "application/javascript" }));
      await micCtx.audioWorklet.addModule(url);
      micNode = new AudioWorkletNode(micCtx, "capture");
      micNode.port.onmessage = (e) => sendMicAudio(e.data, micCtx.sampleRate);
      micCtx.createMediaStreamSource(micStream).connect(micNode);

      micBuffer = [];
      resamplePos = 0;
      ws.send(JSON.stringify({ type: "mic_start" }));
      micOn = true;
      micBtn.textContent = "Stop Mic";
      addLog("[Mic] On. Speak, then pause: the assistant answers when you stop talking.");
    }

    function stopMic() {
      micOn = false;
      micBtn.textContent = "Speak with Mic";
      if (micNode) micNode.port.onmessage = null;
      if (micStream) micStream.getTracks().forEach((t) => t.stop());
      if (micCtx) micCtx.close();
      micStream = null; micCtx = null; micNode = null; micBuffer = [];
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "mic_stop" }));
      addLog("[Mic] Off.");
    }

    function toggleMic() {
      if (micOn) stopMic(); else startMic();
    }
  </script>
</body>
</html>
"""


@app.get("/")
async def home():
    return HTMLResponse(HTML_PAGE)


async def fake_audio_frames(count=4):
    """Yields small dummy audio byte chunks to simulate an incoming audio stream."""
    for _ in range(count):
        yield b"\x00\x00" * 320
        await asyncio.sleep(0.02)


class Outbox:
    """Several tasks talk to the browser at once (Deepgram's transcripts, the model's words, the voice).
    This makes them take turns, so two messages never get mixed up on the line."""

    def __init__(self, websocket: WebSocket):
        self.websocket = websocket
        self.lock = asyncio.Lock()

    async def send_json(self, data):
        async with self.lock:
            await self.websocket.send_json(data)

    async def send_bytes(self, data):
        async with self.lock:
            await self.websocket.send_bytes(data)


class DeepgramSession:
    """One live phone line to Deepgram while the microphone is on.
    Audio from the browser goes in; text comes back. When Deepgram says the speaker
    paused (speech_final), the whole sentence is handed to on_utterance."""

    def __init__(self, out: Outbox, on_utterance):
        self.out = out
        self.on_utterance = on_utterance
        self.conn = None
        self.reader = None
        self.last_voice_at = None   # server clock: when the last loud audio piece arrived

    async def start(self):
        key = os.getenv("DEEPGRAM_API_KEY")
        if not key:
            raise RuntimeError("DEEPGRAM_API_KEY is not set in .env")
        self.conn = await ws_connect(DEEPGRAM_URL, additional_headers={"Authorization": f"Token {key}"})
        self.reader = asyncio.create_task(self._read())

    async def send_audio(self, audio: bytes):
        if loudness(audio) > VOICE_LEVEL:
            self.last_voice_at = time.perf_counter()     # someone is speaking right now
        await self.conn.send(audio)

    async def stop(self):
        try:
            await self.conn.send(json.dumps({"type": "CloseStream"}))   # "that's all, please finish up"
            await asyncio.wait_for(self.reader, timeout=3.0)
        except Exception:
            pass
        finally:
            await self.conn.close()

    async def _read(self):
        parts: list[str] = []   # confirmed pieces of the sentence so far
        try:
            async for message in self.conn:
                data = json.loads(message)
                if data.get("type") != "Results":
                    continue
                alternative = data["channel"]["alternatives"][0]
                text = alternative["transcript"]
                if data.get("is_final") and text:
                    parts.append(text)
                live = " ".join(parts + ([] if data.get("is_final") else [text])).strip()
                if live:
                    await self.out.send_json({"type": "transcript", "text": live, "is_final": False})
                if data.get("speech_final") and parts:
                    utterance = " ".join(parts)
                    parts = []
                    # ASR latency, measured on ONE clock (the server's): from the moment the last
                    # loud audio piece arrived (the speaker went quiet) to Deepgram's final text.
                    # It includes the deliberate 300 ms pause Deepgram waits for.
                    now = time.perf_counter()
                    speech_end = self.last_voice_at or now
                    asr_ms = round((now - speech_end) * 1000, 1)
                    await self.out.send_json({"type": "transcript", "text": utterance, "is_final": True})
                    await self.on_utterance(utterance, asr_ms, speech_end)
        except Exception as exc:
            print(f"[ASR] Deepgram connection ended: {exc}")
            await self.out.send_json({"type": "notice", "text": "Speech-to-text stopped. Use Send Text, or restart the mic."})


async def run_turn(out: Outbox, transcript: str, asr_ms, turn_start: float):
    """One answer: the model writes (streamed), the voice speaks each phrase (streamed),
    and every stage is timed. Returns the turn, so it can be replayed."""
    first_token_event = asyncio.Event()

    async def slow_ttft_notifier():
        try:
            await asyncio.wait_for(first_token_event.wait(), timeout=1.5)
        except asyncio.TimeoutError:
            await out.send_json({"type": "status", "value": "Still thinking (model warming/slow)..."})

    await out.send_json({"type": "status", "value": "Thinking & Speaking..."})
    notifier_task = asyncio.create_task(slow_ttft_notifier())

    llm_start = time.perf_counter()
    llm_ttft_ms = None
    tts_ttfb_ms = None
    collected_tokens: list[str] = []
    collected_audio: list[bytes] = []
    token_queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def llm_producer():
        nonlocal llm_ttft_ms
        try:
            async for token in ask_llm_stream(transcript):
                if llm_ttft_ms is None:
                    llm_ttft_ms = round((time.perf_counter() - llm_start) * 1000, 1)
                    first_token_event.set()
                collected_tokens.append(token)
                await out.send_json({"type": "assistant_token", "text": token})
                await token_queue.put(token)
        except Exception as exc:
            err_msg = f" [LLM Error: {exc}] "
            collected_tokens.append(err_msg)
            await out.send_json({"type": "assistant_token", "text": err_msg})
        finally:
            first_token_event.set()
            await token_queue.put(None)

    async def queue_consumer():
        while True:
            item = await token_queue.get()
            if item is None:
                break
            yield item

    producer_task = asyncio.create_task(llm_producer())
    async for audio_chunk in _stream_audio_from_tokens(queue_consumer()):
        if tts_ttfb_ms is None:
            tts_ttfb_ms = round((time.perf_counter() - llm_start) * 1000, 1)
        collected_audio.append(audio_chunk)
        await out.send_bytes(audio_chunk)
    await producer_task
    await notifier_task

    total_ms = round((time.perf_counter() - turn_start) * 1000, 1)
    metrics = {
        "asr_ms": asr_ms,
        "llm_ttft_ms": llm_ttft_ms if llm_ttft_ms is not None else 0.0,
        "tts_ttfb_ms": tts_ttfb_ms if tts_ttfb_ms is not None else 0.0,
        "total_ms": total_ms,
    }
    print(f"[Latency] {metrics}")
    await out.send_json({"type": "latency", "metrics": metrics})
    await out.send_json({"type": "status", "value": "Idle"})
    await out.send_json({"type": "done"})
    return {"transcript": transcript, "tokens": collected_tokens, "audio_chunks": collected_audio}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    out = Outbox(websocket)
    last_turn: dict | None = None
    turn_task: asyncio.Task | None = None
    deepgram: DeepgramSession | None = None

    def busy() -> bool:
        return turn_task is not None and not turn_task.done()

    async def answer(transcript: str, asr_ms, turn_start: float):
        nonlocal last_turn
        last_turn = await run_turn(out, transcript, asr_ms, turn_start)

    async def on_utterance(utterance: str, asr_ms, speech_end: float):
        nonlocal turn_task
        if busy():
            # The assistant is still answering (it may even be hearing its own voice): ignore.
            await out.send_json({"type": "notice", "text": f"Still answering, ignored: {utterance}"})
            return
        turn_task = asyncio.create_task(answer(utterance, asr_ms, speech_end))

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            # 🎤 Microphone sound (binary): pass it straight on to Deepgram
            if message.get("bytes") is not None:
                if deepgram is not None:
                    await deepgram.send_audio(message["bytes"])
                continue

            data = json.loads(message.get("text") or "{}")
            msg_type = data.get("type")

            if msg_type == "mic_start":
                if deepgram is None:
                    deepgram = DeepgramSession(out, on_utterance)
                    try:
                        await deepgram.start()
                        await out.send_json({"type": "status", "value": "Listening (Deepgram)..."})
                    except Exception as exc:
                        deepgram = None
                        print(f"[ASR] Could not connect to Deepgram: {exc}")
                        await out.send_json({"type": "notice", "text": "Speech-to-text is unavailable right now. Use Send Text instead."})
                continue

            if msg_type == "mic_stop":
                if deepgram is not None:
                    await deepgram.stop()
                    deepgram = None
                if not busy():
                    await out.send_json({"type": "status", "value": "Idle"})
                continue

            if msg_type == "replay_last_turn":
                if not last_turn:
                    await out.send_json({"type": "notice", "text": "No previous turn to replay yet."})
                    continue
                await out.send_json({"type": "status", "value": "Replaying last turn..."})
                await out.send_json({"type": "transcript", "text": last_turn["transcript"], "is_final": True})
                for token in last_turn["tokens"]:
                    await out.send_json({"type": "assistant_token", "text": token})
                    await asyncio.sleep(0.02)
                for chunk in last_turn["audio_chunks"]:
                    await out.send_bytes(chunk)
                await out.send_json({"type": "notice", "text": "Replayed cached turn without calling LLM."})
                await out.send_json({"type": "status", "value": "Idle"})
                await out.send_json({"type": "done"})
                continue

            if msg_type == "voice_turn":   # typed text (the "Send Text" button)
                if busy():
                    await out.send_json({"type": "notice", "text": "Still answering the last question."})
                    continue
                turn_start = time.perf_counter()
                spoken_text = data.get("text", "Hello!")
                await out.send_json({"type": "status", "value": "Listening / Transcribing..."})
                asr_start = time.perf_counter()
                final_transcript = spoken_text
                async for transcript_text, is_final in speech_to_text(fake_audio_frames(), spoken_text=spoken_text):
                    await out.send_json({"type": "transcript", "text": transcript_text, "is_final": is_final})
                    if is_final:
                        final_transcript = transcript_text
                asr_ms = round((time.perf_counter() - asr_start) * 1000, 1)
                turn_task = asyncio.create_task(answer(final_transcript, asr_ms, turn_start))
    except WebSocketDisconnect:
        pass
    finally:
        if deepgram is not None:
            await deepgram.stop()
        if turn_task is not None and not turn_task.done():
            turn_task.cancel()


async def _stream_audio_from_tokens(token_iter):
    """Groups the model's words into phrases and turns each phrase into real speech
    as soon as it is complete, while the model keeps writing the next one."""
    buffer = ""
    async for token in token_iter:
        buffer += token
        if any(p in buffer for p in [".", "!", "?", ",", "\n"]) or len(buffer) >= 80:
            async for chunk in text_to_speech_stream(buffer):
                yield chunk
            buffer = ""
    if buffer.strip():
        async for chunk in text_to_speech_stream(buffer):
            yield chunk