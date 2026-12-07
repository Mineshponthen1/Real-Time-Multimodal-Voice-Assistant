import asyncio
import json
import time

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from voice_engine import ask_llm_stream, speech_to_text, text_to_speech_stream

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
    let recognition = null;
    let isListening = false;
    let currentAssistantLine = null;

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
        addLog((msg.is_final ? "[Final User] " : "[Interim User] ") + msg.text);
      } else if (msg.type === "assistant_token") {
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

    function toggleMic() {
      const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SpeechRec) {
        addLog("SpeechRecognition is not supported in this browser. Use Send Text instead.");
        return;
      }

      unlockAudio();

      if (isListening && recognition) {
        recognition.stop();
        return;
      }

      recognition = new SpeechRec();
      recognition.lang = "en-US";
      recognition.interimResults = true;
      recognition.maxAlternatives = 1;

      recognition.onstart = () => {
        isListening = true;
        micBtn.textContent = "Stop Mic";
        setStatus("Listening to microphone...");
      };

      recognition.onresult = (event) => {
        let interim = "";
        let finalText = "";
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const transcript = event.results[i][0].transcript;
          if (event.results[i].isFinal) {
            finalText += transcript;
          } else {
            interim += transcript;
          }
        }
        if (interim) {
          phraseEl.value = interim;
          addLog("[Mic Interim] " + interim);
        }
        if (finalText.trim()) {
          const spoken = finalText.trim();
          phraseEl.value = spoken;
          addLog("[Mic Final] " + spoken);
          sendPhrase(spoken);
        }
      };

      recognition.onerror = (event) => {
        addLog("[Mic Error] " + event.error);
      };

      recognition.onend = () => {
        isListening = false;
        micBtn.textContent = "Speak with Mic";
        if (statusEl.textContent === "Status: Listening to microphone...") {
          setStatus("Idle");
        }
      };

      recognition.start();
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


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    last_turn: dict | None = None
    first_token_event = asyncio.Event()

    async def slow_ttft_notifier():
        try:
            await asyncio.wait_for(first_token_event.wait(), timeout=1.5)
        except asyncio.TimeoutError:
            await websocket.send_json({"type": "status", "value": "Still thinking (model warming/slow)..."})

    try:
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)
            msg_type = data.get("type")

            if msg_type == "replay_last_turn":
                if not last_turn:
                    await websocket.send_json({"type": "notice", "text": "No previous turn to replay yet."})
                    continue

                await websocket.send_json({"type": "status", "value": "Replaying last turn..."})
                await websocket.send_json({
                    "type": "transcript",
                    "text": last_turn["transcript"],
                    "is_final": True,
                })
                for token in last_turn["tokens"]:
                    await websocket.send_json({"type": "assistant_token", "text": token})
                    await asyncio.sleep(0.02)
                for chunk in last_turn["audio_chunks"]:
                    await websocket.send_bytes(chunk)
                await websocket.send_json({"type": "notice", "text": "Replayed cached turn without calling LLM."})
                await websocket.send_json({"type": "status", "value": "Idle"})
                await websocket.send_json({"type": "done"})
                continue

            if msg_type == "voice_turn":
                turn_start = time.perf_counter()
                spoken_text = data.get("text", "Hello!")

                # 1. ASR step
                await websocket.send_json({"type": "status", "value": "Listening / Transcribing..."})
                asr_start = time.perf_counter()
                final_transcript = spoken_text
                async for transcript_text, is_final in speech_to_text(
                    fake_audio_frames(), spoken_text=spoken_text
                ):
                    await websocket.send_json({
                        "type": "transcript",
                        "text": transcript_text,
                        "is_final": is_final,
                    })
                    if is_final:
                        final_transcript = transcript_text
                asr_ms = round((time.perf_counter() - asr_start) * 1000, 1)

                # 2. LLM + TTS streaming step with slow-TTFT notification
                await websocket.send_json({"type": "status", "value": "Thinking & Speaking..."})
                first_token_event.clear()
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
                        async for token in ask_llm_stream(final_transcript):
                            if llm_ttft_ms is None:
                                llm_ttft_ms = round((time.perf_counter() - llm_start) * 1000, 1)
                                first_token_event.set()
                            collected_tokens.append(token)
                            await websocket.send_json({"type": "assistant_token", "text": token})
                            await token_queue.put(token)
                    except Exception as exc:
                        err_msg = f" [LLM Error: {exc}] "
                        collected_tokens.append(err_msg)
                        await websocket.send_json({"type": "assistant_token", "text": err_msg})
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
                    await websocket.send_bytes(audio_chunk)
                await producer_task
                await notifier_task

                last_turn = {
                    "transcript": final_transcript,
                    "tokens": collected_tokens,
                    "audio_chunks": collected_audio,
                }

                total_ms = round((time.perf_counter() - turn_start) * 1000, 1)
                metrics = {
                    "asr_ms": asr_ms,
                    "llm_ttft_ms": llm_ttft_ms if llm_ttft_ms is not None else 0.0,
                    "tts_ttfb_ms": tts_ttfb_ms if tts_ttfb_ms is not None else 0.0,
                    "total_ms": total_ms,
                }
                print(f"[Latency] {metrics}")
                await websocket.send_json({"type": "latency", "metrics": metrics})

                await websocket.send_json({"type": "status", "value": "Idle"})
                await websocket.send_json({"type": "done"})
    except WebSocketDisconnect:
        pass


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