// The "engine" of the page: talks to the Python server over a WebSocket,
// captures the microphone, and plays the assistant's voice with the Web Audio API.
// The screen (App.jsx) only reads the state this hook returns.
import { useEffect, useRef, useState } from "react";

const SERVER_URL = "ws://localhost:8000/ws";
const ECHO_TAIL_S = 0.6; // keep the mic muted this long after the voice stops (room echo)

// Runs inside the browser's audio thread: hands every piece of mic sound to the page.
const CAPTURE_CODE =
  "class Capture extends AudioWorkletProcessor {" +
  " process(inputs) { const ch = inputs[0][0]; if (ch) this.port.postMessage(ch.slice(0)); return true; } }" +
  " registerProcessor('capture', Capture);";

export function useVoiceAssistant() {
  // ---- what the screen shows ----
  const [connected, setConnected] = useState(false);
  const [status, setStatus] = useState("Connecting...");
  const [messages, setMessages] = useState([]); // {id, role: "you"|"assistant"|"notice", text, live}
  const [latency, setLatency] = useState(null); // the last turn's timings
  const [micOn, setMicOn] = useState(false);
  const [busy, setBusy] = useState(false); // the assistant is answering
  const [speaking, setSpeaking] = useState(false); // its voice is playing right now

  // ---- things that change often but don't redraw the screen ----
  const ws = useRef(null);
  const audioCtx = useRef(null);
  const nextPlayTime = useRef(0);
  const busyRef = useRef(false);
  const mic = useRef({ stream: null, ctx: null, node: null, buffer: [], resamplePos: 0 });
  const nextId = useRef(1);

  // ---------- chat list helpers ----------
  function addMessage(role, text, live = false) {
    setMessages((list) => [...list, { id: nextId.current++, role, text, live }]);
  }

  function showTranscript(text, isFinal) {
    // One "you" line that updates while you speak, and is kept when the sentence is final.
    setMessages((list) => {
      const last = list[list.length - 1];
      if (last && last.role === "you" && last.live) {
        return [...list.slice(0, -1), { ...last, text, live: !isFinal }];
      }
      return [...list, { id: nextId.current++, role: "you", text, live: !isFinal }];
    });
  }

  function addAssistantWords(words) {
    // Words arrive a few at a time: keep adding them to the same assistant bubble.
    setMessages((list) => {
      const last = list[list.length - 1];
      if (last && last.role === "assistant" && last.live) {
        return [...list.slice(0, -1), { ...last, text: last.text + words }];
      }
      return [...list, { id: nextId.current++, role: "assistant", text: words.trimStart(), live: true }];
    });
  }

  function finishAssistantBubble() {
    setMessages((list) => list.map((m) => (m.role === "assistant" && m.live ? { ...m, live: false } : m)));
  }

  // ---------- 🔊 playing the voice (Web Audio API) ----------
  function unlockAudio() {
    // Browsers only allow sound after a click, so this runs on every button press.
    if (!audioCtx.current) {
      audioCtx.current = new AudioContext();
      nextPlayTime.current = audioCtx.current.currentTime;
    }
    if (audioCtx.current.state === "suspended") audioCtx.current.resume();
  }

  function playPcm16(arrayBuffer) {
    unlockAudio();
    const ctx = audioCtx.current;
    const int16 = new Int16Array(arrayBuffer);
    if (int16.length === 0) return;
    const float32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) float32[i] = int16[i] / 32768;

    const buffer = ctx.createBuffer(1, float32.length, 16000);
    buffer.copyToChannel(float32, 0);
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    // Queue each piece right after the previous one, so the voice has no gaps.
    const startAt = Math.max(ctx.currentTime, nextPlayTime.current);
    source.start(startAt);
    nextPlayTime.current = startAt + buffer.duration;
  }

  function voiceIsPlaying() {
    const ctx = audioCtx.current;
    return ctx !== null && ctx.currentTime < nextPlayTime.current;
  }

  // The "speaking" light: checked 10 times a second.
  useEffect(() => {
    const timer = setInterval(() => setSpeaking(voiceIsPlaying()), 100);
    return () => clearInterval(timer);
  }, []);

  // ---------- the connection to the server ----------
  useEffect(() => {
    const socket = new WebSocket(SERVER_URL);
    socket.binaryType = "arraybuffer";
    ws.current = socket;

    socket.onopen = () => {
      setConnected(true);
      setStatus("Idle");
    };
    socket.onclose = () => {
      setConnected(false);
      setStatus("Disconnected: is the Python server running?");
    };

    socket.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        playPcm16(event.data); // 🔊 a piece of the assistant's voice
        return;
      }
      const msg = JSON.parse(event.data);
      switch (msg.type) {
        case "status":
          setStatus(msg.value);
          break;
        case "transcript":
          showTranscript(msg.text, msg.is_final);
          break;
        case "assistant_token":
          busyRef.current = true;
          setBusy(true);
          addAssistantWords(msg.text);
          break;
        case "latency":
          setLatency(msg.metrics);
          break;
        case "notice":
          addMessage("notice", msg.text);
          break;
        case "done":
          busyRef.current = false;
          setBusy(false);
          finishAssistantBubble();
          break;
        default:
          break;
      }
    };

    return () => socket.close();
  }, []);

  function send(message) {
    if (ws.current?.readyState !== WebSocket.OPEN) {
      addMessage("notice", "Not connected to the server yet.");
      return false;
    }
    ws.current.send(typeof message === "string" ? message : JSON.stringify(message));
    return true;
  }

  // ---------- ⌨️ typed question ----------
  function sendText(text) {
    unlockAudio();
    const clean = (text || "").trim() || "Hello!";
    send({ type: "voice_turn", text: clean });
  }

  function replayLastTurn() {
    unlockAudio();
    send({ type: "replay_last_turn" });
  }

  // ---------- 🎤 microphone ----------
  function assistantIsSpeaking() {
    // Muted for the whole answer, and a little after the voice stops (room echo fades).
    const ctx = audioCtx.current;
    return busyRef.current || (ctx !== null && ctx.currentTime < nextPlayTime.current + ECHO_TAIL_S);
  }

  function sendMicAudio(float32, inputRate) {
    const m = mic.current;
    // 1. Shrink 48 kHz (or 44.1 kHz) sound to the 16 kHz Deepgram expects.
    //    resamplePos carries the leftover fraction, so the audio clock never drifts.
    const ratio = inputRate / 16000;
    let pos = m.resamplePos;
    while (pos + ratio <= float32.length) {
      const from = Math.floor(pos);
      const to = Math.floor(pos + ratio);
      let sum = 0;
      for (let j = from; j < to; j++) sum += float32[j];
      m.buffer.push(sum / Math.max(1, to - from));
      pos += ratio;
    }
    m.resamplePos = pos - float32.length;

    // 2. Every 0.1 s (1,600 samples), send one piece as 16-bit numbers.
    while (m.buffer.length >= 1600) {
      const piece = m.buffer.splice(0, 1600);
      const int16 = new Int16Array(1600);
      if (!assistantIsSpeaking()) {
        // While the assistant talks we send silence, so it never hears itself.
        for (let i = 0; i < 1600; i++) {
          const v = Math.max(-1, Math.min(1, piece[i]));
          int16[i] = v < 0 ? v * 32768 : v * 32767;
        }
      }
      if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(int16.buffer);
    }
  }

  async function startMic(record) {
    if (ws.current?.readyState !== WebSocket.OPEN) {
      addMessage("notice", "Not connected to the server yet.");
      return;
    }
    unlockAudio();
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
    } catch (err) {
      addMessage("notice", `Microphone error: ${err.message} (allow microphone access, or type instead)`);
      return;
    }
    const ctx = new AudioContext();
    const url = URL.createObjectURL(new Blob([CAPTURE_CODE], { type: "application/javascript" }));
    await ctx.audioWorklet.addModule(url);
    const node = new AudioWorkletNode(ctx, "capture");
    node.port.onmessage = (e) => sendMicAudio(e.data, ctx.sampleRate);
    ctx.createMediaStreamSource(stream).connect(node);

    mic.current = { stream, ctx, node, buffer: [], resamplePos: 0 };
    send({ type: "mic_start", record });
    setMicOn(true);
  }

  function stopMic() {
    const m = mic.current;
    if (m.node) m.node.port.onmessage = null;
    if (m.stream) m.stream.getTracks().forEach((t) => t.stop());
    if (m.ctx) m.ctx.close();
    mic.current = { stream: null, ctx: null, node: null, buffer: [], resamplePos: 0 };
    send({ type: "mic_stop" });
    setMicOn(false);
  }

  return {
    connected, status, messages, latency, micOn, busy, speaking,
    sendText, replayLastTurn, startMic, stopMic,
  };
}
