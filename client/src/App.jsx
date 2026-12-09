// The screen: what you see. All the work (connection, mic, voice) is in useVoiceAssistant.js.
import { useEffect, useRef, useState } from "react";
import { useVoiceAssistant } from "./useVoiceAssistant.js";

// The roadmap's latency budget: what each number is, and its target in ms (null = no target).
const METRICS = [
  { key: "asr_ms", label: "Speech-to-text", target: 200 },
  { key: "llm_ttft_ms", label: "Model first word", target: 500 },
  { key: "first_phrase_ms", label: "First piece ready", target: null },
  { key: "tts_ttfb_ms", label: "Voice first byte", target: 200 },
  { key: "first_sound_ms", label: "Stop talking → first sound", target: 1200, main: true },
  { key: "turn_complete_ms", label: "Whole answer sent", target: null },
];

export default function App() {
  const va = useVoiceAssistant();
  const [text, setText] = useState("What is a savings account?");
  const [record, setRecord] = useState(false);

  // What the assistant is doing right now, for the speaking indicator.
  const mode = va.speaking ? "speaking" : va.busy ? "thinking" : va.micOn ? "listening" : "idle";

  return (
    <div className="page">
      <header>
        <h1>Real-Time Voice Assistant</h1>
        <span className={`conn ${va.connected ? "on" : "off"}`}>
          {va.connected ? "● Connected" : "● Not connected"}
        </span>
      </header>

      <Indicator mode={mode} status={va.status} />

      <ChatLog messages={va.messages} />

      <div className="controls">
        <button
          className={`mic ${va.micOn ? "on" : ""}`}
          onClick={() => (va.micOn ? va.stopMic() : va.startMic(record))}
          disabled={!va.connected}
        >
          {va.micOn ? "■ Stop mic" : "🎤 Speak"}
        </button>

        <form
          className="typed"
          onSubmit={(e) => {
            e.preventDefault();
            va.sendText(text);
          }}
        >
          <input value={text} onChange={(e) => setText(e.target.value)} placeholder="Or type a question..." />
          <button type="submit" disabled={!va.connected || va.busy}>Send</button>
        </form>
      </div>

      <div className="extras">
        <label title="Saved on this computer only, in the recordings folder">
          <input
            type="checkbox"
            checked={record}
            onChange={(e) => setRecord(e.target.checked)}
            disabled={va.micOn}
          />
          Save my voice for replay
        </label>
        <button className="link" onClick={va.replayLastTurn} disabled={!va.connected || va.busy}>
          ↻ Replay last answer
        </button>
      </div>

      <LatencyPanel latency={va.latency} />
    </div>
  );
}

function Indicator({ mode, status }) {
  const words = { idle: "Idle", listening: "Listening…", thinking: "Thinking…", speaking: "Speaking" };
  return (
    <div className={`indicator ${mode}`}>
      <div className="bars" aria-hidden="true">
        <span /><span /><span /><span /><span />
      </div>
      <div>
        <div className="mode">{words[mode]}</div>
        {status !== "Idle" && <div className="status">{status}</div>}
      </div>
    </div>
  );
}

function ChatLog({ messages }) {
  const end = useRef(null);
  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth" }); // keep the newest message in view
  }, [messages]);

  if (messages.length === 0) {
    return (
      <div className="chat empty">
        Press <b>🎤 Speak</b>, ask a question, then pause. The assistant answers when you stop talking.
      </div>
    );
  }
  return (
    <div className="chat">
      {messages.map((m) => (
        <div key={m.id} className={`bubble ${m.role} ${m.live ? "live" : ""}`}>
          {m.role === "you" && m.live ? `${m.text} …` : m.text}
        </div>
      ))}
      <div ref={end} />
    </div>
  );
}

function LatencyPanel({ latency }) {
  return (
    <section className="latency">
      <h2>Last turn: latency budget</h2>
      {!latency ? (
        <p className="hint">Ask something to see where the time goes.</p>
      ) : (
        <div className="cards">
          {METRICS.map(({ key, label, target, main }) => {
            const value = latency[key];
            const shown = value === null || value === undefined ? "n/a" : `${Math.round(value)} ms`;
            const verdict = value == null || target === null ? "" : value < target ? "good" : "slow";
            return (
              <div key={key} className={`card ${verdict} ${main ? "main" : ""}`}>
                <div className="value">{shown}</div>
                <div className="label">{label}</div>
                {target !== null && <div className="target">target &lt; {target} ms</div>}
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
