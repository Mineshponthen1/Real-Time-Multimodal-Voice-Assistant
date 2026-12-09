# Real-Time Multimodal Voice Assistant

A voice assistant you talk to in the browser. It **listens while you speak, thinks while it listens, and starts talking before it has finished thinking**: speech-to-text, the language model and text-to-speech all stream at the same time.

Project 5 of my 2026 Applied AI portfolio roadmap. The focus is **real-time systems engineering**: streaming, a measured latency budget, and behaviour that survives failures (slow model, lost speech-to-text, no voice credits).

> Built in Python (FastAPI) instead of the roadmap's Node/TypeScript, to match the rest of my projects.

---

## How it works

```mermaid
flowchart LR
    A[🎤 React client mic<br/>16 kHz audio, 0.1 s pieces] -->|WebSocket| B[FastAPI server]
    B -->|live audio| C[Deepgram Nova-3<br/>streaming speech-to-text]
    C -->|final sentence| D[Ollama llama3.2<br/>streams words]
    D -->|first 4 words, then phrase by phrase| E[ElevenLabs Flash<br/>streams audio]
    E -->|PCM audio| B
    B -->|WebSocket| F[🔊 React client<br/>Web Audio playback, live transcript,<br/>speaking indicator]
```

| Stage | Tool | How it streams |
|---|---|---|
| Speech-to-text (ASR) | Deepgram Nova-3, live WebSocket | Live transcript while you speak; final text after a 300 ms pause |
| Language model | Ollama `llama3.2` (local) | Words are passed on the moment they are written |
| Text-to-speech (TTS) | ElevenLabs `eleven_flash_v2_5`, 16 kHz PCM | Each phrase is spoken while the model writes the next one |
| Client | React + Vite (AudioWorklet mic capture, Web Audio API playback) | Live transcript, speaking indicator, latency cards, gapless audio |

**Design choices**
- **Half-duplex:** the mic sends silence while the assistant speaks (plus 0.6 s for room echo), so it never hears itself.
- **Voice assistant role:** 1–2 short spoken sentences, no lists or symbols, and **no access to account data**. It will not invent balances (an early version did; see *Limitations*).
- **Privacy:** API keys live only in `.env`. The latency log stores **numbers only**, never what was said. Voice recordings stay on the local machine (`recordings/` is git-ignored).

---

## Phase 2: Latency budget

Every stage is timed on **one server clock** and written to `logs/latency.jsonl`. `latency_report.py` turns the log into this table.

**11 warm voice turns** (2 cold starts excluded), median and p90:

| Stage | Median | p90 | Roadmap target | |
|---|---|---|---|---|
| ASR: stop talking → final text | 806 ms | 1,986 ms | < 200 ms | ❌ |
| LLM: time to first word | 439 ms | 506 ms | < 500 ms | ✅ |
| First piece of text ready for the voice | 699 ms | 739 ms | — | |
| TTS: time to first audio byte | 205 ms | 218 ms | < 200 ms | ≈ |
| **Stop talking → first sound** | **1,706 ms** | **2,881 ms** | **< 1,200 ms** | ❌ |

**Where the time goes (typical turn):**

```
ASR (Deepgram waits for your pause, then finalises)   ████████   ~0.81 s
Model's first word                                    ████       ~0.44 s
Waiting for the first 4 words                         ███        ~0.26 s
ElevenLabs first sound                                ██         ~0.20 s
                                                      ──────────────────
                                                      first sound ~1.7 s
```

The parts add up to the measured total, which confirms the measurements are consistent.

**What I learned**
- **The biggest early delay was waiting for a whole phrase** before speaking (~1.26 s). Sending the **first 4 words** to the voice as soon as they exist cut first sound from **~2.1 s to ~1.7 s** (Phase 2b).
- **Speech-to-text is now the biggest and least steady stage.** Slow turns (p90 2.9 s) are almost entirely ASR: it waits for 300 ms of silence, then finalises.
- **The model and the voice are fast and steady.**
- **Why not under 1.2 s:** three services in a row (cloud ASR → local model → cloud TTS). The next lever is shorter end-of-speech detection, at the risk of cutting users off mid-sentence.
- **Honest measuring mattered.** My first ASR numbers were wrong (0 ms, then slowly growing). The cause was a clock mismatch and a resampling bug in the browser that lost ~1.6% of the audio. Both were fixed before any optimisation.

```bash
python latency_report.py                       # all voice turns
python latency_report.py "2026-12-09 14:50"    # only turns from this time on
```

---

## Phase 3: Resilience and graceful degradation

The rule: **the assistant never goes silent.** If something fails, it *says* so.

| Failure | What the user hears |
|---|---|
| Model slow to start (> 1.5 s) | *"One moment, please."*, then the answer |
| Model never starts (10 s) | *"Sorry, I'm having trouble answering right now. Please try again."* |
| Model freezes mid-answer (5 s) | *"Sorry, I lost my train of thought. Please ask again."* |
| ASR heard words but never finished the sentence (2.5 s) | Answers the words it has |
| ASR heard sound but no words | *"Sorry, I didn't catch that. Could you say it again?"* |
| ASR connection lost / unavailable | *"Sorry, I can't hear you right now. Please type your question instead."* |
| ElevenLabs unavailable (e.g. out of credits) | Short beep per phrase instead of a voice; text still shown |

Each problem is logged by name (for example `"events": ["slow_start"]`) and left out of the normal latency numbers.

**Proof from real use** (cold start: the model took 4.8 s to load):
```
[You] Hello?
[Assistant] One moment, please. Hello! How can I help you today?
LLM first word: 4755 ms
```
Before Phase 3, this was almost 5 seconds of silence.

**Fire drills:** `SIMULATE_FAULT=slow_llm | llm_hang | dead_llm | asr_timeout` makes a failure happen on purpose, to test the fallbacks.

```powershell
$env:SIMULATE_FAULT="llm_hang"; python -m uvicorn app:app --reload
Remove-Item Env:SIMULATE_FAULT      # back to normal
```

### Replay mode (deterministic debugging)

1. Tick **"Save my voice for replay"** on the page. The mic audio is saved to `recordings/voice-<date-time>.wav`.
2. `python replay.py recordings/<file>.wav` plays it back through the **whole pipeline** (Deepgram → model → ElevenLabs), twice by default. The model runs with temperature 0 and a fixed seed.
3. It compares the runs and prints **SAME** or **DIFFERENT**.

**Result** (a 71.5 s recording, 3 turns):

| Turn | Run 1 | Run 2 |
|---|---|---|
| 1. *What is a savings account?* | same answer | same answer |
| 2. Noise, no words | *"Sorry, I didn't catch that."* | *"Sorry, I didn't catch that."* |
| 3. *What is a savings account?* | same answer | same answer |

`RESULT: SAME. All 2 runs heard and answered exactly the same (3 turn(s)). Only the timings differ.`

Even the **failure** (turn 2) repeats exactly. That is the point: a problem can be reproduced on demand, fixed, and re-checked.

---

## Run it

**Needs:** Python 3.10+ (built on 3.14), [Ollama](https://ollama.com) with `llama3.2`, a Deepgram API key, an ElevenLabs API key.

```bash
ollama pull llama3.2
python -m venv venv
venv\Scripts\activate            # Windows (macOS/Linux: source venv/bin/activate)
python -m pip install -r requirements.txt
```

Create `.env` (never commit it):
```
DEEPGRAM_API_KEY=...
ELEVENLABS_API_KEY=...
```

Start the server (terminal 1):
```bash
python -m uvicorn app:app --reload
```
Start the React client (terminal 2, needs Node.js 20+):
```bash
cd client
npm install
npm run dev
```
Open http://localhost:5173, click **🎤 Speak**, ask a question, and pause. Or type and click **Send**.

*(A simple built-in page is also served at http://localhost:8000 for quick tests.)*

| File | What it is |
|---|---|
| `client/` | React client: `useVoiceAssistant.js` (connection, mic, playback) and `App.jsx` (screen) |
| `app.py` | Server: WebSocket, Deepgram session, turn pipeline, timings, fallbacks, simple test page |
| `voice_engine.py` | Model streaming (Ollama) and voice streaming (ElevenLabs), with fallbacks |
| `latency_report.py` | Latency budget table from `logs/latency.jsonl` |
| `replay.py` | Replay a recording through the full pipeline and compare runs |
| `tts_test.py`, `stt_test.py`, `mic_test.py` | Small tests for each service on its own |

---

## Limitations (known and honest)

- **First sound ~1.7 s, not < 1.2 s.** ASR is the main gap (see Phase 2).
- **No conversation memory.** Each question is answered on its own: *"What is a savings account?"* → *"How can I have one?"* got an answer about cards. Kept out of scope to follow the roadmap.
- **The "no account data" rule is a prompt, not a lock.** An early version invented balances (*"$1,542.50"*) because the model had no data and guessed. The role now forbids it, and it says it can't access accounts, but a prompt can still be broken. Real balances would need a verified tool, not a better prompt.
- **Half-duplex:** you can't interrupt the assistant while it speaks (no barge-in).
- **Mishearings:** Deepgram sometimes changes words (*"the"* → *"your"*); the model then answers the misheard question.
- **Cloud credits:** ElevenLabs and Deepgram use paid credits. When ElevenLabs credits ran out during testing, the assistant fell back to beeps (as designed).
- **Answers vary in normal use.** The same question can get differently worded answers (the model samples). Replay mode turns this off (temperature 0, fixed seed) for debugging.
