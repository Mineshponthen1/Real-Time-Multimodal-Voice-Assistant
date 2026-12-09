"""Phase 3c: replay mode. Plays a recorded voice file back through the WHOLE assistant
(Deepgram -> model -> ElevenLabs), exactly as if you were speaking again, and checks
whether the result is the same every time ("deterministic debugging").

Run the server first (python -m uvicorn app:app --reload), then:
    python replay.py recordings/voice-20261209-191500.wav        # plays it 2 times
    python replay.py recordings/voice-20261209-191500.wav 3      # plays it 3 times

In replay mode the model uses temperature 0 and a fixed seed, so the same question
should give the same answer. Each run uses Deepgram and ElevenLabs credits.
"""
import asyncio
import json
import sys
import wave

from websockets.asyncio.client import connect

PIECE = 3200   # 0.1 s of 16 kHz, 16-bit audio: the same size the browser sends


async def play_once(audio: bytes) -> list[dict]:
    """Streams the recording into the server at real speed. Returns every turn:
    what the assistant heard, what it answered, and how fast."""
    turns: list[dict] = []
    current = {"heard": "", "answer": "", "first_sound_ms": None, "events": []}
    answering = asyncio.Event()      # set while the assistant is busy answering
    finished = asyncio.Event()       # set when the whole recording has been played

    async with connect("ws://localhost:8000/ws") as ws:
        await ws.send(json.dumps({"type": "mic_start", "replay": True}))

        async def speak():
            for i in range(0, len(audio), PIECE):
                while answering.is_set():          # like the browser: stay quiet while it talks
                    await ws.send(b"\x00" * PIECE)
                    await asyncio.sleep(0.1)
                await ws.send(audio[i:i + PIECE])
                await asyncio.sleep(0.1)
            for _ in range(30):                    # 3 s of silence: "the speaker stopped"
                await ws.send(b"\x00" * PIECE)
                await asyncio.sleep(0.1)
            while answering.is_set():              # wait for the last answer to finish
                await ws.send(b"\x00" * PIECE)
                await asyncio.sleep(0.1)
            finished.set()

        speaker = asyncio.create_task(speak())
        reader = asyncio.create_task(read_messages(ws, turns, current, answering))
        await finished.wait()
        reader.cancel()
        await ws.send(json.dumps({"type": "mic_stop"}))
    return turns


async def read_messages(ws, turns, current, answering):
    async for message in ws:
        if isinstance(message, bytes):
            continue                               # voice audio: not needed for the check
        data = json.loads(message)
        kind = data["type"]
        if kind == "transcript" and data["is_final"]:
            current["heard"] = data["text"]
            answering.set()
        elif kind == "assistant_token":
            current["answer"] += data["text"]
            answering.set()
        elif kind == "latency":
            current["first_sound_ms"] = data["metrics"].get("first_sound_ms")
        elif kind == "done":
            turns.append(dict(current))
            current.update(heard="", answer="", first_sound_ms=None)
            answering.clear()


def main():
    if len(sys.argv) < 2:
        print("Usage: python replay.py recordings/<file>.wav [times]")
        return
    path = sys.argv[1]
    times = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    with wave.open(path, "rb") as f:
        if f.getframerate() != 16000 or f.getnchannels() != 1 or f.getsampwidth() != 2:
            print("This file is not 16 kHz mono 16-bit audio (record it from the app).")
            return
        audio = f.readframes(f.getnframes())
    print(f"Replaying {path} ({len(audio) / 32000:.1f} s of audio), {times} times.\n")

    runs = []
    for n in range(1, times + 1):
        print(f"=== Run {n} ===")
        turns = asyncio.run(play_once(audio))
        for t, turn in enumerate(turns, 1):
            print(f"  Turn {t}  heard:    {turn['heard']}")
            print(f"          answered: {turn['answer'].strip()}")
            print(f"          first sound after: {turn['first_sound_ms']} ms")
        runs.append(turns)
        print()

    # The check: did every run hear and answer the same?
    first = [(t["heard"], t["answer"].strip()) for t in runs[0]]
    same = all([(t["heard"], t["answer"].strip()) for t in run] == first for run in runs[1:])
    if same:
        print(f"RESULT: SAME. All {times} runs heard and answered exactly the same "
              f"({len(first)} turn(s)). Only the timings differ.")
    else:
        print("RESULT: DIFFERENT. Compare the runs above to see which turn changed.")


if __name__ == "__main__":
    main()