"""Step 3c-1 test: pretend to be the browser. Connect to our own server, switch the "mic" on,
and stream tts_test.wav into it as if someone were speaking. Prints everything the server sends back.
Run the server first (python -m uvicorn app:app --reload), then: python mic_test.py"""
import asyncio
import json
import wave

from websockets.asyncio.client import connect


async def main():
    with wave.open("tts_test.wav", "rb") as f:
        audio = f.readframes(f.getnframes())
    audio += b"\x00\x00" * 16000                     # 1 s of silence: "the speaker stopped"

    async with connect("ws://localhost:8000/ws") as ws:
        await ws.send(json.dumps({"type": "mic_start"}))   # 🎤 "the microphone is on"

        async def speak():
            for i in range(0, len(audio), 3200):          # 0.1 s pieces, at real speed
                await ws.send(audio[i:i + 3200])
                await asyncio.sleep(0.1)
            while True:                                   # keep the "mic" open (silence) until the answer is done
                await ws.send(b"\x00\x00" * 1600)
                await asyncio.sleep(0.1)

        speaker = asyncio.create_task(speak())
        audio_bytes = 0
        answer = ""
        async for message in ws:
            if isinstance(message, bytes):
                audio_bytes += len(message)               # 🔊 voice audio for the speakers
                continue
            data = json.loads(message)
            if data["type"] == "transcript":
                print(("[YOU said] " if data["is_final"] else "[hearing ] ") + data["text"])
            elif data["type"] == "assistant_token":
                answer += data["text"]
            elif data["type"] in ("status", "notice"):
                print(f"[{data['type']}] {data.get('value') or data.get('text')}")
            elif data["type"] == "latency":
                print("[latency]", data["metrics"])
            elif data["type"] == "done":
                break
        speaker.cancel()
        await ws.send(json.dumps({"type": "mic_stop"}))
        print(f"[ASSISTANT] {answer.strip()}")
        print(f"[voice] {audio_bytes / 32000:.1f} s of audio received")


asyncio.run(main())