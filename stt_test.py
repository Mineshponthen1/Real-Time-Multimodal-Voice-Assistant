"""Step 3b: send the ElevenLabs voice file (tts_test.wav) to Deepgram as a live stream,
and print the text Deepgram hears, as it hears it."""
import asyncio
import json
import os
import time
import wave

from dotenv import load_dotenv
from websockets.asyncio.client import connect

load_dotenv()                                            # reads DEEPGRAM_API_KEY from .env
URL = ("wss://api.deepgram.com/v1/listen"
       "?model=nova-3&language=en&smart_format=true"
       "&encoding=linear16&sample_rate=16000&channels=1"   # the same audio format as tts_test.wav
       "&interim_results=true&endpointing=300")             # 300 ms of silence = "the speaker finished"


async def main():
    with wave.open("tts_test.wav", "rb") as f:
        audio = f.readframes(f.getnframes())             # the raw sound, without the file header
    audio += b"\x00\x00" * 16000                         # + 1 second of silence, so Deepgram notices the pause

    headers = {"Authorization": f"Token {os.getenv('DEEPGRAM_API_KEY')}"}
    async with connect(URL, additional_headers=headers) as dg:   # 📞 open the phone line to Deepgram
        audio_done = None

        async def send_audio():
            nonlocal audio_done
            step = 3200                                  # 0.1 s of audio per piece
            for i in range(0, len(audio), step):
                await dg.send(audio[i:i + step])
                await asyncio.sleep(0.1)                 # send it at real speed, like a live microphone
            audio_done = time.perf_counter()
            await dg.send(json.dumps({"type": "CloseStream"}))   # "that's all, please finish up"

        async def read_text():
            async for message in dg:                     # 👂 Deepgram's answers arrive here
                data = json.loads(message)
                if data.get("type") != "Results":
                    continue
                text = data["channel"]["alternatives"][0]["transcript"]
                if not text:
                    continue
                label = "FINAL  " if data.get("is_final") else "interim"
                pause = "  <- speaker paused (speech_final)" if data.get("speech_final") else ""
                print(f"[{label}] {text}{pause}")

        start = time.perf_counter()
        await asyncio.gather(send_audio(), read_text())
        print(f"Done in {time.perf_counter() - start:.1f} s "
              f"({time.perf_counter() - audio_done:.2f} s after the last audio was sent)")


asyncio.run(main())