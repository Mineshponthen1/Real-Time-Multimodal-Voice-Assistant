"""Step 2b: make ElevenLabs say one sentence, measure how fast, and save it as a WAV file."""
import os
import time
import wave

from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs

load_dotenv()                                          # reads ELEVENLABS_API_KEY from .env
client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"                      # "George", a ready-made ElevenLabs voice

start = time.perf_counter()
first_audio = None
audio = bytearray()

for chunk in client.text_to_speech.stream(             # audio arrives in pieces, as it's made
    voice_id=VOICE_ID,
    text="Hello! I am your banking voice assistant.",
    model_id="eleven_flash_v2_5",                      # ElevenLabs' fastest model
    output_format="pcm_16000",                         # same format your browser page plays
):
    if chunk:
        if first_audio is None:
            first_audio = time.perf_counter() - start  # ⏱️ time to the first piece of sound
        audio.extend(chunk)

total = time.perf_counter() - start

with wave.open("tts_test.wav", "wb") as f:             # save it so you can listen to it
    f.setnchannels(1)
    f.setsampwidth(2)
    f.setframerate(16000)
    f.writeframes(bytes(audio))

print(f"First audio after {first_audio * 1000:.0f} ms, all audio after {total * 1000:.0f} ms")