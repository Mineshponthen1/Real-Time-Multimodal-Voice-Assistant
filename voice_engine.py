import asyncio
import math
import os
import struct

from dotenv import load_dotenv
from elevenlabs.client import AsyncElevenLabs
from ollama import AsyncClient

load_dotenv()  # reads ELEVENLABS_API_KEY (and optionally ELEVENLABS_VOICE_ID) from .env

ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")  # "George"
ELEVENLABS_MODEL = "eleven_flash_v2_5"  # ElevenLabs' lowest-latency model
_tts_client = None

VOICE_ASSISTANT_ROLE = (
    "You are a friendly voice assistant for a bank. The user is speaking to you out loud: "
    "their speech is turned into text for you, and your reply is read aloud to them. "
    "Reply in 1 or 2 short, natural spoken sentences. No lists, no symbols, no markdown. "
    "You have NO access to any customer account, balance, transaction or personal data. "
    "Never invent numbers, amounts or account details. If asked for them, say you can't "
    "access account information and suggest the bank's app or a branch."
)


async def ask_llm_stream(user_text, model="llama3.2", base_url="http://localhost:11434",
                         deterministic=False):
    """
    Sends user_text to Ollama and yields the reply piece by piece, as the model writes it
    (real streaming: each piece arrives while the model is still writing the rest).
    If Ollama is not running, falls back to a simple helpful message.
    """
    client = AsyncClient(host=base_url, timeout=15.0)
    got_any = False
    pieces_sent = 0
    # Phase 3 "fire drill": make the model slow or stuck on purpose, to test resilience.
    # Normal use: SIMULATE_FAULT is not set, and nothing here happens.
    fault = os.getenv("SIMULATE_FAULT", "")
    if fault == "slow_llm":
        await asyncio.sleep(4)            # model takes 4 s before its first word
    elif fault == "dead_llm":
        await asyncio.sleep(3600)         # model never answers
    try:
        stream = await client.generate(
            model=model,
            system=VOICE_ASSISTANT_ROLE,
            prompt=user_text,
            stream=True,                      # ❶ send each piece the moment it is written
            # Phase 3c replay: no randomness, so the same question gives the same answer
            options={"temperature": 0, "seed": 42} if deterministic else None,
        )
        async for part in stream:             # ❷ a new piece arrives…
            piece = part.response
            if piece:
                got_any = True
                yield piece                   # ❸ …and goes straight on to the rest of the pipeline
                pieces_sent += 1
                if fault == "llm_hang" and pieces_sent >= 8:
                    await asyncio.sleep(3600)  # model freezes in the middle of its answer
    except Exception:
        if not got_any:
            yield f"(Offline test mode) I heard you say: {user_text}"
        else:
            yield " (answer interrupted)"
        return

    if not got_any:
        yield f"I heard you say: {user_text}"


def _tts():
    """One ElevenLabs client for the whole app, so the connection is reused (no re-dialling per phrase)."""
    global _tts_client
    if _tts_client is None:
        _tts_client = AsyncElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))
    return _tts_client


async def text_to_speech_stream(text):
    """
    Turns one phrase into real speech with ElevenLabs and yields 16 kHz, 16-bit PCM audio
    pieces as they arrive (the format the browser page plays).
    If ElevenLabs can't be used (no key, no internet, no credits left), it falls back to a
    beep, so the conversation still completes instead of going silent.
    """
    if not text.strip():
        return
    leftover = b""
    try:
        if not os.getenv("ELEVENLABS_API_KEY"):
            raise RuntimeError("ELEVENLABS_API_KEY is not set in .env")
        async for chunk in _tts().text_to_speech.stream(
            ELEVENLABS_VOICE_ID,
            text=text,
            model_id=ELEVENLABS_MODEL,
            output_format="pcm_16000",
        ):
            if not chunk:
                continue
            data = leftover + chunk
            cut = len(data) - (len(data) % 2)   # only send whole 16-bit samples (2 bytes each)
            leftover = data[cut:]
            if cut:
                yield data[:cut]
    except Exception as exc:
        print(f"[TTS] ElevenLabs unavailable, using a beep instead: {exc}")
        yield text_to_audio_chunk(text)


def text_to_audio_chunk(text, sample_rate=16000, duration_sec=0.12, freq_hz=440.0):
    """
    Fallback only: creates a short 16-bit mono PCM beep (raw bytes), used when
    ElevenLabs is unavailable so the browser still gets audio for each phrase.
    """
    if not text.strip():
        return b""

    num_samples = int(sample_rate * duration_sec)
    buf = bytearray(num_samples * 2)
    volume = 3500

    for i in range(num_samples):
        t = i / sample_rate
        sample = int(volume * math.sin(2 * math.pi * freq_hz * t))
        struct.pack_into("<h", buf, i * 2, sample)

    return bytes(buf)