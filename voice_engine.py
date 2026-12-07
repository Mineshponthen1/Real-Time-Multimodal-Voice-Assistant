import asyncio
import math
import struct

from ollama import AsyncClient


async def speech_to_text(audio_bytes, spoken_text="Hello, can you help me with a quick question?"):
    """
    Simple speech-to-text step.
    Simulates streaming partial text first, then the final spoken text.
    """
    await asyncio.sleep(0.05)
    words = spoken_text.split()
    half_text = " ".join(words[: max(1, len(words) // 2)])
    yield half_text, False

    await asyncio.sleep(0.05)
    yield spoken_text, True


async def ask_llm_stream(user_text, model="llama3.2", base_url="http://localhost:11434"):
    """
    Sends user_text to Ollama and yields the reply piece by piece, as the model writes it
    (real streaming: each piece arrives while the model is still writing the rest).
    If Ollama is not running, falls back to a simple helpful message.
    """
    client = AsyncClient(host=base_url, timeout=15.0)
    got_any = False
    try:
        stream = await client.generate(
            model=model,
            prompt=f"Reply in 1 or 2 short spoken sentences: {user_text}",
            stream=True,                      # ❶ send each piece the moment it is written
        )
        async for part in stream:             # ❷ a new piece arrives…
            piece = part.response
            if piece:
                got_any = True
                yield piece                   # ❸ …and goes straight on to the rest of the pipeline
    except Exception:
        if not got_any:
            yield f"(Offline test mode) I heard you say: {user_text}"
        else:
            yield " (answer interrupted)"
        return

    if not got_any:
        yield f"I heard you say: {user_text}"


def text_to_audio_chunk(text, sample_rate=16000, duration_sec=0.12, freq_hz=440.0):
    """
    Creates a short 16-bit mono PCM audio burst (raw bytes) so the browser
    can play audio chunks as text streams in.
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