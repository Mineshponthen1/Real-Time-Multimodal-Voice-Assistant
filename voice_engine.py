import asyncio
import json
import math
import struct
import urllib.request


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
    Sends user_text to Ollama and yields the reply word by word.
    If Ollama is not running, falls back to a simple helpful message.
    """
    payload = json.dumps({
        "model": model,
        "prompt": f"Reply in 1 or 2 short spoken sentences: {user_text}",
        "stream": False,
    }).encode("utf-8")

    def _call_ollama():
        req = urllib.request.Request(
            f"{base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "").strip()

    try:
        reply = await asyncio.to_thread(_call_ollama)
        if not reply:
            reply = f"I heard you say: {user_text}"
    except Exception:
        reply = f"(Offline test mode) I heard you say: {user_text}"

    for word in reply.split(" "):
        if word:
            yield word + " "
            await asyncio.sleep(0.04)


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