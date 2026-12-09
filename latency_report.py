"""Phase 2c: turn logs/latency.jsonl into a latency budget table.

Usage:
    python latency_report.py                        # all voice turns
    python latency_report.py "2026-12-09 14:50"     # only turns from this time on

Prints a Markdown table you can paste into the README.
- median = the typical turn (half the turns were faster, half slower)
- p90    = a slow turn (9 out of 10 turns were at least this fast)
Cold starts are skipped: turns where the model took over 2 s to write its first word
(it was still loading into memory). Turns where something went wrong (Phase 3 events)
are skipped too. Both are counted and reported separately.
"""
import json
import statistics
import sys
from pathlib import Path

LOG = Path("logs") / "latency.jsonl"
COLD_START_MS = 2000   # first word slower than this = model was still loading

# (name in the log, label in the table, target in ms or None)
STAGES = [
    ("asr_ms", "ASR (stop talking -> final text)", 200),
    ("llm_ttft_ms", "LLM first word", 500),
    ("first_phrase_ms", "First piece ready for the voice", None),
    ("tts_ttfb_ms", "TTS first byte", 200),
    ("first_sound_ms", "**STOP TALKING -> FIRST SOUND**", 1200),
    ("turn_complete_ms", "Whole answer sent", None),
]


def p90(values):
    ordered = sorted(values)
    index = max(0, round(0.9 * len(ordered)) - 1)
    return ordered[index]


def main():
    since = sys.argv[1] if len(sys.argv) > 1 else ""
    if not LOG.exists():
        print(f"No log found at {LOG}. Talk to the assistant first.")
        return

    turns = []
    for line in LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("input") == "voice" and row.get("time", "") >= since:
            turns.append(row)

    cold = [t for t in turns if (t.get("llm_ttft_ms") or 0) > COLD_START_MS]
    trouble = [t for t in turns if t.get("events") and t not in cold]   # Phase 3 drills/failures
    turns = [t for t in turns if t not in cold and t not in trouble]
    if not turns:
        print("No voice turns found for that time range.")
        return

    print(f"Voice turns measured: {len(turns)} (from {turns[0]['time']} to {turns[-1]['time']})")
    print(f"Cold starts skipped: {len(cold)}")
    print(f"Turns with problems skipped (slow start, stalled, no answer): {len(trouble)}\n")
    print("| Stage | Median | p90 | Target | Met? |")
    print("|---|---|---|---|---|")
    for key, label, target in STAGES:
        values = [t[key] for t in turns if t.get(key) is not None]
        if not values:
            continue
        median = statistics.median(values)
        slow = p90(values)
        target_text = f"< {target} ms" if target else "-"
        met = "" if target is None else ("yes" if median < target else "no")
        print(f"| {label} | {median:.0f} ms | {slow:.0f} ms | {target_text} | {met} |")


if __name__ == "__main__":
    main()