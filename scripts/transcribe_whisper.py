#!/usr/bin/env python3
"""Transcribe audio with local whisper.cpp (word-level timestamps) into normalized word JSON.

Runs: <whisper-bin> -m <model> -f <audio> -ml 1 -sow -oj -of <prefix>
(-ml 1 --split-on-word gives one word per segment; offsets are milliseconds.)

  python3 scripts/transcribe_whisper.py narration.wav --model models/ggml-base.en.bin --out out/whisper_words.json
  python3 scripts/transcribe_whisper.py --stub fixtures/whisper_stub.json --out out/whisper_words.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def die(msg: str, code: int = 2) -> None:
    print(f"transcribe_whisper: {msg}", file=sys.stderr)
    raise SystemExit(code)


def parse_clock(value: str) -> float:
    # "HH:MM:SS,mmm" -> seconds
    h, m, s = value.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def normalize(raw: dict, model_id: str, elapsed_sec: float) -> dict:
    """Convert whisper.cpp JSON (or a normalized stub) into the shared schema."""
    words = []
    if "transcription" in raw:
        for seg in raw["transcription"]:
            text = str(seg.get("text", "")).strip()
            if not text or text.startswith("[_"):
                continue
            offsets = seg.get("offsets")
            if offsets:
                start, end = offsets["from"] / 1000.0, offsets["to"] / 1000.0
            else:
                ts = seg["timestamps"]
                start, end = parse_clock(ts["from"]), parse_clock(ts["to"])
            # A segment can still hold several tokens if -ml 1 did not split; share its span.
            pieces = text.split()
            span = (end - start) / len(pieces)
            for i, piece in enumerate(pieces):
                words.append({
                    "text": piece,
                    "start": round(start + i * span, 3),
                    "end": round(start + (i + 1) * span, 3),
                })
        model_id = raw.get("model", {}).get("type") and f"ggml-{raw['model']['type']}" or model_id
    else:
        for w in raw.get("words", []):
            text = str(w.get("text", "")).strip()
            if text:
                words.append({"text": text, "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)})
        model_id = raw.get("model_id", model_id)
    duration = raw.get("duration_sec")
    if duration is None:
        duration = words[-1]["end"] if words else 0.0
    return {
        "engine": "whisper.cpp",
        "model_id": model_id or "unknown",
        "duration_sec": round(float(duration), 3),
        "elapsed_sec": round(float(raw.get("elapsed_sec", elapsed_sec)), 3),
        "estimated_credits": 0,
        "words": words,
    }


def run_whisper(binary: str, model: Path, audio: Path, language: str, threads: int) -> dict:
    exe = shutil.which(binary) or (binary if Path(binary).is_file() else None)
    if not exe:
        die(f"whisper binary not found: {binary} (build whisper.cpp or pass --whisper-bin)")
    if not model.is_file():
        die(f"model not found: {model}")
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "whisper_out"
        cmd = [exe, "-m", str(model), "-f", str(audio), "-ml", "1", "-sow", "-oj", "-of", str(prefix)]
        if language:
            cmd += ["-l", language]
        if threads:
            cmd += ["-t", str(threads)]
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        elapsed = time.monotonic() - t0
        if proc.returncode != 0:
            die(f"{Path(exe).name} exited {proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}", 1)
        raw = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
    return normalize(raw, model.stem, elapsed)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", nargs="?", help="Audio file (16 kHz WAV recommended)")
    p.add_argument("--whisper-bin", default="whisper-cli")
    p.add_argument("--model", default="", help="Path to a ggml whisper model")
    p.add_argument("--language", default="", help="Optional language code, e.g. en")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--out", default="out/whisper_words.json")
    p.add_argument("--stub", default="", help="Use a saved whisper.cpp JSON instead of running whisper")
    args = p.parse_args()

    if args.stub:
        raw = json.loads(Path(args.stub).read_text(encoding="utf-8"))
        result = normalize(raw, raw.get("model_id", "stub"), 0.0)
    else:
        if not args.audio or not args.model:
            die("audio file and --model are required (or use --stub)")
        audio = Path(args.audio)
        if not audio.is_file():
            die(f"audio not found: {audio}")
        result = run_whisper(args.whisper_bin, Path(args.model), audio, args.language, args.threads)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"whisper.cpp: {len(result['words'])} words, {result['duration_sec']} s, {result['elapsed_sec']} s runtime -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
