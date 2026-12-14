#!/usr/bin/env python3
"""Transcribe audio with ElevenLabs Speech to Text (Scribe v3) into normalized word JSON.

The API key is read only from the ELEVENLABS_API_KEY environment variable and is
never printed, logged, or written to disk.

  python3 scripts/transcribe_scribe.py --check-credits
  python3 scripts/transcribe_scribe.py narration.mp3 --out out/scribe_words.json
  python3 scripts/transcribe_scribe.py --stub fixtures/scribe_stub.json --out out/scribe_words.json
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

API_BASE = "https://api.elevenlabs.io"
STT_URL = API_BASE + "/v1/speech-to-text"
SUBSCRIPTION_URL = API_BASE + "/v1/user/subscription"
MODEL_ID = "scribe_v3"
CREDITS_PER_MINUTE = 330


def die(msg: str, code: int = 2) -> None:
    print(f"transcribe_scribe: {msg}", file=sys.stderr)
    raise SystemExit(code)


def api_key() -> str:
    key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not key:
        die("ELEVENLABS_API_KEY is not set (inject it at runtime, e.g. with op run)")
    return key


def request_json(req: urllib.request.Request) -> dict:
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Report status and a short detail only; never echo request headers.
        detail = exc.read().decode("utf-8", "replace")[:300]
        die(f"HTTP {exc.code} from {req.full_url.split('?')[0]}: {detail}", 1)
    except urllib.error.URLError as exc:
        die(f"network error: {exc.reason}", 1)
    return {}


def check_credits() -> int:
    req = urllib.request.Request(SUBSCRIPTION_URL, headers={"xi-api-key": api_key()})
    data = request_json(req)
    used = int(data.get("character_count", 0))
    total = int(data.get("character_limit", 0))
    print(f"credits_used: {used}")
    print(f"credits_total: {total}")
    print(f"credits_remaining: {max(total - used, 0)}")
    return 0


def multipart(fields: dict[str, str], file_field: str, file_path: Path) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    ctype = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    parts.append(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
            f'filename="{file_path.name}"\r\nContent-Type: {ctype}\r\n\r\n'
        ).encode()
        + file_path.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def normalize(raw: dict, elapsed_sec: float) -> dict:
    """Convert a Scribe response (or a normalized stub) into the shared schema."""
    words = []
    for w in raw.get("words", []):
        if w.get("type", "word") != "word":
            continue
        text = str(w.get("text", "")).strip()
        if not text or w.get("start") is None or w.get("end") is None:
            continue
        words.append({"text": text, "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)})
    duration = raw.get("audio_duration_secs", raw.get("duration_sec"))
    if duration is None:
        duration = words[-1]["end"] if words else 0.0
    duration = round(float(duration), 3)
    return {
        "engine": "elevenlabs-scribe",
        "model_id": MODEL_ID,
        "duration_sec": duration,
        "elapsed_sec": round(float(raw.get("elapsed_sec", elapsed_sec)), 3),
        "estimated_credits": int(round(duration / 60.0 * CREDITS_PER_MINUTE)),
        "words": words,
    }


def transcribe(audio: Path, language: str) -> dict:
    fields = {"model_id": MODEL_ID, "timestamps_granularity": "word", "tag_audio_events": "false"}
    if language:
        fields["language_code"] = language
    body, ctype = multipart(fields, "file", audio)
    req = urllib.request.Request(
        STT_URL,
        data=body,
        method="POST",
        headers={"xi-api-key": api_key(), "Content-Type": ctype},
    )
    t0 = time.monotonic()
    raw = request_json(req)
    return normalize(raw, time.monotonic() - t0)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio", nargs="?", help="Audio or video file to transcribe")
    p.add_argument("--out", default="out/scribe_words.json")
    p.add_argument("--stub", default="", help="Use a saved Scribe response JSON instead of calling the API")
    p.add_argument("--language", default="", help="Optional ISO language code, e.g. en")
    p.add_argument("--check-credits", action="store_true", help="Print credit counts and exit")
    args = p.parse_args()

    if args.check_credits:
        return check_credits()

    if args.stub:
        raw = json.loads(Path(args.stub).read_text(encoding="utf-8"))
        result = normalize(raw, 0.0)
    else:
        if not args.audio:
            die("audio file required (or use --stub / --check-credits)")
        audio = Path(args.audio)
        if not audio.is_file():
            die(f"audio not found: {audio}")
        result = transcribe(audio, args.language)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"scribe: {len(result['words'])} words, {result['duration_sec']} s, ~{result['estimated_credits']} credits -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
