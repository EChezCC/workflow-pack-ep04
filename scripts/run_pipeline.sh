#!/usr/bin/env bash
# End-to-end caption check: Scribe v3 + whisper.cpp -> diff vs source script -> SRT + QC report -> summary.
#
#   scripts/run_pipeline.sh --stub
#   scripts/run_pipeline.sh --audio narration.mp3 --script script.txt --whisper-model models/ggml-base.en.bin
#
# Real mode reads ELEVENLABS_API_KEY from the environment (inject with op run). Add --skip-summary to stop before agy.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/out}"
STUB=0 SKIP_SUMMARY=0
AUDIO="" SCRIPT="" WHISPER_MODEL="" WHISPER_BIN="whisper-cli"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stub) STUB=1 ;;
    --skip-summary) SKIP_SUMMARY=1 ;;
    --audio) AUDIO="$2"; shift ;;
    --script) SCRIPT="$2"; shift ;;
    --whisper-model) WHISPER_MODEL="$2"; shift ;;
    --whisper-bin) WHISPER_BIN="$2"; shift ;;
    --out-dir) OUT_DIR="$2"; shift ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "run_pipeline: unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done

mkdir -p "$OUT_DIR"
PY=python3

if [[ "$STUB" == 1 ]]; then
  SCRIPT="${SCRIPT:-$ROOT/fixtures/source_script.txt}"
  "$PY" "$ROOT/scripts/transcribe_scribe.py" --stub "$ROOT/fixtures/scribe_stub.json" --out "$OUT_DIR/scribe_words.json"
  "$PY" "$ROOT/scripts/transcribe_whisper.py" --stub "$ROOT/fixtures/whisper_stub.json" --out "$OUT_DIR/whisper_words.json"
else
  if [[ -z "$AUDIO" || -z "$SCRIPT" || -z "$WHISPER_MODEL" ]]; then
    echo "run_pipeline: --audio, --script and --whisper-model are required (or use --stub)" >&2
    exit 2
  fi
  "$PY" "$ROOT/scripts/transcribe_scribe.py" "$AUDIO" --out "$OUT_DIR/scribe_words.json"
  "$PY" "$ROOT/scripts/transcribe_whisper.py" "$AUDIO" --whisper-bin "$WHISPER_BIN" --model "$WHISPER_MODEL" --out "$OUT_DIR/whisper_words.json"
fi

"$PY" "$ROOT/scripts/diff_captions.py" --script "$SCRIPT" \
  --scribe "$OUT_DIR/scribe_words.json" --whisper "$OUT_DIR/whisper_words.json" --out-dir "$OUT_DIR"

if [[ "$SKIP_SUMMARY" == 1 ]]; then
  exit 0
fi
if [[ "$STUB" == 1 ]]; then
  OUT_DIR="$OUT_DIR" "$ROOT/scripts/summarize_qc.sh" --stub
else
  OUT_DIR="$OUT_DIR" "$ROOT/scripts/summarize_qc.sh"
fi
