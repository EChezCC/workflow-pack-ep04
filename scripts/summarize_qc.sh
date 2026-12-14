#!/usr/bin/env bash
# Summarize out/qc_report.json with the official, unmodified Antigravity CLI (agy -p).
# Uses the cached plan login; no Gemini API key is read or needed.
#
#   scripts/summarize_qc.sh            # real run: agy -p writes out/qc_summary.md
#   scripts/summarize_qc.sh --stub     # CI: deterministic summary, agy is not called
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/out}"
REPORT="$OUT_DIR/qc_report.json"
SUMMARY="$OUT_DIR/qc_summary.md"
STUB=0
[[ "${1:-}" == "--stub" ]] && STUB=1

if [[ ! -s "$REPORT" ]]; then
  echo "summarize_qc: missing $REPORT" >&2
  exit 2
fi

if [[ "$STUB" == 1 ]]; then
  python3 - "$REPORT" "$SUMMARY" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
lines = ["# QC summary (stub)", "", f"Status: {r['status']}", "", "## Top caption fixes", ""]
fixes = r.get("flagged_diffs") or []
lines += [f"- {d['engine']}: {d['type']}, {d['detail']}" for d in fixes] or ["- None."]
lines += ["", "## Scribe v3 vs whisper.cpp", ""]
for e in r["engines"].values():
    lines.append(f"- {e['engine']} ({e['model_id']}): WER {e['wer']:.2%}, runtime {e['elapsed_sec']} s, est. credits {e['estimated_credits']}")
a = r.get("alignment")
lines += ["", "## Timestamp-drift verdict", ""]
if a:
    n = len(a["drift_spans_over_250ms"])
    lines.append(f"- Median offset {a['median_offset_ms']} ms, p95 {a['p95_offset_ms']} ms, max {a['max_offset_ms']} ms; {n} span(s) over 250 ms.")
else:
    lines.append("- Single-engine run; no cross-engine alignment.")
lines += ["", "_Stub summary for CI. A real run replaces this with the agy -p response._", ""]
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(lines))
PY
  echo "summarize_qc: stub summary -> $SUMMARY"
  exit 0
fi

AGY_BIN="${AGY_BIN:-agy}"
if ! command -v "$AGY_BIN" >/dev/null 2>&1; then
  echo "summarize_qc: $AGY_BIN not found on PATH (set AGY_BIN)" >&2
  exit 2
fi

PROMPT="You are reviewing an automated caption QC report. Do not call tools or read files. Using only the JSON below, write a short Markdown summary with three sections: 'Top caption fixes' (the flagged diffs worth fixing, with timestamps), 'Scribe v3 vs whisper.cpp' (accuracy, runtime, and credit trade-off), and 'Timestamp-drift verdict' (whether the word-timestamp offsets between the engines matter for captions). Return only Markdown.

$(cat "$REPORT")"

"$AGY_BIN" -p "$PROMPT" > "$SUMMARY"
echo "summarize_qc: agy summary -> $SUMMARY"
