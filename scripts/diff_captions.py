#!/usr/bin/env python3
"""Diff Scribe v3 and whisper.cpp transcripts against the authoritative source script.

Writes out/captions_checked.srt (source-script spelling on Scribe/consensus timings),
out/qc_report.json and out/qc_report.md.

  python3 scripts/diff_captions.py --script fixtures/source_script.txt \
      --scribe out/scribe_words.json --whisper out/whisper_words.json --out-dir out
  python3 scripts/diff_captions.py --script script.txt --scribe out/scribe_words.json   # single engine
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIFT_MS = 250
MAX_CUE_CHARS = 42
MAX_CUE_WORDS = 8
MAX_CUE_SEC = 6.0


def die(msg: str, code: int = 2) -> None:
    print(f"diff_captions: {msg}", file=sys.stderr)
    raise SystemExit(code)


def norm(token: str) -> str:
    """Lowercase and drop punctuation so 'whisper.cpp.' matches 'whisper.cpp'."""
    return re.sub(r"[^\w.+\-]", "", token.lower()).strip(".-")


def align(a: list[str], b: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Word-level Levenshtein alignment. Returns ops (equal|sub|del|ins, i, j)."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost, dp[i - 1][j] + 1, dp[i][j - 1] + 1)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                ops.append(("equal" if cost == 0 else "sub", i - 1, j - 1))
                i, j = i - 1, j - 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
            continue
        ops.append(("ins", None, j - 1))
        j -= 1
    ops.reverse()
    return ops


def compare_to_script(script: list[str], script_norm: list[str], hyp: list[dict]) -> dict:
    ops = align(script_norm, [norm(w["text"]) for w in hyp])
    subs, ins, dels, matches = [], [], [], 0
    for op, i, j in ops:
        if op == "equal":
            matches += 1
        elif op == "sub":
            subs.append({"script": script[i], "heard": hyp[j]["text"], "start": hyp[j]["start"], "end": hyp[j]["end"]})
        elif op == "del":
            dels.append({"script": script[i], "script_index": i})
        else:
            ins.append({"heard": hyp[j]["text"], "start": hyp[j]["start"], "end": hyp[j]["end"]})
    errors = len(subs) + len(ins) + len(dels)
    return {
        "script_words": len(script),
        "heard_words": len(hyp),
        "matches": matches,
        "wer": round(errors / len(script), 4) if script else 0.0,
        "substitutions": subs,
        "insertions": ins,
        "deletions": dels,
    }


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, int(round(pct / 100.0 * (len(s) - 1)))))
    return s[k]


def cross_engine(scribe: list[dict], whisper: list[dict]) -> tuple[float, dict]:
    """Agreement and start-time offsets over words both engines heard identically."""
    ops = align([norm(w["text"]) for w in scribe], [norm(w["text"]) for w in whisper])
    pairs = [(i, j) for op, i, j in ops if op == "equal"]
    denom = max(len(scribe), len(whisper)) or 1
    offsets = [round((whisper[j]["start"] - scribe[i]["start"]) * 1000.0, 1) for i, j in pairs]
    abs_offsets = [abs(o) for o in offsets]

    spans, current = [], []
    for (i, j), off in zip(pairs, offsets):
        if abs(off) > DRIFT_MS:
            current.append((i, off))
        elif current:
            spans.append(current)
            current = []
    if current:
        spans.append(current)
    drift = [
        {
            "first_word": scribe[s[0][0]]["text"],
            "last_word": scribe[s[-1][0]]["text"],
            "start": scribe[s[0][0]]["start"],
            "end": scribe[s[-1][0]]["end"],
            "words": len(s),
            "max_offset_ms": max(abs(x[1]) for x in s),
        }
        for s in spans
    ]
    stats = {
        "matched_word_count": len(pairs),
        "median_offset_ms": round(statistics.median(abs_offsets), 1) if abs_offsets else 0.0,
        "p95_offset_ms": round(percentile(abs_offsets, 95), 1),
        "max_offset_ms": round(max(abs_offsets), 1) if abs_offsets else 0.0,
        "signed_median_offset_ms": round(statistics.median(offsets), 1) if offsets else 0.0,
        "drift_threshold_ms": DRIFT_MS,
        "drift_spans_over_250ms": drift,
    }
    return round(len(pairs) / denom, 4), stats


def srt_time(sec: float) -> str:
    ms = int(round(max(sec, 0.0) * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def script_timings(script_norm: list[str], primary: list[dict], secondary: list[dict] | None):
    """Timing per source-script word from the primary engine when aligned, else the
    secondary engine, else interpolated between neighbours."""
    n = len(script_norm)
    timing: list = [None] * n

    def apply(engine: list[dict], label: str) -> None:
        ops = align(script_norm, [norm(w["text"]) for w in engine])
        pending: list[int] = []
        last_i = None
        for op, i, j in ops:
            if op in ("equal", "sub"):
                if timing[i] is None:
                    start = min([engine[j]["start"]] + [engine[k]["start"] for k in pending])
                    end = max([engine[j]["end"]] + [engine[k]["end"] for k in pending])
                    timing[i] = (start, end, label)
                pending, last_i = [], i
            elif op == "ins":
                # Extra heard pieces right after a word (e.g. "cpp" after "whisper") extend that word.
                if last_i is not None and timing[last_i] is not None and timing[last_i][2] == label:
                    s0, e0, _ = timing[last_i]
                    timing[last_i] = (min(s0, engine[j]["start"]), max(e0, engine[j]["end"]), label)
                else:
                    pending.append(j)
            else:
                pending, last_i = [], None

    apply(primary, "primary")
    if secondary:
        apply(secondary, "secondary")

    known = [k for k in range(n) if timing[k] is not None]
    for k in range(n):
        if timing[k] is not None:
            continue
        prev = max([x for x in known if x < k], default=None)
        nxt = min([x for x in known if x > k], default=None)
        lo = timing[prev][1] if prev is not None else 0.0
        hi = timing[nxt][0] if nxt is not None else lo + 0.5
        left = prev if prev is not None else -1
        right = nxt if nxt is not None else n
        step = max(hi - lo, 0.0) / (right - left)
        pos = k - left
        timing[k] = (lo + (pos - 1) * step, lo + pos * step, "interpolated")

    out, last_end = [], 0.0
    for start, end, src in timing:
        start = max(start, last_end)
        end = max(end, start + 0.05)
        out.append((round(start, 3), round(end, 3), src))
        last_end = end
    return out


def build_srt(tokens: list[str], timings) -> str:
    cues, cur = [], []
    for idx, tok in enumerate(tokens):
        if cur:
            text_len = len(" ".join(tokens[k] for k in cur)) + 1 + len(tok)
            if (text_len > MAX_CUE_CHARS or len(cur) >= MAX_CUE_WORDS
                    or timings[idx][1] - timings[cur[0]][0] > MAX_CUE_SEC):
                cues.append(cur)
                cur = []
        cur.append(idx)
        if re.search(r"[.!?]$", tok):
            cues.append(cur)
            cur = []
    if cur:
        cues.append(cur)

    lines = []
    for num, cue in enumerate(cues, 1):
        start, end = timings[cue[0]][0], timings[cue[-1]][1]
        if num < len(cues):
            end = min(end, timings[cues[num][0]][0])
        lines += [str(num), f"{srt_time(start)} --> {srt_time(max(end, start + 0.05))}",
                  " ".join(tokens[k] for k in cue), ""]
    return "\n".join(lines)


def commit_sha() -> str:
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def load_words(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data.get("words"), list):
        die(f"{path}: expected normalized JSON with a words array")
    return data


def fmt_ts(sec) -> str:
    return "" if sec is None else f"{sec:.2f}s"


def render_md(r: dict) -> str:
    md = [
        "# Caption QC report",
        "",
        f"- Status: **{r['status']}**",
        f"- Run (UTC): {r['timestamp_utc']}",
        f"- Commit: {r['commit_sha']}",
        f"- Audio duration: {r['audio_duration_sec']} s",
        f"- Mode: {r['mode']}",
        "",
        "## Engines",
        "",
        "| Engine | Model | Runtime (s) | Est. credits | Words | WER | Substitutions | Insertions | Deletions |",
        "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |",
    ]
    for e in r["engines"].values():
        md.append(
            f"| {e['engine']} | {e['model_id']} | {e['elapsed_sec']} | {e['estimated_credits']} | {e['heard_words']} "
            f"| {e['wer']:.2%} | {len(e['substitutions'])} | {len(e['insertions'])} | {len(e['deletions'])} |"
        )
    if r.get("alignment"):
        a = r["alignment"]
        md += [
            "",
            "## Scribe v3 vs whisper.cpp timestamp alignment",
            "",
            f"- Cross-engine agreement: {r['cross_engine_agreement']:.2%}",
            f"- Matched words: {a['matched_word_count']}",
            f"- Median offset: {a['median_offset_ms']} ms",
            f"- p95 offset: {a['p95_offset_ms']} ms",
            f"- Max offset: {a['max_offset_ms']} ms",
            f"- Drift spans over {a['drift_threshold_ms']} ms: {len(a['drift_spans_over_250ms'])}",
        ]
        for s in a["drift_spans_over_250ms"]:
            md.append(
                f"  - {fmt_ts(s['start'])} to {fmt_ts(s['end'])}: \"{s['first_word']} ... {s['last_word']}\" "
                f"({s['words']} words, max {s['max_offset_ms']} ms)"
            )
    md += ["", "## Flagged diffs", ""]
    if not r["flagged_diffs"]:
        md.append("None. The transcripts match the source script.")
    for d in r["flagged_diffs"]:
        md.append(f"- {d['engine']} | {d['type']} | {d['detail']}" + (f" | {d['time']}" if d.get("time") else ""))
    md += ["", f"Captions: {r['captions_file']} uses the source-script spelling on {r['caption_timing_source']} timings.", ""]
    return "\n".join(md)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--script", required=True, help="Authoritative source script (plain text)")
    p.add_argument("--scribe", default="", help="Normalized Scribe word JSON")
    p.add_argument("--whisper", default="", help="Normalized whisper.cpp word JSON")
    p.add_argument("--out-dir", default="out")
    args = p.parse_args()
    if not args.scribe and not args.whisper:
        die("pass --scribe and/or --whisper")

    tokens = Path(args.script).read_text(encoding="utf-8").split()
    pairs_tok = [(t, norm(t)) for t in tokens if norm(t)]
    script_tokens = [t for t, _ in pairs_tok]
    script_norm = [n for _, n in pairs_tok]

    engines_in = {}
    if args.scribe:
        engines_in["scribe"] = load_words(args.scribe)
    if args.whisper:
        engines_in["whisper"] = load_words(args.whisper)

    engines, flagged = {}, []
    for name, data in engines_in.items():
        cmp = compare_to_script(script_tokens, script_norm, data["words"])
        engines[name] = {
            "engine": data.get("engine", name),
            "model_id": data.get("model_id", "unknown"),
            "elapsed_sec": data.get("elapsed_sec", 0.0),
            "estimated_credits": data.get("estimated_credits", 0),
            **cmp,
        }
        label = engines[name]["engine"]
        for s in cmp["substitutions"]:
            flagged.append({"engine": label, "type": "substitution",
                            "detail": f"\"{s['script']}\" heard as \"{s['heard']}\"", "time": fmt_ts(s["start"])})
        for s in cmp["insertions"]:
            flagged.append({"engine": label, "type": "insertion", "detail": f"extra \"{s['heard']}\"", "time": fmt_ts(s["start"])})
        for s in cmp["deletions"]:
            flagged.append({"engine": label, "type": "deletion", "detail": f"missing \"{s['script']}\""})

    agreement, alignment = None, None
    if len(engines_in) == 2:
        agreement, alignment = cross_engine(engines_in["scribe"]["words"], engines_in["whisper"]["words"])

    primary_name = "scribe" if "scribe" in engines_in else "whisper"
    secondary = engines_in["whisper"]["words"] if len(engines_in) == 2 else None
    timings = script_timings(script_norm, engines_in[primary_name]["words"], secondary)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    srt_path = out_dir / "captions_checked.srt"
    srt_path.write_text(build_srt(script_tokens, timings), encoding="utf-8")

    drift = alignment["drift_spans_over_250ms"] if alignment else []
    report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit_sha": commit_sha(),
        "audio_duration_sec": round(float(max(d.get("duration_sec", 0.0) for d in engines_in.values())), 3),
        "mode": "dual-engine" if len(engines_in) == 2 else f"single-engine ({primary_name})",
        "script_words": len(script_tokens),
        "engines": engines,
        "cross_engine_agreement": agreement,
        "alignment": alignment,
        "flagged_diffs": flagged,
        "caption_timing_source": engines[primary_name]["engine"],
        "caption_timing_counts": {k: sum(1 for t in timings if t[2] == k) for k in ("primary", "secondary", "interpolated")},
        "captions_file": str(srt_path),
        "status": "PASS" if not flagged and not drift else "REVIEW",
    }
    (out_dir / "qc_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "qc_report.md").write_text(render_md(report), encoding="utf-8")
    print(f"diff: status {report['status']}, flagged {len(flagged)}, drift spans {len(drift)} -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
