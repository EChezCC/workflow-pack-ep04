# workflow-pack-ep04

A starter pack for an automated AI caption and transcription checker.

The pipeline takes narration audio and its authoritative source script. It transcribes the audio twice, once with ElevenLabs Speech to Text (Scribe v3) and once with a local `whisper.cpp` model, then compares both transcripts with the source script in Python. The result is a clean `.srt` caption file that uses the source script's spelling, plus a machine-readable QC report (`qc_report.json` and `qc_report.md`) with per-engine word error rate, the exact mismatches, and how far apart the two engines' word timestamps are. The official, unmodified Antigravity CLI (`agy -p`) turns the report into a short `qc_summary.md`.

This repository never stores a key. The ElevenLabs key is read only from the `ELEVENLABS_API_KEY` environment variable and is never printed or written to disk.

## Quick start

```bash
git clone https://github.com/EChezCC/workflow-pack-ep04.git
cd workflow-pack-ep04

# Prove the pipeline with synthetic fixtures (no API key, no network, no agy).
scripts/run_pipeline.sh --stub
cat out/captions_checked.srt
cat out/qc_report.md
```

Python 3.9+ is enough. The scripts use only the standard library.

## Live run

Requirements:

- An ElevenLabs API key with Speech to Text access, injected at runtime from a password manager, for example `op run -- scripts/run_pipeline.sh ...`.
- A local `whisper.cpp` build (`whisper-cli` on `PATH`) and a ggml model file.
- The official `agy` CLI, signed in once interactively, for the summary step.

```bash
# Log the credit balance first. Prints used, total, and remaining credits only.
python3 scripts/transcribe_scribe.py --check-credits

scripts/run_pipeline.sh \
  --audio narration.mp3 \
  --script source_script.txt \
  --whisper-model models/ggml-base.en.bin
```

Scribe is billed at 330 credits per minute of audio. `whisper.cpp` runs locally and costs no credits. Add `--skip-summary` to stop before the `agy -p` step, or `--whisper-bin /path/to/whisper-cli` if the binary is not on `PATH`. Outputs go to `out/`; set `OUT_DIR` to change that.

## Folder layout

```
.
├── fixtures/
│   ├── source_script.txt     # Authoritative script for the synthetic run
│   ├── scribe_stub.json      # Saved Scribe response ("whisper cpp" for "whisper.cpp")
│   └── whisper_stub.json     # Saved whisper.cpp JSON ("v three" for "v3", one 380 ms drift span)
├── scripts/
│   ├── transcribe_scribe.py
│   ├── transcribe_whisper.py
│   ├── diff_captions.py
│   ├── summarize_qc.sh
│   └── run_pipeline.sh
├── tests/
└── .github/workflows/ci.yml
```

## Scripts

- `scripts/transcribe_scribe.py` calls `POST /v1/speech-to-text` with `model_id` pinned to `scribe_v3` and `timestamps_granularity=word`. `--check-credits` calls `GET /v1/user/subscription` and prints credit counts only. `--stub <file>` reads a saved response instead. Writes normalized JSON: `{engine, model_id, duration_sec, elapsed_sec, estimated_credits, words: [{text, start, end}]}`.
- `scripts/transcribe_whisper.py` runs `whisper-cli -m <model> -f <audio> -ml 1 -sow -oj` for word-level timestamps and writes the same schema with `estimated_credits: 0`. `--whisper-bin` (default `whisper-cli`), `--model`, and `--stub <file>` are supported.
- `scripts/diff_captions.py` aligns each transcript to the source script with word-level edit distance and reports WER plus substitutions, insertions, and deletions with timestamps. It aligns matched words between the two engines to compute `matched_word_count`, `median_offset_ms`, `p95_offset_ms`, `max_offset_ms`, and `drift_spans_over_250ms`, and the cross-engine agreement rate. Offsets are absolute start-time differences in milliseconds. It writes:
  - `out/captions_checked.srt`, with source-script spelling timed from Scribe word timestamps (whisper.cpp timings fill words Scribe missed, and anything left is interpolated).
  - `out/qc_report.json` and `out/qc_report.md`, with `timestamp_utc`, `commit_sha`, `audio_duration_sec`, per-engine runtime and WER, alignment stats, flagged diffs, and `status`. Status is `PASS` when there are no flagged diffs and no drift spans, otherwise `REVIEW`.
  - Pass only `--scribe` or only `--whisper` for a single-engine check.
- `scripts/summarize_qc.sh` sends `out/qc_report.json` to `agy -p` and writes the reply to `out/qc_summary.md`. `--stub` writes a deterministic summary without calling `agy`. No Gemini API key is used.
- `scripts/run_pipeline.sh` runs all four steps. `--stub` uses the fixtures.

## Fixtures

The fixtures are synthetic. The Scribe stub splits `whisper.cpp` into `whisper cpp`. The whisper.cpp stub hears `Scribe v3` as `scribe v three` and places `fixes technical terms` 380 ms later than Scribe. The stub run therefore ends with `status: REVIEW`, four flagged diffs, and one drift span.

## Tests and GitHub Action

```bash
python3 -m unittest discover -s tests -v
```

The tests cover normalization of both engine formats, WER, mismatch reporting, SRT correction, drift detection, single-engine mode, and the missing-key error.

On push and pull request, `.github/workflows/ci.yml` runs the unit tests, the `--stub` pipeline, and checks that `out/captions_checked.srt` matches the source script word for word and that `out/qc_report.json` has the expected fields and status. No secrets are required. A green run means the checker works on fixtures, not that either engine was called.

## License

MIT. See [LICENSE](LICENSE).
