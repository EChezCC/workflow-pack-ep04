from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
FIXTURES = ROOT / "fixtures"
sys.path.insert(0, str(SCRIPTS))

import diff_captions  # noqa: E402
import transcribe_scribe  # noqa: E402
import transcribe_whisper  # noqa: E402


def run_stub_pipeline(out: Path) -> None:
    env = dict(os.environ, OUT_DIR=str(out))
    env.pop("ELEVENLABS_API_KEY", None)
    subprocess.run([str(SCRIPTS / "run_pipeline.sh"), "--stub"], cwd=ROOT, env=env, check=True,
                   capture_output=True, text=True)


class NormalizationTests(unittest.TestCase):
    def test_scribe_drops_spacing_and_pins_model(self) -> None:
        raw = json.loads((FIXTURES / "scribe_stub.json").read_text(encoding="utf-8"))
        n = transcribe_scribe.normalize(raw, 0.0)
        self.assertEqual(n["model_id"], "scribe_v3")
        self.assertEqual(len(n["words"]), 54)
        self.assertTrue(all(w["text"].strip() for w in n["words"]))
        self.assertEqual(n["estimated_credits"], round(22.7 / 60 * 330))
        self.assertEqual(set(n), {"engine", "model_id", "duration_sec", "elapsed_sec", "estimated_credits", "words"})

    def test_whisper_cpp_json_to_schema(self) -> None:
        raw = json.loads((FIXTURES / "whisper_stub.json").read_text(encoding="utf-8"))
        n = transcribe_whisper.normalize(raw, "stub", 0.0)
        self.assertEqual(n["engine"], "whisper.cpp")
        self.assertEqual(n["estimated_credits"], 0)
        self.assertEqual(n["words"][0], {"text": "This", "start": 0.2, "end": 0.56})
        self.assertIn("three", [w["text"] for w in n["words"]])


class DiffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        run_stub_pipeline(cls.out)
        cls.report = json.loads((cls.out / "qc_report.json").read_text(encoding="utf-8"))
        cls.srt = (cls.out / "captions_checked.srt").read_text(encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_wer(self) -> None:
        self.assertAlmostEqual(self.report["engines"]["scribe"]["wer"], 2 / 53, places=4)
        self.assertAlmostEqual(self.report["engines"]["whisper"]["wer"], 2 / 53, places=4)

    def test_mismatch_reporting(self) -> None:
        scribe = self.report["engines"]["scribe"]
        whisper = self.report["engines"]["whisper"]
        self.assertEqual([s["heard"] for s in scribe["substitutions"]], ["cpp"])
        self.assertEqual([s["heard"] for s in scribe["insertions"]], ["whisper"])
        self.assertEqual(scribe["substitutions"][0]["script"], "whisper.cpp")
        self.assertEqual([s["heard"] for s in whisper["substitutions"]], ["three"])
        self.assertEqual([s["heard"] for s in whisper["insertions"]], ["v"])
        self.assertEqual(whisper["substitutions"][0]["script"], "v3")
        for s in scribe["substitutions"] + whisper["substitutions"]:
            self.assertIsInstance(s["start"], float)
        self.assertEqual(len(self.report["flagged_diffs"]), 4)

    def test_srt_uses_source_spelling(self) -> None:
        self.assertIn("whisper.cpp", self.srt)
        self.assertIn("Scribe v3", self.srt)
        self.assertIn("agy -p", self.srt)
        self.assertNotRegex(self.srt, r"whisper cpp")
        self.assertNotRegex(self.srt, r"(?i)v three")
        source = (FIXTURES / "source_script.txt").read_text(encoding="utf-8").split()
        body = [ln for ln in self.srt.splitlines() if ln and not ln.isdigit() and "-->" not in ln]
        self.assertEqual(" ".join(body).split(), source)
        times = re.findall(r"(\d\d:\d\d:\d\d,\d\d\d) --> (\d\d:\d\d:\d\d,\d\d\d)", self.srt)
        self.assertTrue(times)
        self.assertTrue(all(a < b for a, b in times))
        # whisper.cpp keeps the Scribe timing span of its two heard pieces (7.34-7.70 s).
        self.assertEqual(self.report["caption_timing_counts"]["interpolated"], 0)

    def test_drift_detection(self) -> None:
        a = self.report["alignment"]
        self.assertEqual(a["matched_word_count"], 51)
        self.assertEqual(a["max_offset_ms"], 380.0)
        self.assertEqual(len(a["drift_spans_over_250ms"]), 1)
        span = a["drift_spans_over_250ms"][0]
        self.assertEqual((span["first_word"], span["last_word"], span["words"]), ("fixes", "terms", 3))

    def test_report_fields_and_status(self) -> None:
        for key in ("timestamp_utc", "commit_sha", "audio_duration_sec", "engines", "alignment", "flagged_diffs", "status"):
            self.assertIn(key, self.report)
        self.assertEqual(self.report["status"], "REVIEW")
        self.assertTrue((self.out / "qc_report.md").is_file())
        self.assertTrue((self.out / "qc_summary.md").is_file())

    def test_perfect_transcripts_pass(self) -> None:
        words = [{"text": t, "start": i * 0.5, "end": i * 0.5 + 0.4}
                 for i, t in enumerate((FIXTURES / "source_script.txt").read_text(encoding="utf-8").split())]
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a", "b"):
                Path(tmp, f"{name}.json").write_text(json.dumps({"words": words, "duration_sec": 30}), encoding="utf-8")
            subprocess.run([sys.executable, str(SCRIPTS / "diff_captions.py"), "--script", str(FIXTURES / "source_script.txt"),
                            "--scribe", f"{tmp}/a.json", "--whisper", f"{tmp}/b.json", "--out-dir", f"{tmp}/out"], check=True,
                           capture_output=True)
            r = json.loads(Path(tmp, "out", "qc_report.json").read_text(encoding="utf-8"))
        self.assertEqual(r["status"], "PASS")
        self.assertEqual(r["engines"]["scribe"]["wer"], 0.0)

    def test_single_engine_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, str(SCRIPTS / "transcribe_whisper.py"), "--stub", str(FIXTURES / "whisper_stub.json"),
                            "--out", f"{tmp}/w.json"], check=True, capture_output=True)
            subprocess.run([sys.executable, str(SCRIPTS / "diff_captions.py"), "--script", str(FIXTURES / "source_script.txt"),
                            "--whisper", f"{tmp}/w.json", "--out-dir", f"{tmp}/out"], check=True, capture_output=True)
            r = json.loads(Path(tmp, "out", "qc_report.json").read_text(encoding="utf-8"))
            srt = Path(tmp, "out", "captions_checked.srt").read_text(encoding="utf-8")
        self.assertEqual(r["mode"], "single-engine (whisper)")
        self.assertIsNone(r["alignment"])
        self.assertIn("Scribe v3", srt)

    def test_deletion_reported(self) -> None:
        cmp = diff_captions.compare_to_script(["a", "b", "c"], ["a", "b", "c"],
                                              [{"text": "a", "start": 0, "end": 1}, {"text": "c", "start": 2, "end": 3}])
        self.assertEqual([d["script"] for d in cmp["deletions"]], ["b"])


class SecretHandlingTests(unittest.TestCase):
    def test_missing_key_fails_without_network(self) -> None:
        env = dict(os.environ)
        env.pop("ELEVENLABS_API_KEY", None)
        proc = subprocess.run([sys.executable, str(SCRIPTS / "transcribe_scribe.py"), "--check-credits"],
                              env=env, capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ELEVENLABS_API_KEY is not set", proc.stderr)


if __name__ == "__main__":
    unittest.main()
