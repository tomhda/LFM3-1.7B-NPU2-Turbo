import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark import ask
from build import MM, digest
from runtime import server
from summarize import summarize


class Regression(unittest.TestCase):
    def test_fixture(self):
        cases = json.loads(
            Path(__file__).with_name("cases.json").read_text(encoding="utf8")
        )
        for field in ("id", "prompt"):
            self.assertEqual(len({q[field] for q in cases}), 56)
        self.assertTrue(all(q["expected"].strip() for q in cases))

    def test_bad_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / MM).parent.mkdir(parents=True)
            names = ["flm.exe", "gemm.dll", "lfm3_npu.dll", str(MM)]
            for n in names:
                (p / n).write_bytes(n.encode())
            (p / "turbo.sha256").write_text(
                "".join(digest(p / n) + "  " + n + "\n" for n in names)
            )
            (p / MM).write_bytes(b"other kernel")
            with (
                patch("runtime.EXE_HASH", digest(p / "flm.exe")),
                self.assertRaisesRegex(ValueError, "Mismatched build"),
                server(p, "compact"),
            ):
                self.fail("should refuse a mismatched kernel")

    def test_empty_result(self):
        from io import BytesIO

        data = {
            "usage": {
                "prompt_tokens_details": {"cached_tokens": 0},
                "prompt_tokens": 23,
                "completion_tokens": 48,
            }
        }
        with patch(
            "benchmark.client.open",
            return_value=BytesIO(("data: " + json.dumps(data) + "\n").encode()),
        ):
            row = ask("http://127.0.0.1", "sample")
            self.assertIsNone(row["ttft_ms"])
            self.assertEqual(row["answer"], "")

    def test_replay(self):
        folder = Path(__file__).parent
        self.assertEqual(
            summarize(folder / "results.jsonl"),
            json.loads((folder / "summary.json").read_text()),
        )


if __name__ == "__main__":
    unittest.main()
