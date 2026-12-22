import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dspark
import runtime
from summarize_dspark import metrics, summarize


class DraftTests(unittest.TestCase):
    def test_no_draft_on_legacy_build(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("runtime.digest", return_value=runtime.LEGACY_EXE_HASH),
            self.assertRaisesRegex(ValueError, "1.0.17"),
            runtime.server(Path(folder), "stock", dspark=True),
        ):
            self.fail("unexpected launch")

    def test_uncached_stream(self):
        usage = {
            "prompt_tokens": 8,
            "completion_tokens": 2,
            "prefill_duration_ttft": 0.1,
            "decoding_duration": 0.02,
            "prompt_tokens_details": {"cached_tokens": 0},
        }

        def response():
            events = [
                {
                    "model": runtime.DSPARK,
                    "choices": [
                        {"delta": {"content": "東京"}, "finish_reason": "stop"}
                    ],
                },
                {"usage": usage},
            ]
            return io.BytesIO(
                b"".join(b"data: " + json.dumps(e).encode() + b"\n" for e in events)
            )

        with patch.object(dspark.client, "open", return_value=response()) as mock:
            row = dspark.request("http://localhost", runtime.DSPARK, "test", 48)
            body = json.loads(mock.call_args.args[0].data)
            self.assertFalse(body["think"])
            self.assertFalse(body["cache_prompt"])
            self.assertEqual(body["model"], runtime.DSPARK)
            self.assertEqual(row["answer"], "東京")
            self.assertEqual(row["prefill_ms"], 100)
            self.assertEqual(row["decode_ms"], 20)
        usage["prompt_tokens_details"]["cached_tokens"] = 1
        with (
            patch.object(dspark.client, "open", return_value=response()),
            self.assertRaisesRegex(RuntimeError, "cached"),
        ):
            dspark.request("http://localhost", runtime.DSPARK, "test", 48)

    def test_weighted_speed_and_missing_text(self):
        row = {
            "ttft_ms": None,
            "prefill_ms": 10,
            "elapsed_ms": 100,
            "answer": "",
            "finish": "length",
            "generated": 1,
            "decode_ms": 10,
        }
        other = dict(
            row, ttft_ms=13, answer="ok", finish="stop", generated=2, decode_ms=90
        )
        result = metrics([row, other])
        self.assertEqual(result["decode_tps"], 30)
        self.assertEqual(result["first_ms"], 13)
        self.assertEqual(result["blank"], 1)
        self.assertEqual(result["capped"], 1)
        with self.assertRaises(ValueError):
            summarize([])

    def test_all_passes(self):
        cases = json.loads(Path(__file__).with_name("cases.json").read_bytes())
        self.assertTrue(dspark.IDS <= {q["id"] for q in cases})
        records = []
        for rep in (0, 1):
            for profile in ("stock", "turbo"):
                for model in (runtime.MODEL, runtime.DSPARK):
                    rows = [
                        {
                            "id": k,
                            "ttft_ms": 3,
                            "prefill_ms": 2,
                            "elapsed_ms": 5,
                            "answer": "ok",
                            "finish": "stop",
                            "tokens": 64,
                            "generated": 1,
                            "decode_ms": 1,
                            "correct": True,
                        }
                        for k in dspark.IDS.union(dspark.GENERATE)
                    ]
                    records.append(
                        {
                            "target": "one",
                            "draft": "two",
                            "profile": profile,
                            "model": model,
                            "rep": rep,
                            "rows": rows,
                            "private_gib": 5,
                        }
                    )
        records[-1]["rows"][0]["answer"] = "other"
        result = summarize(records)["turbo+dspark"]
        self.assertEqual(result["same_as_stock"], 29)
        self.assertEqual(len(result["changed_with_draft"]), 1)
        records[-1]["target"] = "three"
        with self.assertRaisesRegex(ValueError, "one target"):
            summarize(records)
