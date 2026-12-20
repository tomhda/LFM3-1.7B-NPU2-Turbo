import json
import tempfile
import unittest
from inspect import signature
from pathlib import Path
from unittest.mock import patch

from check_lookup import grade
from check_swa import LENGTHS, lookup
from runtime import server
from summarize import summarize

DATA = Path(__file__).parent / "accuracy"


def records(name):
    return [
        json.loads(line)
        for line in (DATA / name).read_text(encoding="utf8").splitlines()
    ]


class SlidingAttention(unittest.TestCase):
    def test_explicit_opt_in(self):
        self.assertEqual(signature(server).parameters["swa"].default, "npu")
        with patch("runtime.subprocess.Popen") as launch:
            for profile, swa, mode in (
                ("compatible", "bad", None),
                ("stock", "cpu", None),
                ("compatible", "auto", "mm"),
            ):
                with (
                    self.assertRaises(ValueError),
                    server(Path("."), profile, swa=swa, prefill_mode=mode),
                ):
                    self.fail("Unexpected startup")
            launch.assert_not_called()

    def test_paired_answers(self):
        seen = set()
        for name, ascending in (
            ("swa_random.jsonl", False),
            ("swa_ascending.jsonl", True),
        ):
            rows = records(name)
            pairs = {(r["tokens"], r["trial"], r["swa"]): r for r in rows}
            self.assertEqual(len(rows), 128)
            self.assertEqual(len(pairs), len(rows))
            for n in LENGTHS:
                for t in range(8):
                    text, expected = lookup(n, t, ascending)
                    _, *body, question = text.splitlines()
                    key = question.split()[-1].rstrip("?")
                    self.assertEqual(
                        dict(line.split(" = ") for line in body)[key], expected
                    )
                    self.assertNotIn(tuple(body), seen)
                    seen.add(tuple(body))
                    for mode in ("npu", "auto"):
                        row = pairs[n, t, mode]
                        self.assertEqual(row["expected"], expected)
                        self.assertEqual(
                            grade(row["answer"], expected),
                            {k: row[k] for k in ("exact", "value")},
                        )
                        self.assertTrue(0 < row["ttft_ms"] <= row["elapsed_ms"])

    def test_turbo_default_matches_previous_runs(self):
        recorded = [
            json.loads(line)
            for line in (DATA.parent / "results.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        ]

        def responses(run):
            return {r["id"]: r["answer"] for r in run["rows"]}

        npu = responses(records("swa_turbo_npu.jsonl")[0])
        auto = responses(records("swa_turbo_auto.jsonl")[0])
        self.assertEqual(
            [responses(run) for run in recorded if run["profile"] == "turbo"],
            [npu, npu],
        )
        self.assertEqual(npu.keys(), auto.keys())
        self.assertEqual(sum(npu[k] != auto[k] for k in npu), 6)
        for mode, score in (("npu", 28), ("auto", 27)):
            stats = summarize(DATA / f"swa_turbo_{mode}.jsonl")["turbo"]
            self.assertEqual(stats["swa"], mode)
            self.assertEqual(stats["by_length"]["all"]["exact"], score)

    def test_mixed_policies_cannot_be_pooled(self):
        with tempfile.TemporaryDirectory() as folder:
            mixed = Path(folder) / "mixed.jsonl"
            mixed.write_bytes(
                b"".join(
                    (DATA / f"swa_turbo_{mode}.jsonl").read_bytes()
                    for mode in ("npu", "auto")
                )
            )
            with self.assertRaisesRegex(ValueError, "separately"):
                summarize(mixed)

    def test_routing(self):
        rows = records("swa_routes.jsonl")
        self.assertEqual(len(rows), 12)
        by_key = {(r["tokens"], r["swa"]): r for r in rows}
        for n in (256, 512, 513, 1582):
            cpu, dev, auto = (by_key[n, m] for m in ("cpu", "npu", "auto"))
            self.assertEqual(len(auto["sha256"]), 24)
            self.assertEqual(auto["sha256"], (cpu if n <= 512 else dev)["sha256"])
            self.assertEqual(cpu["sha256"][:4], dev["sha256"][:4])
            self.assertNotEqual(cpu["sha256"][4], dev["sha256"][4])
        for row in records("stages.jsonl"):
            mode = {"mm+attn": "cpu", "mm+attn+swa": "npu"}.get(row["mode"])
            if mode:
                self.assertEqual(row["sha256_256"], by_key[256, mode]["sha256"])
        answers = by_key[256, "auto"]["answers"]
        for n in ("255", "256", "257"):
            self.assertTrue(grade(answers[n], "1486")["value"])
        self.assertEqual(answers["2049"], by_key[256, "npu"]["answers"]["2049"])

    def test_fixed_input_errors(self):
        rows = json.loads((DATA / "swa_numerics.json").read_text(encoding="utf8"))
        self.assertEqual(len(rows), 15)
        self.assertEqual(
            {(r["n"], r["layer"]) for r in rows},
            {(n, j) for n in (129, 256, 257) for j in (4, 8, 12, 16, 20)},
        )
        for row in rows:
            self.assertLess(row["cpu"], 1e-4)
            self.assertGreater(row["npu"], row["cpu"])
            self.assertGreater(row["npu_first"], 0)
