import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark import ask
from build import MM, digest
from check_passes import EXTRAS
from runtime import PROFILES, profile_options, server
from summarize import summarize


class Regression(unittest.TestCase):
    def test_fixture(self):
        cases = json.loads(
            Path(__file__).with_name("cases.json").read_text(encoding="utf8")
        )
        for field in ("id", "prompt"):
            self.assertEqual(len({q[field] for q in cases}), 56)
        self.assertTrue(all(q["expected"].strip() for q in cases))

    def test_memory_profiles(self):
        settings = {k: profile_options(k, 16) for k in PROFILES}
        self.assertEqual(settings["stock"], {})
        self.assertEqual(settings["compatible"]["LFM3_PREFILL_MIN"], "128")
        self.assertEqual(settings["compatible"]["LFM3_RESIDENT_LAYERS"], "0")
        self.assertEqual(settings["compatible"]["FLM_PREFILL_THREADS"], "16")
        for mode, n in [("compact", 0), ("balanced", 8), ("turbo", 24)]:
            self.assertEqual(settings[mode]["LFM3_PREFILL_MIN"], "48")
            self.assertEqual(settings[mode]["LFM3_RESIDENT_LAYERS"], str(n))
            self.assertEqual(settings[mode]["FLM_PREFILL_THREADS"], "4")
        self.assertEqual(profile_options("compatible", 8)["FLM_PREFILL_THREADS"], "8")

    def test_compatible_answers_and_cache_parity(self):
        for name in ("results.jsonl", "results-v0.2.0.jsonl"):
            with self.subTest(name):
                self.check_parity(Path(__file__).with_name(name))

    def check_parity(self, path):
        rows = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
        by_profile = {name: [] for name in PROFILES}
        for row in rows:
            by_profile[row["profile"]].append(
                {a["id"]: (a["tokens"], a["answer"]) for a in row["rows"]}
            )
        for name, passes in by_profile.items():
            self.assertEqual(len(passes), 2)
            self.assertEqual(passes[0], passes[1], name)
        self.assertEqual(by_profile["stock"], by_profile["compatible"])
        self.assertEqual(by_profile["compact"], by_profile["balanced"])
        self.assertEqual(by_profile["compact"], by_profile["turbo"])

    def test_layer_and_threshold_evidence(self):
        folder = Path(__file__).parent
        records = [
            json.loads(line)
            for line in (folder / "layers.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        ]
        changed = summarize(folder / "results.jsonl")["compact"]["different_vs_stock"]
        self.assertEqual(len(records), 6)
        long_cases = {"boundary-128": 128, "boundary-129": 129, "table-56": 1582}
        self.assertEqual(
            sorted(r["id"] for r in records), sorted([*changed, *long_cases])
        )
        for record in records:
            stock = record["stock"]
            self.assertEqual(len(stock["sha256"]), 24)
            for digest_value in stock["sha256"]:
                self.assertRegex(digest_value, r"^[a-f0-9]{64}$")
            self.assertEqual(stock, record["compatible"])
            if record["id"] in long_cases:
                self.assertEqual(stock["tokens"], long_cases[record["id"]])
                continue
            self.assertEqual(stock["answer"], record["compact128"])
            self.assertNotEqual(stock["answer"], record["stock48"])
            self.assertEqual(record["stock48"], record["compact48"])

    def test_low_memory_refuses_residency_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / MM).parent.mkdir(parents=True)
            names = ["flm.exe", "gemm.dll", "lfm3_npu.dll", str(MM)]
            for name in names:
                (p / name).write_bytes(b"LFM3_RESIDENT_LAYERS")
            (p / "turbo.sha256").write_text(
                "".join(digest(p / n) + "  " + n + "\n" for n in names)
            )
            with (
                patch("runtime.EXE_HASH", digest(p / "flm.exe")),
                patch("runtime.power", return_value="default"),
                patch("runtime.psutil.virtual_memory") as memory,
                patch("runtime.subprocess.Popen") as spawn,
            ):
                for profile, minimum in [("balanced", 5), ("turbo", 7)]:
                    memory.return_value.available = minimum * 2**30 - 1
                    with (
                        self.assertRaisesRegex(
                            RuntimeError, f"Less than {minimum} GiB"
                        ),
                        server(p, profile),
                    ):
                        self.fail("memory check skipped")
                spawn.assert_not_called()

    def test_pass_boundary_outputs(self):
        records = [
            json.loads(line)
            for line in Path(__file__)
            .with_name("passes.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        ]
        answers = {(row["profile"], row["tokens"]): row["answer"] for row in records}
        self.assertEqual(len(records), len(PROFILES) * len(EXTRAS))
        for length in EXTRAS:
            reference = answers["stock", length]
            self.assertTrue(reference.strip())
            for profile in PROFILES:
                self.assertEqual(answers[profile, length], reference, (profile, length))

    def test_long_comparison(self):
        path = Path(__file__).with_name("long.jsonl")
        rows = [
            json.loads(line) for line in path.read_text(encoding="utf8").splitlines()
        ]
        self.assertEqual(
            [r["profile"] for r in rows],
            ["stock", "previous", "compatible", "compatible", "previous", "stock"],
        )
        order = [r["id"] for r in rows[0]["rows"]]
        for i, row in enumerate(rows):
            self.assertEqual(
                [r["id"] for r in row["rows"]], order if i < 3 else order[::-1]
            )
        for mode, group in summarize(path, long_only=True).items():
            self.assertEqual(group["by_length"]["128plus"]["count"], 16, mode)
            self.assertEqual(group["by_length"]["all"]["unique"], 8, mode)
            self.assertEqual(group["unstable"], [], mode)
            self.assertEqual(group["different_vs_stock"], [], mode)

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

            (p / MM).write_bytes(str(MM).encode())
            with (
                patch("runtime.EXE_HASH", digest(p / "flm.exe")),
                self.assertRaisesRegex(ValueError, "Rebuild"),
                server(p, "compatible"),
            ):
                self.fail("should refuse an earlier patch")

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
        for version in ("", "-v0.2.0"):
            self.assertEqual(
                summarize(folder / f"results{version}.jsonl"),
                json.loads((folder / f"summary{version}.json").read_text()),
            )


if __name__ == "__main__":
    unittest.main()
