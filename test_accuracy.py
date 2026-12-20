"""Offline evidence checks. The Q4 block test uses optional CPU Torch."""

import json
import unittest
from importlib.util import find_spec

from accuracy_report import DATA, report, rows
from check_lookup import grade, query


class AccuracyTests(unittest.TestCase):
    def test_replay(self):
        self.assertEqual(
            report(), json.loads((DATA / "summary.json").read_text(encoding="utf8"))
        )
        self.assertEqual(
            report()["strict"]["main"], {"bf16": 19, "unpacked": 28, "compatible": 29}
        )

    def test_stages(self):
        records = rows(DATA / "stages.jsonl")
        self.assertEqual(len(records), 8)
        self.assertEqual(records[:4], records[4:][::-1])
        self.assertEqual(
            [r["mode"] for r in records[:4]], ["host", "mm", "mm+attn", "mm+attn+swa"]
        )
        for record in records:
            self.assertEqual(len(record["sha256_256"]), 24)
            self.assertEqual(set(record["answers"]), {"255", "256", "257"})
        a, b = records[2:4]
        self.assertEqual(a["sha256_256"][:4], b["sha256_256"][:4])
        self.assertNotEqual(a["sha256_256"][4], b["sha256_256"][4])
        self.assertEqual(a["answers"]["256"], "K009 = 1486")
        self.assertEqual(b["answers"]["256"], "2106")

    def test_layer_traces(self):
        traces = rows(DATA / "layers.jsonl")
        self.assertEqual(len({r["id"] for r in traces}), 13)
        for r in traces:
            self.assertEqual(len(r["relative_l2_by_layer"]), 24)
            if r["tokens"] < 128:
                self.assertTrue(r["embedding_equal"])
        example = next(r for r in traces if r["id"] == "boundary-256")
        self.assertEqual(example["torch"]["top"], "K")
        self.assertEqual(example["flm_residual"]["top"], "210")

    def test_table_sweep(self):
        data = rows(DATA / "lookup.jsonl")
        self.assertEqual(len(data), 120)
        self.assertEqual(len({(r["mode"], r["variant"], r["key"]) for r in data}), 120)
        for r in data:
            text, expected = query(r["key"], r["variant"])
            self.assertEqual(expected, r["expected"])
            self.assertIn(f"K{r['key']:03} = {expected}\n", text)
            for k, v in grade(r["answer"], expected).items():
                self.assertEqual(v, r[k])
        self.assertFalse(grade("2106 or 1486", "1486")["value"])
        self.assertFalse(grade("11486", "1486")["value"])

    @unittest.skipUnless(
        find_spec("torch") and find_spec("safetensors"),
        "requires optional CPU reference dependencies",
    )
    def test_unpack(self):
        import torch

        from unpack_lfm3 import fill

        blocks = torch.zeros((4, 5120), dtype=torch.int8)
        params = blocks[:, :1024].view(torch.bfloat16).reshape(4, 2, 8, 32)
        params[:, 0, :, :] = 2
        params[2, 1, 1, 16] = 3
        blocks[:, 1024] = -15  # 0xf1
        blocks[2, 1024 + (256 + 32) * 8] = 8
        out = torch.empty((64, 512), dtype=torch.bfloat16)
        for signed, high, row in [(True, -2, -13), (False, 30, 19)]:
            fill(out, blocks, signed)
            self.assertEqual(out[0, 0].item(), 2)
            self.assertEqual(out[1, 256].item(), high)
            self.assertEqual(out[48, 32].item(), row)
        with self.assertRaises(ValueError):
            fill(out, blocks[:3], True)


if __name__ == "__main__":
    unittest.main()
