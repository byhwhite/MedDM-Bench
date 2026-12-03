"""Offline tests of identical item selection across multimodal input arms."""
from argparse import Namespace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "staging/v3-mm-smoke-20261002"
spec = importlib.util.spec_from_file_location("mmpair", ROOT / "runs/run_mm_v3.py")
mm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mm)


@unittest.skipUnless(DATA.exists(), "restricted smoke data not mounted")
class PairingTest(unittest.TestCase):
    def test_shared_selection_and_read_cases(self):
        data = mm.Data(DATA)
        ids = [item.item_id for item in data.items if data.cases[data.case_of(item)]["report"]][:12]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ids.json"
            path.write_text(json.dumps({"item_ids": ids}))
            args = Namespace(provider="openai", model="offline", stage="answer", condition="text",
                             item_ids=path, reader_work=None, image_root="unused", image_max_side=1024,
                             response_format="json_schema", max_tokens=8192)
            selected = []
            for condition in ("text", "text_report", "text_image"):
                args.condition = condition
                arm = mm.Arm(args, data)
                units, skipped = arm.units()
                selected.append([unit[0] for unit in units])
                self.assertEqual(len(units), 12)
                self.assertNotIn("no_report", skipped)
                self.assertIsNotNone(arm.describe()["item_ids_sha256"])
            self.assertEqual(selected, [ids] * 3)
            args.stage = "read"
            units, _ = mm.Arm(args, data).units()
            self.assertEqual({unit[2] for unit in units}, {data.case_of(item) for item in data.items if item.item_id in ids})
            path.write_text(json.dumps({"item_ids": ids + [ids[0]]}))
            with self.assertRaises(SystemExit):
                mm.Arm(args, data)
            path.write_text(json.dumps({"item_ids": ["unknown"]}))
            with self.assertRaises(SystemExit):
                mm.Arm(args, data)


if __name__ == "__main__":
    unittest.main()
