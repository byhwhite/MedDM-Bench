"""Independent numerical checks; no dataset, image, credential or network access."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mmscoring", ROOT / "runs/run_mm_v3.py")
mm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mm)


class ScoringTest(unittest.TestCase):
    def test_auc_against_pairwise_oracle_and_rank_sum(self):
        rng = np.random.default_rng(20261003)
        for n in (2, 5, 31, 212):
            y = np.arange(n) % 2
            for p in (rng.random(n), np.round(rng.random(n), 1), np.zeros(n), 1-y):
                positive, negative = p[y == 1], p[y == 0]
                oracle = np.mean((positive[:, None] > negative).astype(float)
                                 + .5 * (positive[:, None] == negative))
                ranks = rankdata(p, method="average")
                rank_auc = (ranks[y == 1].sum() - len(positive)*(len(positive)+1)/2)/(len(positive)*len(negative))
                self.assertAlmostEqual(mm.auroc(y, p), oracle, places=12)
                self.assertAlmostEqual(mm.auroc(y, p), rank_auc, places=12)
        self.assertIsNone(mm.auroc(np.ones(3), np.arange(3)))

    def test_brier_ece_and_endpoints(self):
        y = np.array([0., 1., 1., 0.])
        p = np.array([0., 1., .5, .5])
        w = np.array([3., 1., 2., 4.])
        got = mm.noul_metrics(y, p, w)
        self.assertEqual(got["brier_balanced"], .125)
        self.assertEqual(got["brier_natural_ipw"], .15)
        self.assertAlmostEqual(mm.ece(y, p, w), .1)
        self.assertAlmostEqual(mm.ece(y, y, w), 0.)

    def test_invalid_reader_is_not_fixed_or_imputed(self):
        import json
        base = {"findings": {f: .5 for f in mm.CHEXPERT}, "impression": "Test-only interpretation."}
        out = mm.parse_reading(json.dumps(base))
        self.assertEqual(set(out["finding_probabilities"]), set(mm.CHEXPERT))
        base["findings"].pop("Edema")
        with self.assertRaises(mm.ProviderError):
            mm.parse_reading(json.dumps(base))
        base["findings"]["Edema"] = 2
        with self.assertRaises(mm.ProviderError):
            mm.parse_reading(json.dumps(base))


if __name__ == "__main__":
    unittest.main()
