import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import paired_bootstrap, fit_predict
from representations import represent, permute, matched_blocks, lineage_breadth


class TestMethods(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame([[1, 2, 3, 4], [0, 2, 1, 5], [1, 1, 2, 0], [1, 0, 0, 0]],
                              columns=list("abcd")) / 1000
        self.s = pd.DataFrame({"study": ["a", "a", "b", "b"], "case": [0, 1, 1, 0]})
        self.m = pd.DataFrame({"family": list("AAAB"), "sequence": list("xxzx"),
                               "structure": list("yyyy")}, index=self.x.columns)

    def test_shared_identifiers_are_scoped_by_family(self):
        frames, labels, families = represent(self.x, self.s, self.m)
        self.assertEqual(list(labels), [0, 0, 1])
        self.assertEqual(list(families), ["A", "A", "B"])
        self.assertEqual(frames["MMseqs2"].shape[1], 3)
        np.testing.assert_allclose(frames["Foldseek"].iloc[0], [.006, .004])
        for a in frames.values():
            np.testing.assert_allclose(a.sum(axis=1), self.x.sum(axis=1))

    def test_ambiguous_hierarchy_rejected(self):
        self.m.loc["b", "structure"] = "z"
        with self.assertRaisesRegex(ValueError, "multiple"):
            represent(self.x, self.s, self.m)

    def test_invalid_abundance_rejected(self):
        for value in [-1, np.nan, np.inf]:
            self.x.iloc[0, 0] = value
            with self.assertRaisesRegex(ValueError, "relative abundance"):
                represent(self.x, self.s, self.m)

    def test_row_and_column_order_checked(self):
        with self.assertRaisesRegex(ValueError, "Sample"):
            represent(self.x, self.s.iloc[::-1], self.m)
        with self.assertRaisesRegex(ValueError, "Feature"):
            represent(self.x, self.s, self.m.iloc[::-1])

    def test_constant_in_training_removed(self):
        _, kept = fit_predict(self.x, self.s.case.to_numpy(), np.array([1, 1, 0, 0], bool), "Logistic")
        self.assertEqual(kept, 3)

    def test_control_preserves_counts_in_every_stratum(self):
        seq = pd.DataFrame(np.ones((6, 48)))
        blocks = matched_blocks(seq, np.repeat(["A", "B"], 24))
        labels = pd.Series(np.repeat(np.arange(12), 4))
        out = permute(labels, blocks, np.random.default_rng(9))
        self.assertFalse(labels.equals(out))
        self.assertEqual(len(blocks), 2)
        for idx in blocks:
            self.assertCountEqual(labels.iloc[idx], out.iloc[idx])

    def test_bootstrap_pairing_and_ties(self):
        y = np.array([0, 1, 0, 1])
        v = np.array([.1, .1, .3, .6])
        result = paired_bootstrap(y, {"a": v, "b": v, "flat": v*0}, 42)
        np.testing.assert_array_equal(result["a"], result["b"])
        np.testing.assert_allclose(result["flat"], .5)
        self.assertAlmostEqual(result["a"].mean(), roc_auc_score(y, v), delta=.025)

    def test_lineages_exclude_unannotated_and_duplicate_entries(self):
        ref = pd.DataFrame({"feature": list("aabc"), "genus": ["I", "I", None, "II"],
                            "phylum": ["P"]*4})
        counts, gain = lineage_breadth(self.m, ref)
        self.assertEqual(counts.groups.tolist(), [2, 2, 1])
        self.assertEqual(gain.set_index("rank").loc["genus", "broader"], 2)


if __name__ == "__main__":
    unittest.main()
