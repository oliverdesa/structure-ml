"""Guard against silently changing the claims in the accompanying README."""
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"


class TestSnapshot(unittest.TestCase):
    def test_cohort_counts_and_models(self):
        d = pd.read_csv(ROOT/"metrics.csv")
        self.assertEqual(len(d), 24)
        self.assertFalse(d.duplicated(["model", "level", "study"]).any())
        self.assertTrue((d.train + d.cases + d.controls == 786).all())
        self.assertEqual(d.drop_duplicates("study").cases.sum(), 360)
        scores = d.groupby(["level", "model"]).auc.mean().unstack()
        np.testing.assert_allclose(scores.loc[["UniRef100", "MMseqs2", "Foldseek", "Family"]],
                                   [[.645, .612], [.669, .645], [.638, .645], [.455, .447]], atol=.0005)
        paired = d[d.level == "MMseqs2"]
        self.assertTrue((paired.delta_low < 0).all() and (paired.delta_high > 0).all())

    def test_comparator_designs(self):
        d = pd.concat([pd.read_csv(ROOT/"within_family.csv"),
                       pd.read_csv(ROOT/"controls.csv").assign(control="Matched")])
        self.assertEqual(len(d), 450)
        self.assertTrue(d.groupby(["study", "control"]).trial.nunique().eq(50).all())
        self.assertTrue(d.features.eq(240).all())
        self.assertTrue(d.fraction_changed.between(.01, 1).all())
        scores = d.groupby("control").auc.mean()
        np.testing.assert_allclose(scores.loc[["UniRef100", "MMseqs2", "Matched"]],
                                   [.560, .652, .636], atol=.0005)
        targets = pd.read_csv(ROOT/"metrics.csv").query("model=='Forest' and level=='Foldseek'")
        joined = d.merge(targets, on="study", validate="many_to_one")
        self.assertTrue((joined.query("control=='UniRef100'").eval("auc_x < auc_y")).all())

    def test_lineage_coverage(self):
        g = pd.read_csv(ROOT/"gain.csv").set_index("rank")
        self.assertEqual(g.loc["genus", ["groups", "broader", "single", "single_to_multiple"]].tolist(),
                         [97, 78, 32, 27])
