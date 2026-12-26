import json, unittest, sys, math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from bayesian_ai import posterior,ai_posterior,log_likelihood_ratio
from cognitive_model import cognitive_posterior
from generate_data import generate_tasks
from analyze_results import exact_weights,exact_summary,predictions
P=json.loads((ROOT/"parameters.json").read_text(encoding="utf-8"))
class Tests(unittest.TestCase):
    def test_hand_calculation(self):
        for prior in [.25,.5,.75]:
            a=.6**4*.4**2*prior; b=.4**4*.6**2*(1-prior)
            self.assertAlmostEqual(float(posterior(4,6,prior)),a/(a+b),places=12)
    def test_zero_evidence(self):
        self.assertAlmostEqual(float(posterior(0,0,.75)),.75)
    def test_evidence_direction(self):
        self.assertTrue(np.all(np.diff(posterior(np.arange(7),6))>0))
    def test_neutral_invariant(self):
        self.assertTrue(np.array_equal(ai_posterior(np.arange(7),6,.25,0),ai_posterior(np.arange(7),6,.75,0)))
    def test_anchored_tracks_prior(self):
        self.assertTrue(np.all(ai_posterior(np.arange(7),6,.75,1)>ai_posterior(np.arange(7),6,.25,1)))
    def test_cognitive_full_weights_match_ai(self):
        self.assertTrue(np.allclose(cognitive_posterior(np.arange(7),6,.75,1,1),ai_posterior(np.arange(7),6,.75,1)))
    def test_unbiased_full_evidence_matches_normative(self):
        self.assertTrue(np.allclose(cognitive_posterior(np.arange(7),6,.75,0,1),posterior(np.arange(7),6,.5)))
    def test_symmetry_and_exact(self):
        k,w,r=exact_weights(6,P);self.assertAlmostEqual(w.sum(),1)
        self.assertTrue(np.allclose(w,w[::-1]))
        self.assertTrue(np.allclose(r,posterior(k,6)))
        self.assertEqual(exact_summary(6,P)[1]["gap_pp"],0)
    def test_seed_reproducible(self):
        a=list(generate_tasks(P));b=list(generate_tasks(P))
        for x,y in zip(a,b):
            self.assertEqual(x[0],y[0]);self.assertTrue(np.array_equal(x[1],y[1]));self.assertTrue(np.array_equal(x[2],y[2]))
    def test_bounds_and_invalid(self):
        pred=posterior(np.array([0,1000]),1000)
        self.assertTrue(np.all((pred>=0)&(pred<=1)))
        with self.assertRaises(ValueError):log_likelihood_ratio(7,6)
    def test_expected_brier_optimum(self):
        for n in P["sample_sizes"]:
            r=exact_summary(n,P);self.assertLessEqual(r[1]["brier"],r[0]["brier"]+1e-12);self.assertLessEqual(r[1]["brier"],r[2]["brier"]+1e-12)
if __name__=="__main__":unittest.main()
