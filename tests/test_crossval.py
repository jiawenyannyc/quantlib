"""L1 crossval: purging/embargo, CPCV paths, effective trials, bootstrap, SPA."""
import unittest

import numpy as np
import pandas as pd

from quantlib import crossval as CV


def _perf(T=800, seed=0, n_family=3, n_indep=3, mu=0.0):
    """A family of 3 near-identical configs plus 3 independent ones."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=T)
    shared = rng.normal(mu, 0.01, T)
    cols = {}
    for i in range(n_family):
        cols[f"fam_{i}"] = shared + rng.normal(0, 0.002, T)
    for i in range(n_indep):
        cols[f"ind_{i}"] = rng.normal(mu, 0.01, T)
    return pd.DataFrame(cols, index=idx)


class PurgeTests(unittest.TestCase):
    def test_purge_removes_labels_that_overlap_the_test_block(self):
        ps = CV.PurgedSplit(horizon=5, embargo=0.0)
        tr = ps.train_positions(100, np.arange(40, 50))
        dropped = sorted(set(range(100)) - set(tr))
        # a label at t spans (t, t+5], so t in [35, 39] reaches into the block
        self.assertEqual(dropped, list(range(35, 50)))

    def test_embargo_only_applies_after_the_block(self):
        ps = CV.PurgedSplit(horizon=0, embargo=0.05)      # 5 of 100
        tr = ps.train_positions(100, np.arange(40, 50))
        dropped = sorted(set(range(100)) - set(tr))
        self.assertEqual(dropped, list(range(40, 55)))    # nothing before 40

    def test_non_contiguous_test_blocks_are_each_purged(self):
        """CPCV holds out several groups at once; each needs its own gap."""
        ps = CV.PurgedSplit(horizon=3, embargo=0.0)
        tr = ps.train_positions(100, np.concatenate([np.arange(10, 15),
                                                     np.arange(60, 65)]))
        dropped = set(range(100)) - set(tr)
        self.assertTrue({7, 8, 9}.issubset(dropped))      # before the first run
        self.assertTrue({57, 58, 59}.issubset(dropped))   # before the second
        self.assertNotIn(20, dropped)                     # untouched in between

    def test_zero_horizon_and_embargo_only_drops_the_test_rows(self):
        ps = CV.PurgedSplit(horizon=0, embargo=0.0)
        tr = ps.train_positions(50, np.arange(10, 20))
        self.assertEqual(sorted(set(range(50)) - set(tr)), list(range(10, 20)))


class CPCVTests(unittest.TestCase):
    def test_split_and_path_counts_match_the_combinatorics(self):
        cv = CV.CombinatorialPurgedCV(n_groups=6, n_test=2)
        self.assertEqual(cv.n_splits, 15)     # C(6,2)
        self.assertEqual(cv.n_paths, 5)       # C(5,1)
        idx = pd.bdate_range("2015-01-01", periods=600)
        self.assertEqual(len(list(cv.split(idx))), 15)

    def test_train_and_test_never_intersect(self):
        cv = CV.CombinatorialPurgedCV(n_groups=5, n_test=2, horizon=5,
                                      embargo=0.02)
        idx = pd.bdate_range("2015-01-01", periods=500)
        for train, test, _ in cv.split(idx):
            self.assertEqual(len(train.intersection(test)), 0)

    def test_paths_cover_the_whole_sample_once_each(self):
        perf = _perf(T=600)
        cv = CV.CombinatorialPurgedCV(n_groups=6, n_test=2)
        r = CV.cpcv_selection(perf, cv)
        self.assertEqual(r["n_paths"], 5)
        for c in r["paths"].columns:
            # each path is one complete pass over the sample, in order
            self.assertEqual(len(r["paths"][c].dropna()), len(perf))
            self.assertTrue(r["paths"][c].index.is_monotonic_increasing)

    def test_selection_dispersion_is_reported(self):
        r = CV.cpcv_selection(_perf(T=600), CV.CombinatorialPurgedCV())
        self.assertTrue(np.isfinite(r["sharpe_mean"]))
        self.assertTrue(np.isfinite(r["sharpe_std"]))
        self.assertTrue(0.0 <= r["p_negative"] <= 1.0)

    def test_single_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            CV.cpcv_selection(_perf().iloc[:, :1])


class PBOTests(unittest.TestCase):
    def test_purged_variant_actually_purges(self):
        perf = _perf(T=400)
        r = CV.pbo_cscv_purged(perf, n_splits=8, horizon=5, embargo=0.01)
        self.assertGreater(r["n_purged_mean"], 0)
        self.assertTrue(0.0 <= r["pbo"] <= 1.0)

    def test_pure_noise_gives_pbo_near_one_half(self):
        """With no real edge, the IS-best lands below the OOS median ~half the
        time — the statistic's own sanity check."""
        r = CV.pbo_cscv_purged(_perf(T=1000, seed=7, n_family=0, n_indep=8),
                               n_splits=10)
        self.assertGreater(r["pbo"], 0.25)
        self.assertLess(r["pbo"], 0.75)


class EffectiveTrialsTests(unittest.TestCase):
    def test_correlated_variants_count_as_one_trial(self):
        perf = _perf(n_family=4, n_indep=3)     # 4 clones + 3 independents
        n = CV.effective_n_trials(perf, method="cluster", threshold=0.7)
        self.assertEqual(n, 4.0)                # 1 cluster + 3 singletons
        self.assertLess(n, perf.shape[1])

    def test_independent_configs_count_separately(self):
        perf = _perf(n_family=0, n_indep=5)
        self.assertEqual(CV.effective_n_trials(perf, method="cluster"), 5.0)

    def test_participation_ratio_is_bounded_by_n(self):
        perf = _perf(n_family=4, n_indep=3)
        p = CV.effective_n_trials(perf, method="participation")
        self.assertGreater(p, 1.0)
        self.assertLess(p, perf.shape[1])

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            CV.effective_n_trials(_perf(), method="vibes")


class BootstrapTests(unittest.TestCase):
    def test_interval_brackets_the_point_estimate(self):
        r = CV.bootstrap_sharpe_ci(_perf(T=1000, mu=0.0005)["ind_0"],
                                   n_boot=400, seed=1)
        self.assertLess(r["lo"], r["sharpe"])
        self.assertGreater(r["hi"], r["sharpe"])

    def test_strong_positive_track_excludes_zero(self):
        rng = np.random.default_rng(3)
        r = pd.Series(rng.normal(0.002, 0.005, 1500))     # SR/period 0.4
        out = CV.bootstrap_sharpe_ci(r, n_boot=400, seed=2)
        self.assertGreater(out["lo"], 0.0)
        self.assertGreater(out["p_positive"], 0.99)

    def test_short_track_returns_nan_rather_than_a_number(self):
        self.assertTrue(np.isnan(CV.bootstrap_sharpe_ci(pd.Series([0.01] * 5))["lo"]))


class SPATests(unittest.TestCase):
    def test_noise_family_is_not_significant(self):
        r = CV.spa_test(_perf(T=800, seed=11, n_family=0, n_indep=8), n_boot=300)
        self.assertGreater(r["p_spa"], 0.10)

    def test_a_genuinely_good_config_is_detected(self):
        perf = _perf(T=1200, seed=5, n_family=0, n_indep=5)
        rng = np.random.default_rng(99)
        perf["winner"] = rng.normal(0.0025, 0.005, len(perf))
        r = CV.spa_test(perf, n_boot=400)
        self.assertEqual(r["best"], "winner")
        self.assertLess(r["p_spa"], 0.05)

    def test_spa_is_no_less_conservative_than_the_reality_check(self):
        """Hansen's recentring can only raise the threshold relative to White's,
        so p_SPA <= p_RC — the point of the recentring is that hopeless
        candidates stop lowering the bar."""
        perf = _perf(T=800, seed=13, n_family=0, n_indep=4)
        perf["dud"] = np.random.default_rng(1).normal(-0.01, 0.005, len(perf))
        r = CV.spa_test(perf, n_boot=400)
        self.assertGreater(r["n_recentred"], 0)
        self.assertLessEqual(r["p_spa"], r["p_rc"] + 1e-12)


class TrackRecordTests(unittest.TestCase):
    def test_length_needed_falls_as_the_sharpe_rises(self):
        self.assertLess(CV.min_track_record_length(0.10),
                        CV.min_track_record_length(0.05))

    def test_non_positive_sharpe_never_gets_there(self):
        self.assertEqual(CV.min_track_record_length(-0.01), np.inf)
        self.assertEqual(CV.min_track_record_length(0.0), np.inf)


if __name__ == "__main__":
    unittest.main()
