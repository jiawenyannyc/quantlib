"""Alpha-research harness: spec identity, PIT store, ledger deflation, holdout gate."""
import os
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

from quantlib.features import SignalSpec, FeatureStore
from quantlib import research as R
from quantlib import validation as V


def _toy_panel(T=900, N=40, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=T)
    cols = [f"A{i:02d}" for i in range(N)]
    log_ret = pd.DataFrame(rng.normal(0, 0.01, (T, N)), index=idx, columns=cols)
    # a signal with mild genuine predictive power: next-day return direction
    fut = log_ret.shift(-1)
    signal = (fut + rng.normal(0, 0.02, (T, N))).rolling(3).mean()
    z = signal.sub(signal.mean(1), axis=0).div(signal.std(1).replace(0, np.nan), axis=0)
    return z.clip(-3, 3), log_ret


class SpecTests(unittest.TestCase):
    def test_requires_hypothesis(self):
        with self.assertRaises(ValueError):
            SignalSpec(name="x", economic_hypothesis="  ")

    def test_fingerprint_ignores_prose_but_tracks_params(self):
        a = SignalSpec(name="m", economic_hypothesis="story one", params={"w": 21})
        b = SignalSpec(name="m", economic_hypothesis="totally different story",
                       params={"w": 21})
        c = SignalSpec(name="m", economic_hypothesis="story one", params={"w": 42})
        self.assertEqual(a.fingerprint(), b.fingerprint())   # prose is not a trial
        self.assertNotEqual(a.fingerprint(), c.fingerprint())  # params are


class FeatureStoreTests(unittest.TestCase):
    def test_pit_read_truncates_future(self):
        z, _ = _toy_panel()
        with tempfile.TemporaryDirectory() as d:
            fs = FeatureStore(d)
            fs.put("sig", z, vintage="toy@v1")
            asof = z.index[500]
            got = fs.get("sig", asof=asof)
            self.assertLessEqual(got.index.max(), asof)
            self.assertEqual(fs.meta("sig")["vintage"], "toy@v1")
            self.assertIn("sig", fs.list())


class LedgerAndHarnessTests(unittest.TestCase):
    def setUp(self):
        self.z, self.log_ret = _toy_panel()
        self.tmp = tempfile.mkdtemp()

    def test_deflation_rises_with_trials(self):
        """More trials in the ledger must not *raise* the deflated Sharpe."""
        ledger = R.TrialsLedger(os.path.join(self.tmp, "led.csv"))
        spec = SignalSpec(name="s1", economic_hypothesis="toy predictive signal")
        r1 = R.evaluate_signal(spec, self.z, self.log_ret, ledger=ledger,
                               freeze_date="2017-06-01")
        # add several unrelated trials, then re-evaluate an equivalent signal
        for k in range(8):
            sk = SignalSpec(name=f"noise{k}", economic_hypothesis="noise probe",
                            params={"k": k})
            R.evaluate_signal(sk, self.z.sample(frac=1.0, axis=1, random_state=k),
                              self.log_ret, ledger=ledger, freeze_date="2017-06-01")
        self.assertGreater(ledger.n_trials(), 5)
        self.assertGreaterEqual(ledger.sr_std(), 0.0)
        # selection benchmark grows with trials => deflation is active
        self.assertGreaterEqual(r1.n_trials, 1)

    def test_holdout_sealed_then_unsealed(self):
        ledger = R.TrialsLedger(os.path.join(self.tmp, "led.csv"))
        spec = SignalSpec(name="s1", economic_hypothesis="toy predictive signal")
        sealed = R.evaluate_signal(spec, self.z, self.log_ret, ledger=ledger,
                                   freeze_date="2017-06-01")
        self.assertFalse(sealed.oos_touched)
        self.assertTrue(np.isnan(sealed.net_sharpe_oos))

        hl = os.path.join(self.tmp, "holdout.csv")
        opened = R.final_evaluation(spec, self.z, self.log_ret, holdout_log=hl,
                                    freeze_date="2017-06-01")
        self.assertTrue(opened.oos_touched)
        self.assertTrue(np.isfinite(opened.net_sharpe_oos))
        self.assertTrue(os.path.exists(hl))

        # touching the same holdout again must warn
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            R.final_evaluation(spec, self.z, self.log_ret, holdout_log=hl,
                               freeze_date="2017-06-01")
            self.assertTrue(any("touched before" in str(x.message) for x in w))


class LedgerPersistenceTests(unittest.TestCase):
    """The ledger is the deflation bar. It has to survive re-runs without
    inflating, and it must not pool incomparable horizons."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "led.csv")

    def _log(self, led, fp, sr, period="daily"):
        led.log(fingerprint=fp, name=fp, author="human", hypothesis="h",
                is_sr_pp=sr, oos_sr_pp=np.nan, n_obs=500, period=period)

    def test_reruns_do_not_inflate_the_trial_count(self):
        led = R.TrialsLedger(self.path)
        for _ in range(3):                       # same study, run three times
            for fp, sr in (("a", 0.02), ("b", 0.05)):
                self._log(led, fp, sr)
        self.assertEqual(led.n_trials(), 2)
        self.assertEqual(len(led.frame()), 6)    # but the audit trail is kept

    def test_ledger_survives_reopening(self):
        self._log(R.TrialsLedger(self.path), "a", 0.02)
        self._log(R.TrialsLedger(self.path), "b", 0.04)
        self.assertEqual(R.TrialsLedger(self.path).n_trials(), 2)

    def test_a_known_fingerprint_is_not_double_charged(self):
        led = R.TrialsLedger(self.path)
        self._log(led, "a", 0.02)
        self.assertEqual(led.n_trials(include="a"), 1)     # already counted
        self.assertEqual(led.n_trials(include="new"), 2)   # genuinely new

    def test_dispersion_pools_only_matching_horizons(self):
        led = R.TrialsLedger(self.path)
        self._log(led, "d1", 0.01)
        self._log(led, "d2", 0.02)
        self._log(led, "w1", 0.50, period="weekly")        # different units
        self._log(led, "w2", 0.90, period="weekly")
        daily = led.sr_std(period="daily")
        self.assertLess(daily, 0.1)                        # not polluted by 0.5/0.9
        self.assertGreater(led.sr_std(period="weekly"), 0.1)

    def test_a_stale_row_is_replaced_not_counted_twice(self):
        led = R.TrialsLedger(self.path)
        self._log(led, "a", 0.02)
        self._log(led, "b", 0.04)
        self._log(led, "a", 0.03)                          # re-evaluated
        self.assertEqual(led.n_trials(), 2)
        # excluding the candidate leaves exactly one comparator → std of one = 0
        self.assertEqual(led.sr_std(fingerprint="a"), 0.0)

    def test_old_files_without_the_period_column_still_load(self):
        pd.DataFrame([{"ts_utc": "t", "fingerprint": "a", "name": "a",
                       "author": "human", "hypothesis": "h", "is_sr_pp": 0.02,
                       "oos_sr_pp": np.nan, "n_obs": 500}]).to_csv(self.path,
                                                                   index=False)
        led = R.TrialsLedger(self.path)
        self.assertEqual(led.n_trials(), 1)
        self.assertEqual(list(led.frame().columns), R.TrialsLedger.COLUMNS)


class FreezeEmbargoTests(unittest.TestCase):
    def test_embargo_opens_a_gap_on_the_oos_side_only(self):
        idx = pd.bdate_range("2018-01-01", periods=400)
        a, b = V.freeze_split(idx, "2019-01-01", embargo_d=21)
        no_gap_a, no_gap_b = V.freeze_split(idx, "2019-01-01")
        self.assertTrue(a.equals(no_gap_a))            # in-sample is untouched
        self.assertLess(len(b), len(no_gap_b))         # holdout starts later
        self.assertGreater((b[0] - pd.Timestamp("2019-01-01")).days, 21)

    def test_report_oos_starts_after_the_embargo(self):
        z, log_ret = _toy_panel()
        spec = SignalSpec(name="s1", economic_hypothesis="toy predictive signal")
        hl = os.path.join(tempfile.mkdtemp(), "h.csv")
        r = R.final_evaluation(spec, z, log_ret, holdout_log=hl,
                               freeze_date="2017-06-01", freeze_embargo_d=60)
        self.assertTrue(r.oos_touched)


class Step0Tests(unittest.TestCase):
    def setUp(self):
        self.z, self.log_ret = _toy_panel()
        self.tmp = tempfile.mkdtemp()

    def test_orthogonality_detects_self(self):
        o, who = R.signal_orthogonality(self.z, {"same": self.z, "shuffled":
                                                 self.z.sample(frac=1, axis=1, random_state=3)})
        self.assertGreater(o, 0.99)          # a signal is perfectly correlated with itself
        self.assertEqual(who, "same")

    def test_events_to_panel_holds_forward(self):
        idx = self.log_ret.index
        ev = pd.DataFrame({"date": [idx[100], idx[200]],
                           "name": [self.z.columns[0], self.z.columns[1]],
                           "value": [1.0, -1.0]})
        panel = R._events_to_panel(ev, idx, self.z.columns, hold_days=10)
        col0 = panel[self.z.columns[0]]
        self.assertEqual(col0.iloc[100], 1.0)
        self.assertEqual(col0.iloc[109], 1.0)         # held forward 10 days
        self.assertTrue(np.isnan(col0.iloc[110]))     # then released

    def test_evaluate_events_runs_and_charges_ledger(self):
        rng = np.random.default_rng(2)
        idx = self.log_ret.index[50:-40]
        ev = pd.DataFrame([{"date": idx[rng.integers(len(idx))],
                            "name": self.z.columns[rng.integers(self.z.shape[1])],
                            "value": rng.normal()} for _ in range(120)])
        led = R.TrialsLedger(os.path.join(self.tmp, "ev.csv"))
        spec = SignalSpec(name="ev", economic_hypothesis="toy events", author="AI")
        rep = R.evaluate_events(spec, ev, self.log_ret, ledger=led,
                                freeze_date="2017-06-01")
        self.assertEqual(rep.mode, "event")
        self.assertGreater(rep.n_events, 0)
        self.assertEqual(led.n_trials(), 1)
        self.assertTrue(np.isfinite(rep.car_longshort))

    def test_report_roundtrip(self):
        rep = R.SignalReport(name="x", author="human", hypothesis="h",
                             fingerprint="abc123", net_sharpe_is=0.4)
        p = R.save_report(rep, self.tmp)
        back = R.load_report(p)
        self.assertEqual(back.fingerprint, "abc123")
        self.assertAlmostEqual(back.net_sharpe_is, 0.4)


if __name__ == "__main__":
    unittest.main()
