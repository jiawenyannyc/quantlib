"""L0 data platform: PIT universe masking, registry lineage, quality checks."""
import unittest

import numpy as np
import pandas as pd

from quantlib.data import (DataRegistry, DatasetSpec, Universe,
                           apply_delisting_returns, staleness_report,
                           terminal_exits)


def _panel(T=30, seed=0):
    idx = pd.bdate_range("2020-01-01", periods=T)
    return pd.DataFrame(np.arange(T * 3).reshape(T, 3) * 1.0,
                        index=idx, columns=["AAA", "BBB", "CCC"])


class UniverseTests(unittest.TestCase):
    def setUp(self):
        self.panel = _panel()
        # BBB joins mid-sample; CCC leaves mid-sample; AAA always in
        self.uni = Universe(pd.DataFrame({
            "ticker": ["AAA", "BBB", "CCC"],
            "date_added": ["2019-01-01", "2020-01-15", "2019-01-01"],
            "date_removed": [pd.NaT, pd.NaT, "2020-01-20"],
        }))

    def test_is_member_windows(self):
        self.assertTrue(self.uni.is_member("AAA", "2020-01-02"))
        self.assertFalse(self.uni.is_member("BBB", "2020-01-02"))   # before add
        self.assertTrue(self.uni.is_member("BBB", "2020-01-16"))    # after add
        self.assertFalse(self.uni.is_member("CCC", "2020-01-21"))   # after removal

    def test_mask_and_apply(self):
        mask = self.uni.membership_mask(self.panel.index, self.panel.columns)
        # BBB masked before 2020-01-15
        self.assertFalse(bool(mask.loc["2020-01-02", "BBB"]))
        self.assertTrue(bool(mask.loc["2020-01-16", "BBB"]))
        masked = self.uni.apply(self.panel)
        self.assertTrue(np.isnan(masked.loc["2020-01-02", "BBB"]))
        self.assertFalse(np.isnan(masked.loc["2020-01-16", "BBB"]))
        # CCC dropped after removal
        self.assertTrue(np.isnan(masked.loc["2020-01-21", "CCC"]))

    def test_reentry_creates_a_gap_not_a_bridge(self):
        """A name dropped and re-added is out of the index in between."""
        uni = Universe(pd.DataFrame({
            "ticker": ["DDD", "DDD"],
            "date_added": ["2019-01-01", "2020-01-20"],
            "date_removed": ["2020-01-10", pd.NaT],
        }))
        self.assertTrue(uni.is_member("DDD", "2020-01-02"))    # first stint
        self.assertFalse(uni.is_member("DDD", "2020-01-15"))   # the gap
        self.assertTrue(uni.is_member("DDD", "2020-01-21"))    # second stint
        mask = uni.membership_mask(_panel().index, ["DDD"])
        self.assertTrue(bool(mask.loc["2020-01-02", "DDD"]))
        self.assertFalse(bool(mask.loc["2020-01-15", "DDD"]))
        self.assertTrue(bool(mask.loc["2020-01-21", "DDD"]))

    def test_exit_events_lists_only_closed_stints(self):
        self.assertEqual(list(self.uni.exit_events()["ticker"]), ["CCC"])

    def test_n_members_tracks_cross_section(self):
        n = self.uni.n_members(self.panel.index)
        # AAA+CCC before BBB joins (01-15); all three between; CCC exits on 01-20
        self.assertEqual(int(n.loc["2020-01-02"]), 2)
        self.assertEqual(int(n.loc["2020-01-16"]), 3)
        self.assertEqual(int(n.loc["2020-01-21"]), 2)

    def test_from_membership_table_respects_valid_from(self):
        df = pd.DataFrame({
            "ticker": ["OLD", "NEW"],
            "index": ["sp600", "sp600"],
            "date_added": [pd.NaT, "2019-01-01"],
            # OLD's stint closes before the index is trustworthy → dropped
            "date_removed": ["2015-06-30", pd.NaT],
            "pit_valid_from": ["2018-08-27", "2018-08-27"],
        })
        self.assertEqual(sorted(Universe.from_membership_table(df).members["ticker"]),
                         ["NEW"])
        self.assertEqual(
            sorted(Universe.from_membership_table(df, valid_from=False)
                   .members["ticker"]), ["NEW", "OLD"])

    def test_from_constituents_csv_shape(self):
        import tempfile, os
        d = tempfile.mkdtemp()
        p = os.path.join(d, "c.csv")
        pd.DataFrame({"Symbol": ["AAA", "BBB"],
                      "Date added": ["2019-01-01", "2020-01-15"]}).to_csv(p, index=False)
        uni = Universe.from_constituents_csv(p, tickers=["AAA"])
        self.assertEqual(list(uni.members["ticker"]), ["AAA"])
        self.assertTrue(uni.members["date_removed"].isna().all())


class DelistingTests(unittest.TestCase):
    def setUp(self):
        self.idx = pd.bdate_range("2020-01-01", periods=40)
        px = pd.DataFrame(100.0, index=self.idx,
                          columns=["LIVE", "GONE", "MOVED", "BOUGHT"])
        # GONE and BOUGHT stop trading on day 20; MOVED keeps trading after exit
        px.loc[self.idx[20]:, "GONE"] = np.nan
        px.loc[self.idx[20]:, "BOUGHT"] = np.nan
        self.px = px
        self.exits = pd.DataFrame({
            "ticker": ["GONE", "MOVED", "BOUGHT"],
            "date_removed": [self.idx[19], self.idx[19], self.idx[19]],
            "exit_class": ["distress", "rebalance", "acquired"],
        })

    def test_terminal_exits_separates_delisting_from_rebalance(self):
        term = terminal_exits(self.px, self.exits).set_index("ticker")
        self.assertTrue(bool(term.loc["GONE", "terminal"]))
        self.assertTrue(bool(term.loc["BOUGHT", "terminal"]))
        # MOVED is reported (it did leave the index) but is NOT a delisting: it
        # still trades at the panel end, so it must never be charged a terminal
        # return — it simply drops out of the universe.
        self.assertIn("MOVED", term.index)
        self.assertFalse(bool(term.loc["MOVED", "terminal"]))

    def test_delisting_long_after_index_exit_still_counts(self):
        """A name that leaves the index in year 1 and dies in year 3 is still a
        delisting — but the year-1 change-log reason must not price it."""
        idx = pd.bdate_range("2020-01-01", periods=120)
        px = pd.DataFrame(100.0, index=idx, columns=["LATE"])
        px.loc[idx[60]:, "LATE"] = np.nan          # dies long after the index exit
        exits = pd.DataFrame({"ticker": ["LATE"], "date_removed": [idx[5]],
                              "exit_class": ["acquired"]})
        term = terminal_exits(px, exits).set_index("ticker")
        self.assertTrue(bool(term.loc["LATE", "terminal"]))
        self.assertFalse(bool(term.loc["LATE", "attributable"]))
        # the stale "acquired" label is dropped, so the scenario value applies
        self.assertEqual(term.loc["LATE", "exit_class"], "unknown")

    def test_delisting_return_applied_by_class_and_scenario(self):
        term = terminal_exits(self.px, self.exits)
        lr = pd.DataFrame(0.0, index=self.idx, columns=self.px.columns)
        base = apply_delisting_returns(lr, term, "base")
        hit = base["GONE"].loc[base["GONE"] != 0.0]
        self.assertEqual(len(hit), 1)
        self.assertAlmostEqual(float(hit.iloc[0]), np.log1p(-0.30), places=10)
        # the hit lands after the last observed price, so a holder is charged
        self.assertGreater(hit.index[0], self.px["GONE"].last_valid_index())
        # an acquisition realises the deal price → no abnormal terminal return
        self.assertTrue((base["BOUGHT"] == 0.0).all())
        # scenarios bracket the assumption
        self.assertTrue((apply_delisting_returns(lr, term, "optimistic") == 0.0)
                        .all().all())
        self.assertLess(float(apply_delisting_returns(lr, term, "pessimistic")
                              ["GONE"].min()), np.log1p(-0.30))

    def test_unknown_scenario_raises(self):
        with self.assertRaises(ValueError):
            apply_delisting_returns(pd.DataFrame(), pd.DataFrame(), "wishful")


class RegistryTests(unittest.TestCase):
    def test_load_pit_and_lineage(self):
        reg = DataRegistry()
        panel = _panel()
        reg.register(DatasetSpec("px", lambda: panel, "test@v1",
                                 caveats=("synthetic",)))
        got = reg.load("px", asof="2020-01-10")
        self.assertLessEqual(got.index.max(), pd.Timestamp("2020-01-10"))
        self.assertIn("px", reg.list())
        self.assertEqual(reg.lineage().loc["px", "vintage"], "test@v1")

    def test_missing_dataset_raises(self):
        with self.assertRaises(KeyError):
            DataRegistry().spec("nope")


class QualityTests(unittest.TestCase):
    def test_staleness_flags_repeats(self):
        idx = pd.bdate_range("2020-01-01", periods=10)
        px = pd.DataFrame({"A": [1, 1, 1, 1, 1, 1, 2, 3, 4, 5],   # 6-long flat run
                           "B": np.arange(10) + 1.0}, index=idx)
        rep = staleness_report(px, max_repeat=5)
        self.assertIn("A", rep.index)
        self.assertNotIn("B", rep.index)


if __name__ == "__main__":
    unittest.main()
