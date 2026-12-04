import unittest

import numpy as np
import pandas as pd

from mspm.data.features import build_sam_dataset
from mspm.sam import EIIEActorCritic, SAMAgent, SAMEnsemble, SAMPortfolioEnv, verify_sam_batch_invariance


def _synthetic_portfolio(tickers=("AAPL", "AMD", "GOOGL"), n_days=260, seed=13):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=n_days)
    frames = {}
    signals = {}
    for i, t in enumerate(tickers):
        close = 100.0 * np.cumprod(np.exp(rng.normal(0.0005, 0.016, size=n_days)))
        frames[t] = pd.DataFrame(
            {
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Adj Close": close,
                "Volume": rng.uniform(5e6, 2e7, size=n_days),
            },
            index=dates,
        )
        # Constant binary signals should remain clean 0/1 tensors without NaNs
        signals[t] = pd.DataFrame(
            {
                "pos_target": np.full(n_days, 1.0 if i == 0 else 0.0),
                "buy_exec": np.zeros(n_days),
                "close_exec": np.zeros(n_days),
            },
            index=dates,
        )
    return frames, signals, dates


class SAMTests(unittest.TestCase):
    def test_batch_invariance_and_zero_variance_signals(self):
        for use_sig in (False, True):
            for use_anc in (False, True):
                net = EIIEActorCritic(7, 4, window=30, use_signals=use_sig, use_anchor=use_anc)
                stats = verify_sam_batch_invariance(net, seed=21)
                self.assertLess(stats["ratio_err"], 1e-4)

        frames, signals, dates = _synthetic_portfolio()
        ds_state = build_sam_dataset(
            frames, signals, ["AAPL", "AMD", "GOOGL"], window=30,
            start=str(dates[80].date()), end=str(dates[-1].date()), signal_mode="state",
        )
        ds_zero = build_sam_dataset(
            frames, None, ["AAPL", "AMD", "GOOGL"], window=30,
            start=str(dates[80].date()), end=str(dates[-1].date()), signal_mode="zero",
        )
        np.testing.assert_array_equal(ds_state.states[:, :4], ds_zero.states[:, :4])
        self.assertTrue(np.all(ds_state.states[:, 4, 1, :] == 1.0))
        self.assertTrue(np.all(ds_state.states[:, 5:, :, :] == 0.0))

    def test_sam_ppo_update_and_ensemble_evaluation(self):
        frames, signals, dates = _synthetic_portfolio(n_days=260)
        train_ds = build_sam_dataset(
            frames, signals, ["AAPL", "AMD", "GOOGL"], window=20,
            start=str(dates[70].date()), end=str(dates[190].date()), signal_mode="state",
        )
        val_ds = build_sam_dataset(
            frames, signals, ["AAPL", "AMD", "GOOGL"], window=20,
            start=str(dates[191].date()), end=str(dates[-1].date()), signal_mode="state",
        )
        a1 = SAMAgent(in_channels=7, num_assets=3, window=20, seed=42)
        a2 = SAMAgent(in_channels=7, num_assets=3, window=20, seed=43)
        res1 = a1.fit(train_ds, val_ds, episodes=4, sub_episode_length=64, val_interval=2)
        res2 = a2.fit(train_ds, val_ds, episodes=4, sub_episode_length=64, val_interval=2)
        self.assertLess(res1["max_step0_ratio_err"], 5e-4)
        self.assertGreater(res1["adam_steps"], 0)

        ens = SAMEnsemble([a1, a2])
        ev = ens.evaluate_datasets([val_ds, val_ds])
        self.assertEqual(len(ev["equity"]), len(val_ds.dates))
        np.testing.assert_allclose(ev["allocations"].sum(axis=1), 1.0, atol=1e-6)

    def test_rebalance_threshold_deadband_suppresses_micro_churn(self):
        frames, signals, dates = _synthetic_portfolio(n_days=120)
        ds = build_sam_dataset(
            frames, signals, ["AAPL", "AMD", "GOOGL"], window=20,
            start=str(dates[70].date()), end=str(dates[-1].date()), signal_mode="state",
        )
        env = SAMPortfolioEnv(ds.states, ds.price_relatives, commission=0.0025, rebalance_threshold=0.04)
        _, info = env.reset()
        # Initial deployment executes normally
        _, _, _, _, info = env.step(np.array([0.10, 0.30, 0.30, 0.30]))
        self.assertGreater(info["turnover"], 0.5)
        # Sub-threshold stock drift (< 0.04 L1) incurs zero turnover and zero fee
        drifted = info["current_weights"].copy()
        nudge = drifted.copy()
        nudge[1] += 0.01
        nudge[0] = max(0.0, nudge[0] - 0.01)
        _, _, _, _, info2 = env.step(nudge)
        self.assertEqual(info2["turnover"], 0.0)
        self.assertEqual(info2["fee_usd"], 0.0)

        agent = SAMAgent(in_channels=7, num_assets=3, window=20, rebalance_threshold=0.99, seed=42)
        w_direct = agent.get_allocation(ds.states[0], drifted, has_invested=True)
        np.testing.assert_allclose(w_direct, drifted, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
