import unittest

import numpy as np
import pandas as pd

from mspm.data.features import build_eam_features, causal_volume_zscore
from mspm.eam import BUY, CLOSE, EAMAgent, EAMDuelingResNet, legal_action_mask, verify_eam_batch_invariance
from mspm.eam.environment import step_eam_transition


def _synthetic_stock(n_days: int = 240, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2013-01-02", periods=n_days)
    close = 100.0 * np.cumprod(np.exp(rng.normal(0.0006, 0.015, size=n_days)))
    open_ = close * np.exp(rng.normal(0.0, 0.003, size=n_days))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    vol = rng.uniform(2e6, 2e7, size=n_days)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Adj Close": close, "Volume": vol},
        index=dates,
    )


class EAMTests(unittest.TestCase):
    def test_causal_features_and_signal_generation_have_no_future_leakage(self):
        df = _synthetic_stock(220, seed=5)
        shocked = df.copy()
        cutoff = 160
        shocked.iloc[cutoff + 1 :] *= 8.0

        z1 = causal_volume_zscore(df["Volume"].to_numpy(), lookback=40)
        z2 = causal_volume_zscore(shocked["Volume"].to_numpy(), lookback=40)
        np.testing.assert_array_equal(z1[: cutoff + 1], z2[: cutoff + 1])

        f1 = build_eam_features(df, window=20, vol_lookback=40, trend_lookback=30)
        f2 = build_eam_features(shocked, window=20, vol_lookback=40, trend_lookback=30)
        np.testing.assert_array_equal(f1["market_windows"][: cutoff + 1], f2["market_windows"][: cutoff + 1])

        agent = EAMAgent(in_channels=8, window=20, vol_lookback=40, trend_lookback=30, seed=42)
        verify_eam_batch_invariance(agent.online_net, seed=42)
        cut_date = str(df.index[cutoff].date())
        s1 = agent.generate_signals(df, end_date=cut_date)
        s2 = agent.generate_signals(shocked).loc[: s1.index[-1]]
        pd.testing.assert_frame_equal(s1, s2)

    def test_legal_action_mask_prevents_invalid_orders(self):
        np.testing.assert_array_equal(legal_action_mask(False), [True, True, False])
        np.testing.assert_array_equal(legal_action_mask(True), [True, False, True])
        with self.assertRaises(ValueError):
            step_eam_transition(False, 0.0, CLOSE, 100.0, 102.0)
        with self.assertRaises(ValueError):
            step_eam_transition(True, 100.0, BUY, 102.0, 104.0)

    def test_optional_news_sentiment_channels(self):
        df = _synthetic_stock(180, seed=9)
        rng = np.random.default_rng(9)
        df["Sentiment"] = np.r_[np.zeros(60), rng.uniform(-4.0, 4.0, len(df) - 60)]
        df["NewsBuzz"] = np.r_[np.zeros(60), rng.uniform(0.0, 10.0, len(df) - 60)]
        feat = build_eam_features(df, window=20)
        self.assertTrue(feat["has_sentiment"])
        self.assertEqual(feat["market_windows"].shape[1], 8)
        np.testing.assert_array_equal(feat["market_windows"][:60, 6:8, :], 0.0)

        shocked = df.copy()
        cutoff = 130
        shocked.loc[shocked.index[cutoff + 1 :], "Sentiment"] = -5.0
        shocked.loc[shocked.index[cutoff + 1 :], "NewsBuzz"] = 10.0
        feat_shock = build_eam_features(shocked, window=20)
        np.testing.assert_array_equal(feat["market_windows"][: cutoff + 1], feat_shock["market_windows"][: cutoff + 1])

        net = EAMDuelingResNet(in_channels=10, window=20)
        self.assertLess(verify_eam_batch_invariance(net, seed=3), 1e-4)


if __name__ == "__main__":
    unittest.main()
