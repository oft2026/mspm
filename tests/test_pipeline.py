"""End-to-end offline integration test covering all CLI stages and artifact lineage."""
from contextlib import chdir
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from mspm.artifacts import ArtifactStore
from mspm.pipeline import backtest_portfolio, generate_signals, train_eam, train_eams, train_sam
from mspm.utils.config import MSPMConfig, PortfolioConfig, validate_config


def _write_cached_bars(cache_root: Path, tickers: list[str]) -> None:
    target = cache_root / "yfinance" / "daily_v2"
    target.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2013-01-02", "2020-12-31")
    rng = np.random.default_rng(101)
    for t in tickers:
        close = 80.0 * np.cumprod(np.exp(rng.normal(0.0005, 0.014, size=len(dates))))
        df = pd.DataFrame(
            {
                "Open": close,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Adj Close": close,
                "Volume": rng.uniform(3e6, 1.5e7, size=len(dates)),
            },
            index=dates,
        )
        df.to_parquet(target / f"{t}_2013-01-01_2020-12-31.parquet")


class PipelineIntegrationTests(unittest.TestCase):
    def test_end_to_end_pipeline_and_eam_replacement_impact(self):
        with tempfile.TemporaryDirectory(prefix="mspm-e2e-") as tmp, chdir(tmp):
            cache_dir = Path(tmp) / "raw_cache"
            _write_cached_bars(cache_dir, ["AAPL", "AMD", "GOOGL"])
            cfg = MSPMConfig()
            cfg.data.provider = "yfinance"
            cfg.data.cache_dir = str(cache_dir)
            cfg.data.eam_train_start = "2013-01-01"
            cfg.data.eam_train_end = "2014-12-31"
            cfg.eam.total_steps = 160
            cfg.eam.transfer_steps = 120
            cfg.eam.warmup_steps = 40
            cfg.eam.val_interval_steps = 80
            cfg.sam.episodes = 4
            cfg.sam.val_interval = 2
            cfg.sam.ensemble_seeds = [42, 43]
            cfg.portfolios = {"portfolio_a": PortfolioConfig(tickers=["AAPL", "AMD", "GOOGL"], window=20)}
            validate_config(cfg)

            eams = train_eams(cfg, workers=1)
            self.assertEqual(len(eams), 6)
            generate_signals(cfg)
            train_sam(cfg, "portfolio_a", use_signals=True, workers=1)
            train_sam(cfg, "portfolio_a", use_signals=False, workers=1)
            summary = backtest_portfolio(cfg, "portfolio_a")

            self.assertGreater(summary["intervals"], 200)
            self.assertIsNotNone(summary["no_eam"])
            self.assertTrue(Path(summary["plot"]).is_file())

            # Verify modular impact tracking when AMD EAM is retrained as a candidate
            store = ArtifactStore(cfg.artifact_dir)
            prev_amd_market = store.active("market", "AMD")
            base_id = store.active("eam", "AAPL")
            candidate_amd = train_eam(cfg, "AMD", foundation_id=base_id, steps=140, seed=99, activate=False)
            self.assertEqual(store.active("market", "AMD"), prev_amd_market)
            impact = store.impact("AMD", candidate_amd)
            affected_kinds = {item["kind"] for item in impact["affected"]}
            self.assertEqual(affected_kinds, {"signal", "dataset", "sam", "backtest"})

            cfg.device = "invalid_device"
            with self.assertRaises(ValueError):
                validate_config(cfg)

    def test_end_to_end_local_sentiment_pipeline(self):
        with tempfile.TemporaryDirectory(prefix="mspm-sent-") as tmp, chdir(tmp):
            cache_dir = Path(tmp) / "sent_cache"
            target = cache_dir / "local" / "daily_v2"
            target.mkdir(parents=True, exist_ok=True)
            dates = pd.bdate_range("2012-01-02", "2020-12-31")
            rng = np.random.default_rng(202)
            for t in ("AAPL", "AMD", "GOOGL"):
                close = 80.0 * np.cumprod(np.exp(rng.normal(0.0005, 0.014, size=len(dates))))
                sent = np.where(dates >= "2013-01-01", rng.uniform(-3.0, 3.0, size=len(dates)), 0.0)
                buzz = np.where(dates >= "2013-01-01", rng.uniform(0.0, 8.0, size=len(dates)), 0.0)
                df = pd.DataFrame(
                    {
                        "Open": close,
                        "High": close * 1.01,
                        "Low": close * 0.99,
                        "Close": close,
                        "Adj Close": close,
                        "Volume": rng.uniform(3e6, 1.5e7, size=len(dates)),
                        "Sentiment": sent,
                        "NewsBuzz": buzz,
                    },
                    index=dates,
                )
                df.to_parquet(target / f"{t}_2012-01-01_2020-12-31.parquet")

            cfg = MSPMConfig()
            cfg.data.provider = "local"
            cfg.data.cache_dir = str(cache_dir)
            cfg.data.eam_train_start = "2012-01-01"
            cfg.data.eam_train_end = "2014-12-31"
            cfg.eam.total_steps = 160
            cfg.eam.transfer_steps = 120
            cfg.eam.warmup_steps = 40
            cfg.eam.val_interval_steps = 80
            cfg.sam.episodes = 3
            cfg.sam.val_interval = 3
            cfg.sam.ensemble_seeds = [42]
            cfg.portfolios = {"portfolio_a": PortfolioConfig(tickers=["AAPL", "AMD", "GOOGL"], window=20)}
            validate_config(cfg)

            train_eams(cfg, workers=1)
            generate_signals(cfg)
            train_sam(cfg, "portfolio_a", use_signals=True, workers=1)
            summary = backtest_portfolio(cfg, "portfolio_a", include_no_eam=False)
            self.assertGreater(summary["intervals"], 200)


if __name__ == "__main__":
    unittest.main()
