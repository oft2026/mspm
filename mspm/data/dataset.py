"""Dated portfolio transitions: observe at dates[t], settle at dates[t+1]."""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import pandas as pd


DATASET_VERSION = 4


def align_market_frames(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Use the common trading calendar without forward/backward filling."""
    if not frames:
        raise ValueError("At least one asset is required")
    common = None
    for ticker, frame in frames.items():
        if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.is_unique:
            raise ValueError(f"{ticker}: unique trading dates are required")
        common = frame.index if common is None else common.intersection(frame.index)
    common = common.sort_values()
    if len(common) < 2:
        raise ValueError("Assets have insufficient common trading dates")
    return {ticker: frame.loc[common].copy() for ticker, frame in frames.items()}


@dataclass
class PortfolioDataset:
    states: np.ndarray
    price_relatives: np.ndarray
    close_prices: np.ndarray
    dates: np.ndarray
    tickers: list[str]
    metadata: dict = field(default_factory=dict)

    def validate(self):
        self.dates = np.asarray(self.dates, dtype="datetime64[D]")
        t = len(self.states)
        m = len(self.tickers)
        if (self.states.ndim != 4 or t == 0 or m == 0
                or len(set(self.tickers)) != m or self.states.shape[2] != m + 1
                or self.price_relatives.shape != (t, m + 1)
                or self.close_prices.shape != (t + 1, m)
                or self.dates.shape != (t + 1,)
                or np.isnat(self.dates).any()
                or not (np.diff(self.dates) > np.timedelta64(0, "D")).all()):
            raise ValueError("Invalid dated portfolio shapes, tickers or calendar")
        for array in (self.states, self.price_relatives, self.close_prices):
            if not np.isfinite(array).all():
                raise ValueError("Dataset contains non-finite values")
        if ((self.close_prices <= 0).any() or (self.price_relatives <= 0).any()
                or not np.allclose(self.price_relatives[:, 0], 1)
                or not np.allclose(self.price_relatives[:, 1:],
                                   self.close_prices[1:] / self.close_prices[:-1],
                                   rtol=1e-6, atol=1e-8)):
            raise ValueError("Prices and forward returns are not aligned")
        return self

    def select_period(self, start: str, end: str):
        """Include returns whose END dates lie in the inclusive period."""
        first, last = np.datetime64(start, "D"), np.datetime64(end, "D")
        if np.isnat(first) or np.isnat(last) or first > last:
            raise ValueError("Period start must not follow end")
        for key, bound, comparison in (
            ("prediction_start", first, "start"), ("prediction_end", last, "end")
        ):
            if key in self.metadata:
                available = np.datetime64(self.metadata[key], "D")
                if (comparison == "start" and bound < available) or (
                    comparison == "end" and bound > available
                ):
                    raise ValueError("Period exceeds the generated prediction range; regenerate data")
        indices = np.flatnonzero((self.dates[1:] >= first) & (self.dates[1:] <= last))
        if not len(indices):
            raise ValueError(f"No return intervals in {start}..{end}")
        a, b = int(indices[0]), int(indices[-1]) + 1
        return PortfolioDataset(self.states[a:b], self.price_relatives[a:b],
                                self.close_prices[a:b + 1], self.dates[a:b + 1],
                                self.tickers.copy(), self.metadata.copy()).validate()

    def save(self, path):
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # One artifact prevents stale arrays from being combined accidentally.
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, version=np.array(DATASET_VERSION), states=self.states,
                 price_relatives=self.price_relatives, close_prices=self.close_prices,
                 dates=self.dates, tickers=np.asarray(self.tickers, dtype=str),
                 metadata=np.array(json.dumps(self.metadata, sort_keys=True)))
        temporary.replace(path)

    @classmethod
    def load(cls, path, expected_tickers=None, expected_provider=None, expected_window=None):
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing dated dataset {path}; re-run generate_signals.py (old .npy files are unsupported)")
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) not in {3, DATASET_VERSION}:
                raise ValueError("Unsupported dataset version; regenerate signals")
            dataset = cls(data["states"], data["price_relatives"], data["close_prices"],
                          data["dates"], data["tickers"].tolist(),
                          json.loads(str(data["metadata"].item()))).validate()
        if expected_tickers is not None and dataset.tickers != list(expected_tickers):
            raise ValueError("Dataset asset order differs from config; regenerate signals")
        if expected_provider is not None and dataset.metadata.get("provider") != expected_provider:
            raise ValueError("Dataset provider differs from config; regenerate signals")
        if expected_window is not None and dataset.states.shape[-1] != expected_window:
            raise ValueError("Dataset window differs from config; regenerate signals")
        return dataset
