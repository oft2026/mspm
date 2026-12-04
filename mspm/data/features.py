"""Strictly causal feature engineering and signal-comprised state panels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mspm.data.dataset import PortfolioDataset, align_market_frames


def causal_volume_zscore(volume: np.ndarray, lookback: int = 60, clip: float = 4.0) -> np.ndarray:
    """Rolling z-score of log1p(volume) using only observations up to index t."""
    vol = np.asarray(volume, dtype=np.float64)
    if vol.ndim != 1 or len(vol) == 0 or not np.isfinite(vol).all() or (vol < 0).any():
        raise ValueError("Volume must be a finite, nonnegative 1D array")
    lv = np.log1p(vol)
    out = np.zeros(len(lv), dtype=np.float32)
    for t in range(len(lv)):
        window = lv[max(0, t - lookback + 1) : t + 1]
        if len(window) >= 2:
            std = float(window.std(ddof=0))
            if std >= 1e-8:
                out[t] = float(np.clip((lv[t] - float(window.mean())) / std, -clip, clip))
    return out


def causal_trend_score(close: np.ndarray, lookback: int = 50, scale: float = 0.15) -> np.ndarray:
    """Causal relative distance from trailing moving average squashed to (-1, 1)."""
    px = np.asarray(close, dtype=np.float64)
    out = np.zeros(len(px), dtype=np.float32)
    for t in range(len(px)):
        sma = float(px[max(0, t - lookback + 1) : t + 1].mean())
        if sma > 0:
            out[t] = float(np.tanh((px[t] / sma - 1.0) / scale))
    return out


def causal_sentiment_channels(
    sentiment: np.ndarray,
    news_buzz: np.ndarray,
    lookback: int = 60,
    ema_span: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal demeaned news sentiment polarity and rolling buzz z-score in [-1, 1]."""
    s_raw = np.clip(np.asarray(sentiment, dtype=np.float64) / 5.0, -1.0, 1.0)
    b_raw = np.maximum(0.0, np.asarray(news_buzz, dtype=np.float64))
    if s_raw.ndim != 1 or b_raw.shape != s_raw.shape or not (np.isfinite(s_raw).all() and np.isfinite(b_raw).all()):
        raise ValueError("Sentiment and NewsBuzz must be aligned finite 1D arrays")
    lb = np.log1p(b_raw)
    alpha = 2.0 / (float(ema_span) + 1.0)
    s_ema = np.zeros(len(s_raw), dtype=np.float64)
    s_out = np.zeros(len(s_raw), dtype=np.float32)
    b_out = np.zeros(len(b_raw), dtype=np.float32)

    for t in range(len(s_raw)):
        win_s = s_raw[max(0, t - lookback + 1) : t + 1]
        win_b = lb[max(0, t - lookback + 1) : t + 1]
        if not ((win_s != 0.0).any() or (win_b > 0.0).any()):
            continue
        s_ema[t] = s_raw[t] if t == 0 else (alpha * s_raw[t] + (1.0 - alpha) * s_ema[t - 1])
        nz = win_s[win_s != 0.0]
        if len(nz) >= 5:
            s_out[t] = float(np.clip(0.5 * s_ema[t] + 0.5 * (s_ema[t] - float(nz.mean())), -1.0, 1.0))
        else:
            s_out[t] = float(s_ema[t])
        if len(win_b) >= 5 and (win_b > 0.0).any():
            std = float(win_b.std(ddof=0))
            if std >= 1e-6:
                b_out[t] = float(np.tanh(((lb[t] - float(win_b.mean())) / std) / 2.0))
    return s_out, b_out


def build_eam_features(
    frame: pd.DataFrame,
    window: int = 20,
    vol_lookback: int = 60,
    trend_lookback: int = 50,
) -> dict[str, np.ndarray | int]:
    """Build close-anchored single-asset feature windows with optional sentiment channels.

    Base market channels (6):
      0: Close / Close[t] - 1
      1: Open  / Close[t] - 1
      2: High  / Close[t] - 1
      3: Low   / Close[t] - 1
      4: Causal rolling log1p(Volume) z-score
      5: Causal 50-day trend regime tanh((Close[t]/SMA50 - 1) / 0.15)
    Optional sentiment channels (when 'Sentiment' and 'NewsBuzz' columns are supplied):
      6..7: Causal demeaned polarity and rolling news-buzz alert in [-1, 1].
    """
    if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Ordered unique stock bars are required")
    close = frame["Close"].to_numpy(dtype=np.float64)
    open_ = frame["Open"].to_numpy(dtype=np.float64)
    high = frame["High"].to_numpy(dtype=np.float64)
    low = frame["Low"].to_numpy(dtype=np.float64)
    vol = frame["Volume"].to_numpy(dtype=np.float64)
    if not (np.isfinite(close).all() and np.isfinite(open_).all() and np.isfinite(high).all()
            and np.isfinite(low).all() and np.isfinite(vol).all()):
        raise ValueError("Non-finite OHLCV values")
    if (close <= 0).any() or (open_ <= 0).any() or (high <= 0).any() or (low <= 0).any():
        raise ValueError("Prices must be strictly positive")

    vol_z = causal_volume_zscore(vol, lookback=vol_lookback)
    trend = causal_trend_score(close, lookback=trend_lookback)
    has_sentiment = {"Sentiment", "NewsBuzz"}.issubset(frame.columns)
    if has_sentiment:
        sent, buzz = causal_sentiment_channels(
            frame["Sentiment"].to_numpy(dtype=np.float64),
            frame["NewsBuzz"].to_numpy(dtype=np.float64),
            lookback=vol_lookback,
        )
        market_ch = 8
    else:
        sent = buzz = None
        market_ch = 6

    n = len(frame)
    first_valid = max(window - 1, vol_lookback - 1, trend_lookback - 1)
    if n <= first_valid + 1:
        raise ValueError(f"Insufficient history ({n} rows) for causal warmup ({first_valid + 2} required)")

    windows = np.zeros((n, market_ch, window), dtype=np.float32)
    for t in range(window - 1, n):
        sl = slice(t - window + 1, t + 1)
        anchor = close[t]
        windows[t, 0] = (close[sl] / anchor - 1.0).astype(np.float32)
        windows[t, 1] = (open_[sl] / anchor - 1.0).astype(np.float32)
        windows[t, 2] = (high[sl] / anchor - 1.0).astype(np.float32)
        windows[t, 3] = (low[sl] / anchor - 1.0).astype(np.float32)
        windows[t, 4] = vol_z[sl]
        windows[t, 5] = trend[sl]
        if has_sentiment:
            windows[t, 6] = sent[sl]
            windows[t, 7] = buzz[sl]

    return {
        "dates": frame.index.to_numpy(dtype="datetime64[D]"),
        "close": close,
        "market_windows": windows,
        "first_valid_index": first_valid,
        "has_sentiment": has_sentiment,
    }


def build_sam_dataset(
    frames: dict[str, pd.DataFrame],
    signals: dict[str, pd.DataFrame] | None,
    tickers: list[str] | tuple[str, ...],
    window: int,
    start: str,
    end: str,
    signal_mode: str = "state",
    vol_lookback: int = 60,
    risk_window: int = 20,
    metadata: dict | None = None,
) -> PortfolioDataset:
    """Compose a pre-warmed, strictly causal SAM PortfolioDataset for settlements in [start, end]."""
    if signal_mode not in ("state", "zero"):
        raise ValueError(f"Unsupported signal_mode: {signal_mode}")
    ordered = list(tickers)
    aligned = align_market_frames({t: frames[t] for t in ordered})
    ref_index = aligned[ordered[0]].index
    dates = ref_index.to_numpy(dtype="datetime64[D]")

    d0 = np.datetime64(start, "D")
    d1 = np.datetime64(end, "D")
    settle_mask = np.flatnonzero((dates >= d0) & (dates <= d1))
    if len(settle_mask) == 0:
        raise ValueError(f"No trading dates in {start}..{end}")
    # Settlement at settle_mask[0] corresponds to decision at settle_mask[0] - 1 when available
    first_settle = int(settle_mask[0])
    first_dec = first_settle - 1 if first_settle > 0 else 0
    last_settle = int(settle_mask[-1])
    if last_settle <= first_dec:
        raise ValueError(f"At least one return interval is required in {start}..{end}")
    min_needed = max(window - 1, vol_lookback - 1, risk_window)
    if first_dec < min_needed:
        raise ValueError(
            f"Insufficient pre-period history before {dates[first_dec]} (need {min_needed} warmup bars)"
        )

    per_stock = {}
    for t in ordered:
        df = aligned[t]
        close = df["Close"].to_numpy(dtype=np.float64)
        high = df["High"].to_numpy(dtype=np.float64)
        low = df["Low"].to_numpy(dtype=np.float64)
        vol_z = causal_volume_zscore(df["Volume"].to_numpy(dtype=np.float64), lookback=vol_lookback)

        pos_arr = np.zeros(len(close), dtype=np.float32)
        buy_arr = np.zeros(len(close), dtype=np.float32)
        cls_arr = np.zeros(len(close), dtype=np.float32)
        if signal_mode == "state":
            if not signals or t not in signals:
                raise ValueError(f"Missing EAM signal table for {t}")
            sig = signals[t].reindex(ref_index)
            req_sl = slice(first_dec - window + 1, last_settle)
            req_df = sig.iloc[req_sl]
            if req_df[["pos_target", "buy_exec", "close_exec"]].isna().any().any():
                raise ValueError(f"Missing causal EAM signals inside SAM warmup/window for {t}")
            pos_arr[req_sl] = req_df["pos_target"].to_numpy(dtype=np.float32)
            buy_arr[req_sl] = req_df["buy_exec"].to_numpy(dtype=np.float32)
            cls_arr[req_sl] = req_df["close_exec"].to_numpy(dtype=np.float32)

        per_stock[t] = {
            "close": close,
            "high": high,
            "low": low,
            "vol_z": vol_z,
            "pos": pos_arr,
            "buy": buy_arr,
            "cls": cls_arr,
        }

    n_steps = last_settle - first_dec
    m_star = len(ordered) + 1
    states = np.zeros((n_steps, 7, m_star, window), dtype=np.float32)
    close_panel = np.empty((n_steps + 1, len(ordered)), dtype=np.float64)
    panel_dates = dates[first_dec : last_settle + 1]

    for m_i, ticker in enumerate(ordered):
        close_panel[:, m_i] = per_stock[ticker]["close"][first_dec : last_settle + 1]

    for k in range(n_steps):
        t_idx = first_dec + k
        sl = slice(t_idx - window + 1, t_idx + 1)
        for m_i, ticker in enumerate(ordered, start=1):
            st = per_stock[ticker]
            anchor = st["close"][t_idx]
            states[k, 0, m_i] = (st["close"][sl] / anchor - 1.0).astype(np.float32)
            states[k, 1, m_i] = (st["high"][sl] / anchor - 1.0).astype(np.float32)
            states[k, 2, m_i] = (st["low"][sl] / anchor - 1.0).astype(np.float32)
            states[k, 3, m_i] = st["vol_z"][sl]
            states[k, 4, m_i] = st["pos"][sl]
            states[k, 5, m_i] = st["buy"][sl]
            states[k, 6, m_i] = st["cls"][sl]

    relatives = np.column_stack([np.ones(n_steps, dtype=np.float64), close_panel[1:] / close_panel[:-1]])
    meta = dict(
        metadata or {},
        window=window,
        signal_mode=signal_mode,
        prediction_start=min(start, str(panel_dates[1])),
        prediction_end=max(end, str(panel_dates[-1])),
        actual_settlement_start=str(panel_dates[1]),
        actual_settlement_end=str(panel_dates[-1]),
    )
    return PortfolioDataset(states, relatives, close_panel, panel_dates, ordered, meta).validate()
