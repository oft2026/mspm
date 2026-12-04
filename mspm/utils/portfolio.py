"""Baselines using the same timing, initial cash and fees as SAM."""

import numpy as np

from mspm.utils.accounting import rebalance_and_step


def _baseline(close_prices, initial_value, commission, rebalance, target=None, details=False):
    if not close_prices or not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError("Baselines need assets and positive initial capital")
    columns = [np.asarray(p, dtype=np.float64) for p in close_prices.values()]
    if any(p.ndim != 1 or len(p) < 2 or len(p) != len(columns[0]) for p in columns):
        raise ValueError("Close prices must have equal lengths of at least two")
    prices = np.column_stack(columns)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Close prices must be finite and positive")
    if target is None:
        target = np.r_[0.0, np.full(len(columns), 1.0 / len(columns))]
    else:
        target = np.asarray(target, dtype=float)
        if target.shape != (len(columns)+1,) or (target < 0).any() or not np.isclose(target.sum(), 1):
            raise ValueError("Invalid static portfolio weights")
    weights = np.zeros(len(target))
    weights[0] = 1.0
    values = np.empty(len(prices), dtype=np.float64)
    values[0] = initial_value
    fees, turnover, cash = 0., 0., 0.
    for t in range(len(prices) - 1):
        action = target if rebalance or t == 0 else weights
        relatives = np.r_[1.0, prices[t + 1] / prices[t]]
        result = rebalance_and_step(weights, action, relatives, commission)
        if details:
            fees += values[t] * result.transaction_cost
            turnover += result.turnover
            cash += action[0]
        values[t + 1] = values[t] * result.net_growth
        weights = result.weights_after
    if details:
        return values, dict(Fees=fees, Turnover=turnover, MeanCash=cash/(len(values)-1),
                            CumulativeReturn=values[-1]/values[0]-1, FinalValue=values[-1])
    return values


def constant_rebalanced_portfolio(
    close_prices, initial_value=10000.0, commission=0.0025, include_cash=False
):
    """Equal-weight CRP; rebalance at each interval's start, initially all cash."""
    n = len(close_prices)
    target = np.full(n + 1, 1.0 / (n + 1)) if include_cash else None
    return _baseline(close_prices, initial_value, commission, rebalance=True, target=target)


def buy_and_hold(
    close_prices, initial_value=10000.0, commission=0.0025, include_cash=False
):
    """Buy equal-dollar stock holdings once; retain the resulting shares."""
    n = len(close_prices)
    target = np.full(n + 1, 1.0 / (n + 1)) if include_cash else None
    return _baseline(close_prices, initial_value, commission, rebalance=False, target=target)


def baseline_accounting(close_prices, weights, initial_value, commission, rebalance=True):
    return _baseline(close_prices, initial_value, commission, rebalance, target=weights, details=True)
