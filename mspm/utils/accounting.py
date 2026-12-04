"""Shared, self-financing accounting for long-only portfolios with cash first."""

from dataclasses import dataclass

import numpy as np


def normalized_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Weights must be a finite, nonnegative vector")
    total = weights.sum()
    if total <= 0:
        raise ValueError("At least one allocation weight must be positive")
    return weights / total


@dataclass(frozen=True)
class PortfolioStep:
    net_growth: float
    gross_return: float
    transaction_cost: float
    turnover: float
    weights_after: np.ndarray


def rebalance_and_step(current_weights, target_weights, price_relatives, commission):
    """Trade stocks before the return; cash itself carries no commission.

    Post-fee weights are target_weights. Retained wealth mu solves
    mu = 1 - beta * sum_stocks(abs(mu * target - current)).
    Terminal wealth is marked to market without an assumed liquidation.
    """
    if not np.isfinite(commission) or not 0 <= commission < 1:
        raise ValueError("Commission must be in [0, 1)")
    current = normalized_weights(current_weights)
    target = normalized_weights(target_weights)
    relatives = np.asarray(price_relatives, dtype=np.float64)
    if (current.shape != target.shape or relatives.shape != target.shape
            or len(target) < 2 or not np.isfinite(relatives).all()
            or (relatives <= 0).any() or not np.isclose(relatives[0], 1.0)):
        raise ValueError("Price relatives and allocations must align, with cash=1")

    def traded_notional(mu):
        return float(np.abs(mu * target[1:] - current[1:]).sum())

    retained = 1.0
    for _ in range(64):
        updated = 1.0 - commission * traded_notional(retained)
        if abs(updated - retained) < 1e-13:
            retained = updated
            break
        retained = updated
    else:
        # Monotone root, also covering unusually high valid commission rates.
        low, high = 0.0, 1.0
        for _ in range(64):
            retained = (low + high) / 2
            if retained + commission * traded_notional(retained) > 1:
                high = retained
            else:
                low = retained
        retained = (low + high) / 2
    gross = float(target @ relatives)
    turnover = traded_notional(retained)
    return PortfolioStep(retained * gross, gross, commission * turnover,
                         turnover, target * relatives / gross)
