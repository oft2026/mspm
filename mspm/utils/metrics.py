import math
import numpy as np


def daily_returns(portfolio_values: np.ndarray) -> np.ndarray:
    """Compute daily log returns from portfolio value series."""
    return np.log(portfolio_values[1:] / portfolio_values[:-1])


def daily_rate_of_return(portfolio_values: np.ndarray) -> float:
    """DRR: average daily simple return."""
    simple_rets = portfolio_values[1:] / portfolio_values[:-1] - 1.0
    return float(np.mean(simple_rets))


def accumulated_rate_of_return(portfolio_values: np.ndarray) -> float:
    """ARR = p_T / p_0."""
    return float(portfolio_values[-1] / portfolio_values[0])


def net_return(portfolio_values: np.ndarray) -> float:
    """Cumulative net return p_T / p_0 - 1."""
    return float(portfolio_values[-1] / portfolio_values[0] - 1.0)


def cagr(portfolio_values: np.ndarray, periods_per_year: float = 252.0) -> float:
    """Annualized compound growth rate."""
    n = len(portfolio_values) - 1
    if n <= 0 or portfolio_values[0] <= 0 or portfolio_values[-1] <= 0:
        return 0.0
    return float((portfolio_values[-1] / portfolio_values[0]) ** (periods_per_year / n) - 1.0)


def sharpe_ratio(
    portfolio_values: np.ndarray, risk_free_rate: float = 0.0, annualize: bool = True
) -> float:
    """Annualized Sharpe ratio from daily simple returns."""
    simple_rets = portfolio_values[1:] / portfolio_values[:-1] - 1.0
    excess = simple_rets - risk_free_rate / 252.0
    std = float(np.std(excess, ddof=0))
    if std < 1e-12:
        return 0.0
    ratio = float(np.mean(excess) / std)
    return float(ratio * math.sqrt(252.0)) if annualize else ratio


def sortino_ratio(
    portfolio_values: np.ndarray, risk_free_rate: float = 0.0,
    annualize: bool = True,
) -> float:
    """Sortino ratio: (mean_return - Rf) / downside_std, annualized by sqrt(252)."""
    simple_rets = portfolio_values[1:] / portfolio_values[:-1] - 1.0
    excess = simple_rets - risk_free_rate / 252.0
    downside = np.minimum(excess, 0.0)
    downside_std = np.sqrt(np.mean(downside**2))
    if downside_std == 0:
        return float("inf") if np.mean(excess) > 0 else 0.0
    ratio = float(np.mean(excess) / downside_std)
    if annualize:
        ratio *= np.sqrt(252)
    return float(ratio)


def max_drawdown(portfolio_values: np.ndarray) -> float:
    """Maximum peak-to-trough decline as a fraction."""
    peak = np.maximum.accumulate(portfolio_values)
    drawdown = (peak - portfolio_values) / peak
    return float(np.max(drawdown))


def compute_all_metrics(portfolio_values: np.ndarray) -> dict:
    """Compute all performance metrics."""
    return {
        "DRR": daily_rate_of_return(portfolio_values),
        "ARR": accumulated_rate_of_return(portfolio_values),
        "NetReturn": net_return(portfolio_values),
        "CAGR": cagr(portfolio_values),
        "Sharpe": sharpe_ratio(portfolio_values),
        "Sortino": sortino_ratio(portfolio_values),
        "MaxDrawdown": max_drawdown(portfolio_values),
    }
