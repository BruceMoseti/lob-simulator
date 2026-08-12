"""Performance metrics.

Definitions, stated once so the experiments and the README cannot drift apart:

**PnL** — mark-to-market at the end of the horizon,
:math:`PnL_T = Cash_T + q_T S_T - Cash_0`, where :math:`S_T` is the efficient price.

**Sharpe ratio** — computed on the sampled equity path, with returns expressed as a fraction of
initial capital, :math:`r_t = \\Delta E_t / E_0`:

.. math:: Sharpe = \\frac{\\bar r}{s_r}\\sqrt{N}

with *N* the number of samples in one horizon. This is a **per-horizon** Sharpe: it is the
Sharpe of the two minute simulation, not an annualised number. Annualising would mean
multiplying by the square root of the number of horizons in a trading year, which assumes the
simulated horizon is representative of a whole day. It is not, so this code never does it.

**Maximum drawdown** — with running peak :math:`M_t = \\max_{u \\le t} E_u` and
:math:`D_t = (E_t - M_t) / M_t`, the maximum drawdown is :math:`-\\min_t D_t`, reported as a
positive fraction, alongside the same quantity in dollars.
"""

from __future__ import annotations

import numpy as np


def returns_from_equity(equity: np.ndarray, initial_capital: float) -> np.ndarray:
    return np.diff(equity) / initial_capital


def sharpe_ratio(equity: np.ndarray, initial_capital: float) -> float:
    """Per-horizon Sharpe ratio of a sampled equity path. NaN if the path never moves."""
    returns = returns_from_equity(equity, initial_capital)
    if returns.size < 2:
        return float("nan")
    deviation = returns.std(ddof=1)
    if deviation == 0.0:
        return float("nan")
    return float(returns.mean() / deviation * np.sqrt(returns.size))


def drawdown_curve(equity: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(equity)
    return (equity - peak) / peak


def max_drawdown(equity: np.ndarray) -> tuple[float, float]:
    """(fraction of peak equity, dollars) lost in the worst peak-to-trough decline."""
    if equity.size == 0:
        return 0.0, 0.0
    peak = np.maximum.accumulate(equity)
    decline = equity - peak
    trough = int(np.argmin(decline))
    return float(-(decline[trough] / peak[trough])), float(-decline[trough])


def probability_profitable(final_pnl: np.ndarray) -> float:
    return float((final_pnl > 0).mean())


def distribution_summary(values: np.ndarray) -> dict[str, float]:
    """Mean, dispersion and tails. Averages alone hide skew driven by rare large winners."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {key: float("nan") for key in
                ("mean", "median", "std", "iqr", "p5", "p25", "p75", "p95", "min", "max")}
    p5, p25, p75, p95 = np.percentile(finite, [5, 25, 75, 95])
    return {
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "std": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
        "iqr": float(p75 - p25),
        "p5": float(p5),
        "p25": float(p25),
        "p75": float(p75),
        "p95": float(p95),
        "min": float(finite.min()),
        "max": float(finite.max()),
    }
