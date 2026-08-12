"""Calibrate and report the one free parameter of the market model: price impact.

Market orders move the efficient price permanently by `impact_per_share` dollars per share in
the direction of the aggressor. That single coefficient controls how informative taking flow
is, and therefore how badly a resting quote is adversely selected. With it set to zero, order
flow carries no information at all: the maker collects the spread from uninformed traders and
market making is close to riskless, which is not a market worth studying.

The default is calibrated against two observable quantities rather than against any strategy's
profitability:

* the **markout on a passive fill** should be a material fraction of the spread being quoted,
  which is what makes a one tick quote a genuine risk decision rather than a free option;
* the **share of efficient price variance** that comes from order flow should be plausible
  rather than dominant.

This script sweeps the coefficient and reports both, together with what each value implies for
each strategy, so how much of the conclusion rides on the calibration is visible instead of
buried. It writes `results/tables/impact_sweep.csv`.

Usage::

    python experiments/impact_sweep.py [--seeds 200]
"""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from lobsim.config import MarketConfig, scenario_config
from lobsim.experiment import STRATEGY_NAMES
from lobsim.paths import TABLES, ensure_directories
from lobsim.simulator import run_simulation

IMPACT_LEVELS = (0.0, 0.0005, 0.001, 0.002, 0.004)


def run_cell(job: tuple[float, str, str, str, int]) -> dict:
    """One (impact, volatility, spread, strategy) cell of the sweep, over `seeds` seeds."""
    impact, volatility, spread, strategy, seeds = job
    base = scenario_config(spread, volatility, "balanced")
    config = replace(base, market=replace(base.market, impact_per_share=impact))
    summaries, steps, spacing = [], [], 1.0
    for index in range(seeds):
        result = run_simulation(config, strategy, 4_000 + index)
        summaries.append(result.summary)
        if index < 20:
            steps.append(np.diff(result.path["efficient_price"]))
            spacing = float(np.diff(result.path["time"]).mean())
    frame = pd.DataFrame(summaries)
    increments = np.concatenate(steps)
    return {
        "impact_per_share": impact,
        "volatility_regime": volatility,
        "spread_regime": spread,
        "strategy": strategy,
        "runs": len(frame),
        "mean_pnl": frame["final_pnl"].mean(),
        "median_pnl": frame["final_pnl"].median(),
        "prob_profitable": (frame["final_pnl"] > 0).mean(),
        "quoted_edge_per_share": frame["quoted_edge_per_share"].mean(),
        "adverse_selection_per_share": frame["adverse_selection_per_share"].mean(),
        "markout_per_share": frame["markout_per_share"].mean(),
        "realized_per_share": frame["realized_per_share"].mean(),
        "mm_volume": frame["mm_volume"].mean(),
        "realized_volatility": increments.std(ddof=1) / np.sqrt(spacing),
        "diffusion_volatility": config.market.volatility,
    }


def sweep(seeds: int) -> pd.DataFrame:
    jobs = [
        (impact, volatility, spread, strategy, seeds)
        for impact in IMPACT_LEVELS
        for volatility in ("low", "medium", "high")
        for spread in ("tight", "medium", "wide")
        for strategy in STRATEGY_NAMES
    ]
    with Pool(os.cpu_count()) as pool:
        rows = pool.map(run_cell, jobs)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=200)
    args = parser.parse_args()
    ensure_directories()

    frame = sweep(args.seeds)
    frame.to_csv(TABLES / "impact_sweep.csv", index=False)

    baseline = frame[
        (frame["strategy"] == "fixed_spread")
        & (frame["volatility_regime"] == "medium")
        & (frame["spread_regime"] == "tight")
    ]
    print("naive one tick quoter, baseline regime (medium volatility, balanced flow)\n")
    print(
        baseline[
            ["impact_per_share", "mean_pnl", "median_pnl", "prob_profitable",
             "quoted_edge_per_share", "adverse_selection_per_share", "markout_per_share",
             "mm_volume", "realized_volatility", "diffusion_volatility"]
        ].to_string(index=False, float_format=lambda value: f"{value:,.4f}")
    )
    default = MarketConfig().impact_per_share
    chosen = baseline[baseline["impact_per_share"] == default]
    edge = float(chosen["quoted_edge_per_share"].iloc[0])
    adverse = float(chosen["adverse_selection_per_share"].iloc[0])
    variance_share = 1 - (
        float(chosen["diffusion_volatility"].iloc[0]) / float(chosen["realized_volatility"].iloc[0])
    ) ** 2
    print(
        f"\nconfigured default: {default} $/share"
        f"\n  edge quoted on a passive fill  {edge:.4f} $/share"
        f"\n  taken back within one second   {adverse:.4f} $/share ({adverse / edge:.0%} of it)"
        f"\n  flow driven price variance     {variance_share:.0%} of the total"
        f"\n  naive one tick quoter          mean PnL {float(chosen['mean_pnl'].iloc[0]):.2f}, "
        f"profitable in {float(chosen['prob_profitable'].iloc[0]):.0%} of runs"
    )
    print(f"wrote {TABLES / 'impact_sweep.csv'}")


if __name__ == "__main__":
    main()
