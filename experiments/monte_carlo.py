"""Run the full Monte Carlo grid and save one row per simulation.

3 quoted spreads x 3 volatility regimes x 3 imbalance regimes = 27 market scenarios, times the
number of seeds, times the number of strategies. The default (400 seeds, 3 strategies) is
32,400 simulations, of which 10,800 belong to each strategy.

Writes `results/tables/monte_carlo_results.csv`, which every downstream table and figure is
computed from, plus `results/tables/monte_carlo_run.csv` recording how it was produced.

Usage::

    python experiments/monte_carlo.py [--seeds 400] [--processes 8]
"""

from __future__ import annotations

import argparse
import platform
import time

import pandas as pd

from lobsim.experiment import (
    DEFAULT_BASE_SEED,
    DEFAULT_SEEDS,
    STRATEGY_NAMES,
    run_grid,
    scenarios,
)
from lobsim.paths import TABLES, ensure_directories


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--processes", type=int, default=None)
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGY_NAMES))
    parser.add_argument("--output", default="monte_carlo_results.csv")
    args = parser.parse_args()
    ensure_directories()

    total = len(scenarios()) * len(args.strategies) * args.seeds
    print(f"{len(scenarios())} scenarios x {len(args.strategies)} strategies x "
          f"{args.seeds} seeds = {total:,} simulations")

    start = time.perf_counter()
    frame = run_grid(
        strategies=tuple(args.strategies),
        seeds=args.seeds,
        base_seed=args.base_seed,
        processes=args.processes,
    )
    runtime = time.perf_counter() - start

    frame.to_csv(TABLES / args.output, index=False)
    pd.DataFrame(
        [
            {
                "simulations": len(frame),
                "scenarios": len(scenarios()),
                "strategies": len(args.strategies),
                "seeds": args.seeds,
                "base_seed": args.base_seed,
                "processes": args.processes or "all cores",
                "events_simulated": int(frame["events"].sum()),
                "wall_clock_s": runtime,
                "simulations_per_second": len(frame) / runtime,
                "python": platform.python_version(),
                "platform": platform.platform(),
            }
        ]
    ).to_csv(TABLES / "monte_carlo_run.csv", index=False)

    print(f"\n{len(frame):,} simulations, {frame['events'].sum():,} events, "
          f"{runtime:.1f}s wall clock ({len(frame) / runtime:.0f} sims/s)")
    print(f"wrote {TABLES / args.output}")


if __name__ == "__main__":
    main()
