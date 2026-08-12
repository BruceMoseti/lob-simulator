"""Monte Carlo experiment design.

The grid is 3 quoted spreads x 3 volatility regimes x 3 order flow imbalance regimes = 27
market scenarios, each run with the same number of independent random seeds, for each strategy.
With 400 seeds that is 10,800 simulations per strategy.

Seeds are **common random numbers**: seed *i* is the same seed in every scenario and for every
strategy. Within a scenario the 400 runs are independent, so scenario level statistics are
unaffected, but comparisons *between* strategies or scenarios are paired, which removes a large
part of the sampling noise from the differences that the research question is about.

A run is fully determined by `(spread, volatility, imbalance, strategy, seed)`, and those five
fields are stored next to the results, so every row of every table can be reproduced.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from multiprocessing import Pool

import pandas as pd

from .config import IMBALANCE_REGIMES, SPREAD_LEVELS, VOLATILITY_REGIMES, scenario_config
from .simulator import run_simulation

DEFAULT_SEEDS = 400
DEFAULT_BASE_SEED = 20_240_101
STRATEGY_NAMES = ("fixed_spread", "inventory_aware", "vol_adaptive")


@dataclass(frozen=True, slots=True)
class Task:
    spread: str
    volatility: str
    imbalance: str
    strategy: str
    seed: int


def scenarios() -> list[tuple[str, str, str]]:
    """The 27 (spread, volatility, imbalance) combinations."""
    return [
        (spread, volatility, imbalance)
        for spread in SPREAD_LEVELS
        for volatility in VOLATILITY_REGIMES
        for imbalance in IMBALANCE_REGIMES
    ]


def build_tasks(
    strategies: tuple[str, ...] = STRATEGY_NAMES,
    seeds: int = DEFAULT_SEEDS,
    base_seed: int = DEFAULT_BASE_SEED,
) -> list[Task]:
    return [
        Task(spread, volatility, imbalance, strategy, base_seed + index)
        for spread, volatility, imbalance in scenarios()
        for strategy in strategies
        for index in range(seeds)
    ]


def run_task(task: Task) -> dict:
    config = scenario_config(task.spread, task.volatility, task.imbalance)
    summary = run_simulation(config, task.strategy, task.seed).summary
    return {
        "spread_regime": task.spread,
        "volatility_regime": task.volatility,
        "imbalance_regime": task.imbalance,
        **summary,
    }


def run_grid(
    strategies: tuple[str, ...] = STRATEGY_NAMES,
    seeds: int = DEFAULT_SEEDS,
    base_seed: int = DEFAULT_BASE_SEED,
    processes: int | None = None,
    progress_every: int = 2_000,
) -> pd.DataFrame:
    """Run the full grid and collect one row per simulation."""
    tasks = build_tasks(strategies, seeds, base_seed)
    processes = processes if processes is not None else os.cpu_count() or 1
    rows = []
    if processes == 1:
        for task in tasks:
            rows.append(run_task(task))
    else:
        with Pool(processes) as pool:
            for row in pool.imap_unordered(run_task, tasks, chunksize=64):
                rows.append(row)
                if progress_every and len(rows) % progress_every == 0:
                    print(f"  {len(rows):,} / {len(tasks):,} simulations", flush=True)
    frame = pd.DataFrame(rows)
    return frame.sort_values(
        ["strategy", "spread_regime", "volatility_regime", "imbalance_regime", "seed"]
    ).reset_index(drop=True)
