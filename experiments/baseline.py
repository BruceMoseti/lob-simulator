"""One representative simulation per strategy, at the baseline market configuration.

The baseline is a 1 tick half spread, medium volatility and balanced order flow, which is
`scenario_config("tight", "medium", "balanced")` and also the default `SimulationConfig`.

Writes, for the analysis layer to plot:

* `results/tables/baseline_summary.csv` — one row per strategy,
* `results/tables/baseline_path_<strategy>.csv` — the sampled equity, inventory and price path,
* `results/tables/baseline_book_depth.csv` — a snapshot of the book part way through the run.

Usage::

    python experiments/baseline.py [--seed 7]
"""

from __future__ import annotations

import argparse

import pandas as pd

from lobsim.config import scenario_config
from lobsim.experiment import STRATEGY_NAMES
from lobsim.paths import TABLES, ensure_directories
from lobsim.simulator import run_simulation

REPORTED = [
    "strategy",
    "final_pnl",
    "realized_pnl",
    "unrealized_pnl",
    "sharpe",
    "max_drawdown_dollars",
    "fill_rate",
    "mm_volume",
    "final_inventory",
    "max_abs_inventory",
    "adverse_selection_per_share",
]


def book_depth_snapshot(config, seed: int) -> pd.DataFrame:
    """Visible depth half way through a run, as a tidy table."""
    result = run_simulation(config, "fixed_spread", seed, keep_event_log=True)
    row = result.event_log[len(result.event_log) // 2]
    rows = [
        {"side": side, "price": price * config.market.tick_size, "quantity": quantity}
        for side, levels in (("bid", row["bid_depth"]), ("ask", row["ask_depth"]))
        for price, quantity in levels
    ]
    frame = pd.DataFrame(rows)
    frame.attrs["time"] = row["time"]
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    ensure_directories()

    config = scenario_config("tight", "medium", "balanced")
    summaries = []
    for strategy in STRATEGY_NAMES:
        result = run_simulation(config, strategy, args.seed)
        summaries.append(result.summary)
        pd.DataFrame(result.path).to_csv(TABLES / f"baseline_path_{strategy}.csv", index=False)

    frame = pd.DataFrame(summaries)
    frame.to_csv(TABLES / "baseline_summary.csv", index=False)

    depth = book_depth_snapshot(config, args.seed)
    depth.to_csv(TABLES / "baseline_book_depth.csv", index=False)

    print(f"baseline scenario: tight spread, medium volatility, balanced flow, seed {args.seed}\n")
    print(frame[REPORTED].to_string(index=False, float_format=lambda value: f"{value:,.4f}"))
    best_bid = depth.loc[depth["side"] == "bid", "price"].max()
    best_ask = depth.loc[depth["side"] == "ask", "price"].min()
    print(f"\nbook snapshot at t = {depth.attrs['time']:.1f}s: "
          f"best bid {best_bid:.2f} / best ask {best_ask:.2f}")
    print(f"wrote {TABLES / 'baseline_summary.csv'} and the sampled paths")


if __name__ == "__main__":
    main()
