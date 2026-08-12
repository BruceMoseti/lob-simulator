"""Validate the stochastic model before trusting any trading result.

Checks, all against the configuration that produced them:

* interarrival times are Exponential(1/Lambda) with the right mean (Kolmogorov-Smirnov test),
* the number of events over a horizon T is close to Lambda * T,
* the realised mix of limit / market / cancel events matches the intensity shares,
* the realised buy share matches the requested order flow imbalance,
* the realised volatility of the efficient price matches the configured sigma,
* order sizes and limit price offsets follow their configured distributions.

Writes `results/tables/model_validation.csv` and the histogram behind the interarrival check.

Usage::

    python experiments/validate_model.py [--draws 200000]
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from lobsim.config import IMBALANCE_REGIMES, VOLATILITY_REGIMES, MarketConfig, scenario_config
from lobsim.events import EventType
from lobsim.order import Side
from lobsim.order_flow import PoissonOrderFlow
from lobsim.paths import TABLES, ensure_directories
from lobsim.rng import Streams
from lobsim.simulator import run_simulation

EVENT_LABELS = ["limit_buy", "limit_sell", "market_buy", "market_sell", "cancel"]


def sample_flow(market: MarketConfig, draws: int, seed: int):
    flow = PoissonOrderFlow(market, Streams.from_seed(seed))
    gaps = np.empty(draws)
    types = np.empty(draws, dtype=np.int8)
    sides = np.empty(draws, dtype=np.int8)
    sizes = np.empty(draws, dtype=np.int16)
    offsets = np.zeros(draws, dtype=np.int16)
    now = 0.0
    for i in range(draws):
        gap = flow.next_interarrival()
        now += gap
        event = flow.build_event(now, 10_000)
        gaps[i] = gap
        types[i] = int(event.event_type)
        sides[i] = 0 if event.side is None else int(event.side)
        sizes[i] = event.quantity
        if event.event_type in (EventType.LIMIT_BUY, EventType.LIMIT_SELL):
            offsets[i] = abs(event.price_ticks - 10_000)
    return flow, gaps, types, sides, sizes, offsets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=200_000)
    args = parser.parse_args()
    ensure_directories()

    market = MarketConfig()
    flow, gaps, types, sides, sizes, offsets = sample_flow(market, args.draws, seed=101)
    checks: list[dict] = []

    def check(name, requested, observed, tolerance, extra=""):
        checks.append(
            {
                "check": name,
                "requested": requested,
                "observed": observed,
                "abs_error": abs(observed - requested),
                "tolerance": tolerance,
                "passed": abs(observed - requested) <= tolerance,
                "note": extra,
            }
        )

    # --- arrival process -----------------------------------------------------
    check("mean interarrival (s)", flow.mean_interarrival, float(gaps.mean()), 5e-4)
    check("interarrival std (s)", flow.mean_interarrival, float(gaps.std()), 5e-4,
          "exponential has std = mean")
    # At this sample size a KS *p-value* rejects on differences far too small to matter, so the
    # pass criterion is the effect size (largest CDF gap) and the p-value is reported alongside.
    ks = stats.kstest(gaps, "expon", args=(0.0, flow.mean_interarrival))
    check("interarrival KS distance from Exponential", 0.0, float(ks.statistic), 0.01,
          f"p = {ks.pvalue:.3f}")
    horizon = float(gaps.sum())
    check("events over the sampled horizon", flow.total_rate * horizon, float(args.draws),
          0.02 * args.draws, f"lambda = {flow.total_rate:.1f}/s, T = {horizon:.0f}s")

    # --- event mix -----------------------------------------------------------
    shares = np.bincount(types, minlength=5) / args.draws
    expected = np.array(flow.rates) / flow.total_rate
    for label, want, got in zip(EVENT_LABELS, expected, shares):
        check(f"share of {label} events", float(want), float(got), 0.01)

    # --- sizes and price offsets --------------------------------------------
    directional = sizes[types != int(EventType.CANCEL)]
    for size, probability in zip(market.size_choices, market.size_probs):
        check(f"share of {size} share orders", probability,
              float((directional == size).mean()), 0.01)
    limit_offsets = offsets[offsets > 0]
    for k, probability in enumerate(market.offset_probs, start=1):
        check(f"share of limit orders {k} tick(s) out", probability,
              float((limit_offsets == k).mean()), 0.01)

    # --- order flow imbalance ------------------------------------------------
    for name, imbalance in IMBALANCE_REGIMES.items():
        _, _, _, regime_sides, _, _ = sample_flow(
            MarketConfig(imbalance=imbalance), args.draws // 4, seed=202
        )
        directional_sides = regime_sides[regime_sides != 0]
        buy_share = float((directional_sides == int(Side.BUY)).mean())
        check(f"buy share, {name} flow", (1 + imbalance) / 2, buy_share, 0.01,
              f"I = {imbalance:+.2f}")

    # --- efficient price volatility -----------------------------------------
    # The efficient price is a diffusion plus the permanent impact of market order volume, so
    # the configured sigma is only its diffusion component. It is checked with impact switched
    # off, and the share of variance the impact term adds is reported next to it.
    for name, regime in VOLATILITY_REGIMES.items():
        config = scenario_config("medium", name, "balanced")
        no_impact = replace(config, market=replace(config.market, impact_per_share=0.0))
        realised = {}
        for label, variant in (("diffusion", no_impact), ("total", config)):
            samples = []
            for seed in range(50):
                path = run_simulation(variant, "fixed_spread", 5_000 + seed).path
                steps = np.diff(path["efficient_price"])
                dt = float(np.diff(path["time"]).mean())
                samples.append(steps.std(ddof=1) / np.sqrt(dt))
            realised[label] = float(np.mean(samples))
        impact_share = 1 - (regime.volatility / realised["total"]) ** 2
        check(f"efficient price sigma, {name} volatility", regime.volatility,
              realised["diffusion"], 0.1 * regime.volatility,
              f"$/sqrt(s); impact adds {impact_share:.0%} of total variance")

    frame = pd.DataFrame(checks)
    frame.to_csv(TABLES / "model_validation.csv", index=False)

    counts, edges = np.histogram(gaps, bins=60, range=(0.0, 6 * flow.mean_interarrival))
    density = counts / (counts.sum() * np.diff(edges))
    centers = 0.5 * (edges[:-1] + edges[1:])
    pd.DataFrame(
        {
            "bin_center": centers,
            "density": density,
            "exponential_pdf": stats.expon.pdf(centers, scale=flow.mean_interarrival),
        }
    ).to_csv(TABLES / "interarrival_histogram.csv", index=False)

    with pd.option_context("display.width", 130, "display.max_colwidth", 40):
        print(frame.to_string(index=False))
    failures = int((~frame["passed"]).sum())
    print(f"\n{len(frame) - failures}/{len(frame)} checks passed")
    print(f"wrote {TABLES / 'model_validation.csv'}")
    if failures:
        raise SystemExit(f"{failures} validation checks failed")


if __name__ == "__main__":
    main()
