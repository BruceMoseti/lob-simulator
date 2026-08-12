"""Runtime benchmark and profile of the simulator.

Measures the same seeded workload under four builds of the same simulator:

===========================  ==========================================================
reference                    one random draw per call, a dict per event with full depth
batched RNG only             random numbers drawn in blocks of 4096
sampled recording only       snapshots on a fixed grid into preallocated arrays
optimized                    both
===========================  ==========================================================

All four must return identical summaries; the script checks that before reporting any timing,
because a speed-up that changes the numbers is not a speed-up. The ablation rows are what let
the improvement be attributed to a specific change instead of to "vectorization".

Each variant is timed several times and the *best* run is reported. Interference from the rest of
the machine only ever makes a timing worse, so the minimum is the cleanest estimate of the cost of
the code itself; a single trial moves the headline reduction by a point or more between runs.

Usage::

    python experiments/benchmark.py [--seeds 20] [--repeats 3] [--profile]
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import time
import tracemalloc
from dataclasses import replace

import pandas as pd

from lobsim.config import SimulationConfig, scenario_config
from lobsim.experiment import STRATEGY_NAMES
from lobsim.paths import TABLES, ensure_directories
from lobsim.simulator import run_simulation

WORKLOAD_SCENARIOS = [
    ("tight", "low", "balanced"),
    ("medium", "medium", "buy_heavy"),
    ("wide", "high", "sell_heavy"),
]

VARIANTS = {
    "reference": dict(batched_rng=False, record_every_event=True),
    "batched_rng": dict(batched_rng=True, record_every_event=True),
    "sampled_recording": dict(batched_rng=False, record_every_event=False),
    "optimized": dict(batched_rng=True, record_every_event=False),
}


def workload(seeds: int) -> list[tuple[SimulationConfig, str, int]]:
    return [
        (scenario_config(*scenario), strategy, 900 + index)
        for scenario in WORKLOAD_SCENARIOS
        for strategy in STRATEGY_NAMES
        for index in range(seeds)
    ]


def run_workload(jobs, **flags) -> tuple[float, int, list[dict]]:
    summaries = []
    start = time.perf_counter()
    for config, strategy, seed in jobs:
        summaries.append(run_simulation(replace(config, **flags), strategy, seed).summary)
    runtime = time.perf_counter() - start
    return runtime, sum(int(s["events"]) for s in summaries), summaries


def peak_memory_mb(job, **flags) -> float:
    config, strategy, seed = job
    tracemalloc.start()
    run_simulation(replace(config, **flags), strategy, seed)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1e6


def profile(jobs, name: str, **flags) -> str:
    profiler = cProfile.Profile()
    profiler.enable()
    for config, strategy, seed in jobs:
        run_simulation(replace(config, **flags), strategy, seed)
    profiler.disable()
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("tottime").print_stats(18)
    text = f"===== {name} =====\n{stream.getvalue()}\n"
    print(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20, help="seeds per scenario and strategy")
    parser.add_argument("--repeats", type=int, default=3, help="timed trials per variant")
    parser.add_argument("--profile", action="store_true", help="also write a cProfile report")
    args = parser.parse_args()

    ensure_directories()
    jobs = workload(args.seeds)
    print(
        f"benchmark workload: {len(jobs)} simulations per variant, "
        f"best of {args.repeats} trials\n"
    )

    rows, baseline_summaries, baseline_runtime = [], None, None
    for name, flags in VARIANTS.items():
        timings = []
        for _ in range(args.repeats):
            runtime, events, summaries = run_workload(jobs, **flags)
            timings.append(runtime)
            if baseline_summaries is None:
                baseline_summaries = summaries
            elif summaries != baseline_summaries:
                raise SystemExit(f"variant {name!r} changed the simulation results")
        runtime = min(timings)
        if baseline_runtime is None:
            baseline_runtime = runtime
        rows.append(
            {
                "variant": name,
                "simulations": len(jobs),
                "events": events,
                "repeats": args.repeats,
                "runtime_s": runtime,
                "runtime_s_worst": max(timings),
                "events_per_second": events / runtime,
                "peak_memory_mb": peak_memory_mb(jobs[0], **flags),
                "runtime_reduction_vs_reference": 1 - runtime / baseline_runtime,
            }
        )
        print(
            f"{name:20} {runtime:7.2f} s (worst {max(timings):5.2f})   "
            f"{events / runtime:10,.0f} events/s   "
            f"{rows[-1]['runtime_reduction_vs_reference']:+6.1%} vs reference"
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "runtime_benchmark.csv", index=False)
    print(f"\nwrote {TABLES / 'runtime_benchmark.csv'}")
    print("results identical across all four variants")

    if args.profile:
        text = profile(jobs[:60], "reference", **VARIANTS["reference"])
        text += profile(jobs[:60], "optimized", **VARIANTS["optimized"])
        (TABLES / "profile.txt").write_text(text)
        print(f"wrote {TABLES / 'profile.txt'}")


if __name__ == "__main__":
    main()
