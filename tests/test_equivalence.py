"""The optimized simulator must be the same simulator.

Two optimizations separate the reference implementation from the current one: batched instead
of per-event random draws, and sampled snapshots in preallocated arrays instead of a dictionary
per event with full book depth. Neither may move a single number in the result. A faster
simulator that changes the economics is a different simulator, not an optimization.
"""

import numpy as np
import pytest

from lobsim.config import SimulationConfig, reference_config, scenario_config
from lobsim.simulator import run_simulation

SCENARIOS = [
    ("tight", "low", "balanced"),
    ("medium", "medium", "buy_heavy"),
    ("wide", "high", "sell_heavy"),
]


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("strategy", ["fixed_spread", "inventory_aware", "vol_adaptive"])
def test_summaries_are_identical(scenario, strategy):
    fast = scenario_config(*scenario)
    reference = reference_config(fast)
    assert run_simulation(fast, strategy, 17).summary == run_simulation(reference, strategy, 17).summary


def test_recorded_paths_are_identical():
    fast = SimulationConfig()
    reference = reference_config(fast)
    fast_path = run_simulation(fast, "inventory_aware", 23).path
    reference_path = run_simulation(reference, "inventory_aware", 23).path
    for name, column in fast_path.items():
        assert np.array_equal(column, reference_path[name]), name


def test_keeping_the_event_log_does_not_change_the_result():
    config = SimulationConfig()
    plain = run_simulation(config, "fixed_spread", 31).summary
    logged = run_simulation(config, "fixed_spread", 31, keep_event_log=True)
    assert logged.summary == plain
    assert len(logged.event_log) == plain["events"]
