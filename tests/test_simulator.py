from dataclasses import replace

import numpy as np
import pytest

from lobsim.config import MarketConfig, SimulationConfig, StrategyConfig, scenario_config
from lobsim.matching_engine import MatchingEngine, limit_order, market_order
from lobsim.order import MARKET_MAKER, Side
from lobsim.portfolio import Portfolio
from lobsim.simulator import run_simulation

BASE = SimulationConfig()


def test_deterministic_round_trip_captures_the_spread():
    """No randomness: quote 10 x 99.99 / 100.01, get both sides hit, capture $0.20.

    This walks the real matching engine and the real portfolio, so it fails if either the
    fill prices or the cash accounting are wrong.
    """
    engine = MatchingEngine()
    portfolio = Portfolio(100_000.0)
    bid = limit_order(engine, Side.BUY, 9_999, 10, trader_id=MARKET_MAKER)
    ask = limit_order(engine, Side.SELL, 10_001, 10, trader_id=MARKET_MAKER)
    engine.submit(bid)
    engine.submit(ask)

    for taker in (market_order(engine, Side.SELL, 10), market_order(engine, Side.BUY, 10)):
        for trade in engine.submit(taker):
            side = Side.BUY if trade.buyer == MARKET_MAKER else Side.SELL
            portfolio.on_fill(side, trade.price_ticks * 0.01, trade.quantity)

    assert portfolio.inventory == 0
    assert portfolio.realized_pnl == pytest.approx(0.20)
    assert portfolio.total_pnl(100.0) == pytest.approx(0.20)


def test_same_seed_reproduces_the_run():
    first = run_simulation(BASE, "fixed_spread", 42).summary
    second = run_simulation(BASE, "fixed_spread", 42).summary
    assert first == second


def test_different_seeds_give_different_runs():
    first = run_simulation(BASE, "fixed_spread", 1).summary
    second = run_simulation(BASE, "fixed_spread", 2).summary
    assert first["final_pnl"] != second["final_pnl"]


def test_price_is_constant_without_diffusion_or_impact():
    market = replace(BASE.market, volatility=0.0, impact_per_share=0.0)
    result = run_simulation(replace(BASE, market=market), "fixed_spread", 3)
    assert np.all(result.path["efficient_price"] == BASE.market.initial_price)


def test_market_order_flow_moves_the_price_through_impact():
    """With no diffusion, the efficient price is exactly the cumulative signed market volume."""
    market = replace(BASE.market, volatility=0.0, market_sell_rate=0.0, impact_per_share=0.001)
    result = run_simulation(replace(BASE, market=market), "fixed_spread", 4)
    prices = result.path["efficient_price"]
    assert np.all(np.diff(prices) >= 0)  # buy pressure only
    assert prices[-1] > BASE.market.initial_price


def test_impact_makes_fills_adversely_selected():
    """Informative flow is what turns a passive fill from a free spread into a risk."""
    tight = scenario_config("tight", "medium", "balanced")
    uninformed = replace(tight, market=replace(tight.market, impact_per_share=0.0))
    seeds = range(30)

    def average(config, field):
        return np.mean([run_simulation(config, "fixed_spread", s).summary[field] for s in seeds])

    assert average(tight, "adverse_selection_per_share") > average(
        uninformed, "adverse_selection_per_share"
    )
    assert average(tight, "markout_per_share") < average(uninformed, "markout_per_share")


def test_markout_decomposes_into_edge_minus_adverse_selection():
    summary = run_simulation(scenario_config("wide", "high", "balanced"), "fixed_spread", 12).summary
    assert summary["markout_per_share"] == pytest.approx(
        summary["quoted_edge_per_share"] - summary["adverse_selection_per_share"]
    )
    assert summary["quoted_edge_per_share"] > 0


def test_event_count_is_close_to_lambda_times_horizon():
    summary = run_simulation(BASE, "fixed_spread", 4).summary
    assert summary["events"] == pytest.approx(48 * BASE.market.horizon, rel=0.05)


def test_snapshot_path_covers_the_horizon():
    result = run_simulation(BASE, "fixed_spread", 5)
    path = result.path
    assert path["time"].size == BASE.snapshot_count
    assert path["time"][-1] == pytest.approx(BASE.market.horizon)
    assert np.all(np.diff(path["time"]) > 0)


def test_accounting_identity_holds_at_the_end_of_a_run():
    result = run_simulation(BASE, "inventory_aware", 6)
    summary = result.summary
    assert summary["final_pnl"] == pytest.approx(summary["realized_pnl"] + summary["unrealized_pnl"])


def test_equity_path_matches_cash_plus_marked_inventory():
    path = run_simulation(BASE, "fixed_spread", 7).path
    expected = path["cash"] + path["inventory"] * path["efficient_price"]
    assert np.allclose(path["equity"], expected)


def test_the_maker_never_takes_liquidity():
    """Quotes are clamped to stay passive, so every strategy fill earns the spread, not pays it."""
    result = run_simulation(BASE, "fixed_spread", 8, keep_event_log=True)
    for row in result.event_log:
        bid, ask = row["best_bid"], row["best_ask"]
        if bid is not None and ask is not None:
            assert bid < ask


def test_inventory_limit_binds_quoting():
    config = replace(BASE, strategy=replace(BASE.strategy, max_inventory=5))
    summary = run_simulation(config, "fixed_spread", 9).summary
    assert abs(summary["final_inventory"]) <= 5 + BASE.strategy.quote_size


def test_wider_quotes_fill_less_often():
    tight = run_simulation(scenario_config("tight", "medium", "balanced"), "fixed_spread", 10)
    wide = run_simulation(scenario_config("wide", "medium", "balanced"), "fixed_spread", 10)
    assert wide.summary["mm_volume"] < tight.summary["mm_volume"]


def test_buy_heavy_flow_pushes_the_maker_short():
    """Persistent buy pressure lifts the maker's offers, so it accumulates a short position."""
    config = scenario_config("tight", "medium", "buy_heavy")
    inventories = [run_simulation(config, "fixed_spread", seed).summary["mean_inventory"]
                   for seed in range(20)]
    assert np.mean(inventories) < 0


def test_no_trading_when_the_strategy_cannot_quote():
    config = replace(BASE, strategy=replace(BASE.strategy, max_inventory=0))
    summary = run_simulation(config, "fixed_spread", 11).summary
    assert summary["mm_volume"] == 0
    assert summary["final_pnl"] == 0.0


def test_market_config_defaults_are_the_documented_baseline():
    market = MarketConfig()
    assert (market.tick_size, market.initial_price) == (0.01, 100.0)
    assert market.initial_price_ticks == 10_000
    assert StrategyConfig().quote_size == 5
