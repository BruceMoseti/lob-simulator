"""Validation of the stochastic model itself, before any trading result is trusted."""

import numpy as np
import pytest
from scipy import stats

from lobsim.config import MarketConfig
from lobsim.events import EventType
from lobsim.order import Side
from lobsim.order_flow import PoissonOrderFlow, imbalanced_rates
from lobsim.rng import Streams


def make_flow(seed=0, **market_kwargs):
    market = MarketConfig(**market_kwargs)
    return PoissonOrderFlow(market, Streams.from_seed(seed))


def draw(flow, n, reference=10_000):
    times, events = [], []
    now = 0.0
    for _ in range(n):
        now += flow.next_interarrival()
        times.append(now)
        events.append(flow.build_event(now, reference))
    return np.array(times), events


def test_total_intensity_is_the_sum_of_the_component_intensities():
    flow = make_flow()
    assert flow.total_rate == pytest.approx(15 + 15 + 5 + 5 + 8)
    assert flow.mean_interarrival == pytest.approx(1 / 48)


def test_imbalance_maps_to_the_requested_buy_share():
    rates = imbalanced_rates(MarketConfig(imbalance=0.30))
    limit_buy, limit_sell, market_buy, market_sell, _ = rates
    buys, sells = limit_buy + market_buy, limit_sell + market_sell
    assert (buys - sells) / (buys + sells) == pytest.approx(0.30)
    assert buys / (buys + sells) == pytest.approx(0.65)


def test_interarrival_times_are_exponential_with_the_right_mean():
    flow = make_flow(seed=1)
    times, _ = draw(flow, 40_000)
    gaps = np.diff(times)
    assert gaps.mean() == pytest.approx(1 / 48, rel=0.02)
    # Kolmogorov-Smirnov against Exponential(1/lambda); a low p-value would reject the model.
    assert stats.kstest(gaps, "expon", args=(0.0, 1 / 48)).pvalue > 0.01


def test_observed_event_count_matches_lambda_times_horizon():
    flow = make_flow(seed=2)
    horizon = 200.0
    now, count = 0.0, 0
    while True:
        now += flow.next_interarrival()
        if now >= horizon:
            break
        flow.build_event(now, 10_000)
        count += 1
    assert count == pytest.approx(48 * horizon, rel=0.03)


def test_event_type_proportions_match_the_intensity_shares():
    flow = make_flow(seed=3)
    _, events = draw(flow, 50_000)
    counts = np.bincount([int(e.event_type) for e in events], minlength=5) / len(events)
    expected = np.array(flow.rates) / flow.total_rate
    assert counts == pytest.approx(expected, abs=0.01)


def test_buy_heavy_flow_produces_the_requested_directional_split():
    flow = make_flow(seed=4, imbalance=0.30)
    _, events = draw(flow, 50_000)
    directional = [e for e in events if e.side is not None]
    buy_share = sum(e.side == Side.BUY for e in directional) / len(directional)
    assert buy_share == pytest.approx(0.65, abs=0.01)


def test_sell_heavy_flow_is_the_mirror_image():
    flow = make_flow(seed=5, imbalance=-0.30)
    _, events = draw(flow, 20_000)
    directional = [e for e in events if e.side is not None]
    buy_share = sum(e.side == Side.BUY for e in directional) / len(directional)
    assert buy_share == pytest.approx(0.35, abs=0.015)


def test_order_sizes_follow_the_configured_distribution():
    flow = make_flow(seed=6)
    _, events = draw(flow, 40_000)
    sizes = np.array([e.quantity for e in events if e.event_type != EventType.CANCEL])
    for size, probability in zip((1, 2, 5, 10), (0.40, 0.30, 0.20, 0.10)):
        assert (sizes == size).mean() == pytest.approx(probability, abs=0.01)


def test_limit_prices_sit_on_the_correct_side_of_the_reference():
    flow = make_flow(seed=7)
    _, events = draw(flow, 20_000, reference=10_000)
    offsets = {EventType.LIMIT_BUY: [], EventType.LIMIT_SELL: []}
    for event in events:
        if event.event_type in offsets:
            offsets[event.event_type].append(event.price_ticks - 10_000)
    buy_offsets = np.array(offsets[EventType.LIMIT_BUY])
    sell_offsets = np.array(offsets[EventType.LIMIT_SELL])
    assert buy_offsets.max() == -1 and buy_offsets.min() == -4
    assert sell_offsets.min() == 1 and sell_offsets.max() == 4
    for k, probability in zip((1, 2, 3, 4), (0.50, 0.25, 0.15, 0.10)):
        assert (np.abs(buy_offsets) == k).mean() == pytest.approx(probability, abs=0.02)


def test_market_orders_carry_no_price():
    flow = make_flow(seed=8)
    _, events = draw(flow, 5_000)
    for event in events:
        if event.event_type in (EventType.MARKET_BUY, EventType.MARKET_SELL):
            assert event.price_ticks == 0
            assert event.quantity > 0
