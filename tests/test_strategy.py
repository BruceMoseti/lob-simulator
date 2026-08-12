from dataclasses import replace

from lobsim.config import StrategyConfig
from lobsim.strategies import (
    FixedSpreadMarketMaker,
    InventoryAwareMarketMaker,
    MarketState,
    VolatilityAdaptiveMarketMaker,
)

CONFIG = StrategyConfig(half_spread_ticks=1, quote_size=5, max_inventory=50)


def state(mid=10_000.0, inventory=0, time=0.0, bid=9_999, ask=10_001):
    return MarketState(time, bid, ask, mid, inventory)


def test_fixed_spread_quotes_are_symmetric_around_the_mid():
    assert FixedSpreadMarketMaker(CONFIG).quotes(state()) == (9_999, 10_001)


def test_fixed_spread_widens_with_the_configured_half_spread():
    maker = FixedSpreadMarketMaker(replace(CONFIG, half_spread_ticks=4))
    assert maker.quotes(state()) == (9_996, 10_004)


def test_quotes_stay_symmetric_on_a_half_tick_mid():
    bid, ask = FixedSpreadMarketMaker(CONFIG).quotes(state(mid=10_000.5))
    assert 10_000.5 - bid == ask - 10_000.5


def test_long_inventory_limit_pulls_the_bid():
    maker = FixedSpreadMarketMaker(CONFIG)
    assert maker.quotes(state(inventory=50)) == (None, 10_001)


def test_short_inventory_limit_pulls_the_ask():
    maker = FixedSpreadMarketMaker(CONFIG)
    assert maker.quotes(state(inventory=-50)) == (9_999, None)


def test_inventory_aware_is_identical_to_fixed_spread_when_flat():
    flat = state()
    assert InventoryAwareMarketMaker(CONFIG).quotes(flat) == FixedSpreadMarketMaker(CONFIG).quotes(flat)


def test_long_inventory_skews_both_quotes_down():
    maker = InventoryAwareMarketMaker(CONFIG)  # gamma = 0.04 ticks per share
    bid, ask = maker.quotes(state(inventory=25))
    assert (bid, ask) == (9_998, 10_000)


def test_short_inventory_skews_both_quotes_up():
    maker = InventoryAwareMarketMaker(CONFIG)
    bid, ask = maker.quotes(state(inventory=-25))
    assert (bid, ask) == (10_000, 10_002)


def test_skew_grows_with_inventory():
    maker = InventoryAwareMarketMaker(CONFIG)
    small = maker.quotes(state(inventory=10))[0]
    large = maker.quotes(state(inventory=40))[0]
    assert large < small


def test_volatility_adaptive_quotes_at_the_floor_in_a_quiet_market():
    maker = VolatilityAdaptiveMarketMaker(CONFIG)
    for step in range(20):
        quotes = maker.quotes(state(mid=10_000.0, time=step * 0.5))
    assert quotes == (9_999, 10_001)


def test_volatility_adaptive_widens_when_the_mid_moves():
    maker = VolatilityAdaptiveMarketMaker(CONFIG)
    mid = 10_000.0
    for step in range(1, 40):
        mid += 3.0 if step % 2 else -2.0
        bid, ask = maker.quotes(state(mid=mid, time=step * 0.5))
    assert ask - bid > 2


def test_volatility_adaptive_never_exceeds_the_cap():
    config = replace(CONFIG, max_half_spread_ticks=3)
    maker = VolatilityAdaptiveMarketMaker(config)
    mid = 10_000.0
    for step in range(1, 40):
        mid += 100.0 if step % 2 else -90.0
        bid, ask = maker.quotes(state(mid=mid, time=step * 0.5))
    assert ask - bid <= 6
