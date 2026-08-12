"""Market making strategies.

Three variants, each adding exactly one mechanism to the previous one:

1. `FixedSpreadMarketMaker` — quote symmetrically around the mid at a fixed half spread, stop
   quoting a side at the inventory limit. Deliberately naive: it is the control.
2. `InventoryAwareMarketMaker` — quote around a reservation price
   :math:`r_t = S_t - \\gamma q_t`, so holding a long position pulls both quotes down, making
   the strategy less likely to buy more and more likely to sell.
3. `VolatilityAdaptiveMarketMaker` — inventory aware, plus a half spread that widens with the
   volatility the strategy estimates from the mid it observes.

Isolating one mechanism per variant is what makes the strategy comparison interpretable: any
difference between 1 and 2 is the inventory skew, and between 2 and 3 is the volatility
response.
"""

from __future__ import annotations

from math import ceil, exp, floor

from ..config import StrategyConfig
from .base import MarketState, Strategy


def _quotes_around(center: float, half_spread: int) -> tuple[int, int]:
    """Widest pair of tick prices no closer than `half_spread` to `center`.

    Rounding the centre to a tick first would bias the quotes: with a one tick market spread the
    mid sits on a half tick, and a mid rounded up would place the bid at the touch while leaving
    the ask a tick behind it, so the maker buys far more often than it sells. Rounding each side
    outward instead keeps the pair symmetric about the true mid.
    """
    return floor(center - half_spread), ceil(center + half_spread)


class FixedSpreadMarketMaker(Strategy):
    name = "fixed_spread"

    def _raw_quotes(self, state: MarketState) -> tuple[int | None, int | None]:
        return _quotes_around(state.mid_ticks, self.config.half_spread_ticks)


class InventoryAwareMarketMaker(Strategy):
    name = "inventory_aware"

    def _raw_quotes(self, state: MarketState) -> tuple[int | None, int | None]:
        reservation = state.mid_ticks - self.config.gamma_ticks * state.inventory
        return _quotes_around(reservation, self._half_spread(state))

    def _half_spread(self, state: MarketState) -> int:
        return self.config.half_spread_ticks


class VolatilityAdaptiveMarketMaker(InventoryAwareMarketMaker):
    """Widens its quotes when the observed mid becomes volatile.

    The volatility estimate is an exponentially weighted average of :math:`(\\Delta m)^2 /
    \\Delta t` over mid observations spaced at least `vol_sample_interval` apart, giving
    :math:`\\hat\\sigma` in ticks per sqrt(second). Sampling on a coarse grid rather than every
    event keeps the discreteness of the mid from dominating the estimate.

    The half spread is `vol_coefficient * sigma_hat` ticks, floored at the scenario's half
    spread and capped, so this strategy quotes at least as wide as the inventory aware quoter.
    """

    name = "vol_adaptive"

    def __init__(self, config: StrategyConfig) -> None:
        super().__init__(config)
        self._last_time = 0.0
        self._last_mid: float | None = None
        self._variance = 0.0  # ticks^2 per second
        self._decay = exp(-0.5 / config.vol_halflife) if config.vol_halflife > 0 else 0.0

    def _half_spread(self, state: MarketState) -> int:
        self._update_variance(state)
        config = self.config
        target = ceil(config.vol_coefficient * self._variance**0.5)
        return max(config.half_spread_ticks, min(config.max_half_spread_ticks, target))

    def _update_variance(self, state: MarketState) -> None:
        if self._last_mid is None:
            self._last_time, self._last_mid = state.time, state.mid_ticks
            return
        elapsed = state.time - self._last_time
        if elapsed < 0.5:  # one volatility observation every half second
            return
        change = state.mid_ticks - self._last_mid
        weight = self._decay ** (elapsed / 0.5)
        self._variance = weight * self._variance + (1.0 - weight) * change * change / elapsed
        self._last_time, self._last_mid = state.time, state.mid_ticks


STRATEGIES: dict[str, type[Strategy]] = {
    FixedSpreadMarketMaker.name: FixedSpreadMarketMaker,
    InventoryAwareMarketMaker.name: InventoryAwareMarketMaker,
    VolatilityAdaptiveMarketMaker.name: VolatilityAdaptiveMarketMaker,
}
