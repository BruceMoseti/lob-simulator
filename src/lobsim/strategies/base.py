"""Strategy interface.

A strategy sees only what an exchange feed would show it: the touch, the mid, the clock and its
own inventory. It never sees the latent efficient price that drives the simulated order flow,
which is the whole reason adverse selection can hurt it.

Each call returns the price levels the strategy *wants* to be quoting. The simulator diffs those
against its live orders and only cancels and replaces when a price changed, so a quote that is
still wanted keeps its place in the FIFO queue.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..config import StrategyConfig


@dataclass(slots=True)
class MarketState:
    time: float
    best_bid: int | None
    best_ask: int | None
    mid_ticks: float  # last observed mid, in ticks
    inventory: int


class Strategy(ABC):
    name = "strategy"

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    def quotes(self, state: MarketState) -> tuple[int | None, int | None]:
        """Desired (bid, ask) in ticks; None on a side means "do not quote that side"."""
        bid, ask = self._raw_quotes(state)
        limit = self.config.max_inventory
        if state.inventory >= limit:
            bid = None
        if state.inventory <= -limit:
            ask = None
        return bid, ask

    @abstractmethod
    def _raw_quotes(self, state: MarketState) -> tuple[int | None, int | None]:
        """Quotes before inventory limits are applied."""
