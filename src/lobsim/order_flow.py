"""Stochastic order flow: five independent Poisson processes.

Limit buys, limit sells, market buys, market sells and cancellations each arrive as a Poisson
process with its own intensity. The superposition of independent Poisson processes with rates
:math:`\\lambda_i` is Poisson with rate :math:`\\Lambda = \\sum_i \\lambda_i`, and each arrival
belongs to process *i* with probability :math:`\\lambda_i / \\Lambda`, independently. So one
exponential draw gives the time to the next event and one uniform draw gives its type::

    dt ~ Exponential(Lambda),   E[dt] = 1 / Lambda
    P(type = i) = lambda_i / Lambda

Order flow imbalance scales the buy and sell intensities symmetrically,

    lambda_B = lambda * (1 + I),    lambda_S = lambda * (1 - I)

so that :math:`I = (\\lambda_B - \\lambda_S) / (\\lambda_B + \\lambda_S)` by construction, and
I = 0.30 means 65% of directional arrivals are buys.

Limit prices are placed `k` ticks from the current efficient price, with `k` drawn from a
distribution concentrated near the touch. A limit order that lands on the wrong side of the
book crosses and takes liquidity; that is intended, and it is how the visible book follows the
efficient price.
"""

from __future__ import annotations

from itertools import accumulate

from .config import MarketConfig
from .events import Event, EventType
from .order import Side
from .rng import Streams

#: Indexable view of EventType, so event construction never pays for an enum lookup.
EVENT_TYPES = (
    EventType.LIMIT_BUY,
    EventType.LIMIT_SELL,
    EventType.MARKET_BUY,
    EventType.MARKET_SELL,
    EventType.CANCEL,
)


def _pick(cdf: tuple[float, ...], u: float) -> int:
    """Index of the category containing `u` in a cumulative distribution."""
    for index, bound in enumerate(cdf):
        if u < bound:
            return index
    return len(cdf) - 1


def imbalanced_rates(market: MarketConfig) -> tuple[float, float, float, float, float]:
    """(limit buy, limit sell, market buy, market sell, cancel) intensities after imbalance."""
    buy_tilt = 1.0 + market.imbalance
    sell_tilt = 1.0 - market.imbalance
    return (
        market.limit_buy_rate * buy_tilt,
        market.limit_sell_rate * sell_tilt,
        market.market_buy_rate * buy_tilt,
        market.market_sell_rate * sell_tilt,
        market.cancel_rate,
    )


class PoissonOrderFlow:
    """Generates the next event of the superposed arrival process."""

    __slots__ = (
        "rates",
        "total_rate",
        "mean_interarrival",
        "_type_cdf",
        "_size_cdf",
        "_sizes",
        "_offset_cdf",
        "_streams",
    )

    def __init__(self, market: MarketConfig, streams: Streams) -> None:
        self.rates = imbalanced_rates(market)
        self.total_rate = sum(self.rates)
        self.mean_interarrival = 1.0 / self.total_rate
        self._type_cdf = tuple(accumulate(rate / self.total_rate for rate in self.rates))
        self._sizes = market.size_choices
        self._size_cdf = tuple(accumulate(market.size_probs))
        self._offset_cdf = tuple(accumulate(market.offset_probs))
        self._streams = streams

    def next_interarrival(self) -> float:
        """Time until the next event of the superposed process."""
        return self.mean_interarrival * self._streams.interarrival.next()

    def build_event(self, timestamp: float, reference_ticks: int) -> Event:
        """Type, size and price of the event arriving at `timestamp`."""
        streams = self._streams
        type_index = _pick(self._type_cdf, streams.event_type.next())
        event_type = EVENT_TYPES[type_index]

        if event_type == EventType.CANCEL:
            return Event(timestamp, event_type, None, 0, 0)

        quantity = self._sizes[_pick(self._size_cdf, streams.size.next())]
        if event_type == EventType.MARKET_BUY:
            return Event(timestamp, event_type, Side.BUY, 0, quantity)
        if event_type == EventType.MARKET_SELL:
            return Event(timestamp, event_type, Side.SELL, 0, quantity)

        offset = 1 + _pick(self._offset_cdf, streams.offset.next())
        if event_type == EventType.LIMIT_BUY:
            return Event(timestamp, event_type, Side.BUY, reference_ticks - offset, quantity)
        return Event(timestamp, event_type, Side.SELL, reference_ticks + offset, quantity)
