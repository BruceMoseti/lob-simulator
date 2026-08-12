"""Discrete events.

Nothing happens between events. The clock jumps from one event timestamp to the next::

    12.0043  LIMIT_BUY   99.99 x 5
    12.0182  MARKET_SELL       x 2
    12.0241  CANCEL
    12.0308  LIMIT_SELL 100.02 x 10
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from .order import Side


class EventType(IntEnum):
    LIMIT_BUY = 0
    LIMIT_SELL = 1
    MARKET_BUY = 2
    MARKET_SELL = 3
    CANCEL = 4


#: Side associated with each event type (None for cancellations).
EVENT_SIDE: dict[EventType, Side | None] = {
    EventType.LIMIT_BUY: Side.BUY,
    EventType.LIMIT_SELL: Side.SELL,
    EventType.MARKET_BUY: Side.BUY,
    EventType.MARKET_SELL: Side.SELL,
    EventType.CANCEL: None,
}


@dataclass(slots=True)
class Event:
    timestamp: float
    event_type: EventType
    side: Side | None
    price_ticks: int  # 0 for market orders and cancellations
    quantity: int  # 0 for cancellations
