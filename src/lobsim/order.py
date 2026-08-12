"""Order and trade records.

Prices are stored as integer tick counts, never as floats. A book that adds and compares
floating point prices eventually fails to match two orders that a human would call equal;
integers make price equality exact and price-level dictionaries safe to key on.
Conversion to dollars happens at the reporting boundary only (see `MarketConfig.tick_size`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

#: Trader id used for the synthetic order flow (everything that is not the strategy).
NOISE_TRADER = "NOISE"
#: Trader id used for orders submitted by the market making strategy.
MARKET_MAKER = "MM"


class Side(IntEnum):
    """Order side. Values are +/-1 so they can be used as a signed multiplier."""

    BUY = 1
    SELL = -1


class OrderType(IntEnum):
    LIMIT = 0
    MARKET = 1
    CANCEL = 2


@dataclass(slots=True)
class Order:
    order_id: int
    side: Side
    price_ticks: int  # ignored for MARKET orders
    quantity: int
    timestamp: float
    trader_id: str = NOISE_TRADER
    order_type: OrderType = OrderType.LIMIT
    remaining_quantity: int = field(default=-1)

    def __post_init__(self) -> None:
        if self.remaining_quantity < 0:
            self.remaining_quantity = self.quantity

    @property
    def filled_quantity(self) -> int:
        return self.quantity - self.remaining_quantity

    @property
    def is_filled(self) -> bool:
        return self.remaining_quantity == 0


@dataclass(slots=True)
class Trade:
    timestamp: float
    price_ticks: int
    quantity: int
    buy_order_id: int
    sell_order_id: int
    buyer: str
    seller: str
    aggressor_side: Side

    def counterparty_of(self, trader_id: str) -> str:
        return self.seller if self.buyer == trader_id else self.buyer

    def side_of(self, trader_id: str) -> Side:
        """Side that `trader_id` traded on. Assumes the trader is in this trade."""
        return Side.BUY if self.buyer == trader_id else Side.SELL
