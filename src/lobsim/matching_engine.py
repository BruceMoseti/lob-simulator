"""Matching engine: continuous double auction with price-time priority.

Rules implemented:

* A market order walks the opposite side of the book until it is filled or the book is empty.
  Any unfilled remainder is discarded (no conversion to a resting order).
* A limit order first matches against any crossing liquidity, then rests with its remainder.
* Trades print at the *resting* order's price, so the aggressor receives price improvement.
* Partial fills are the normal case, on both the aggressing and the resting side.
* Cancellation removes a resting order; the engine skips queue entries that are no longer live.

The engine mutates the book directly; the two are one subsystem split into two files for
readability, not an abstraction boundary.
"""

from __future__ import annotations

from .order import MARKET_MAKER, NOISE_TRADER, Order, OrderType, Side, Trade
from .order_book import OrderBook


class MatchingEngine:
    __slots__ = ("book", "_next_id")

    def __init__(self, book: OrderBook | None = None) -> None:
        self.book = book if book is not None else OrderBook()
        self._next_id = 0

    def next_order_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def submit(self, order: Order) -> list[Trade]:
        """Process an incoming order and return the trades it generated."""
        trades = self._match(order)
        if order.order_type == OrderType.LIMIT and order.remaining_quantity > 0:
            self.book.add(order)
        return trades

    def cancel(self, order_id: int) -> Order | None:
        return self.book.cancel(order_id)

    def _match(self, incoming: Order) -> list[Trade]:
        book = self.book
        aggressor_buys = incoming.side == Side.BUY
        if aggressor_buys:
            levels, sizes, best = book.asks, book.ask_size, book.best_ask
        else:
            levels, sizes, best = book.bids, book.bid_size, book.best_bid
        marketable = incoming.order_type == OrderType.MARKET
        limit_price = incoming.price_ticks
        live = book.orders
        timestamp = incoming.timestamp
        trades: list[Trade] = []

        while incoming.remaining_quantity > 0:
            price = best()
            if price is None:
                break
            if not marketable and (
                limit_price < price if aggressor_buys else limit_price > price
            ):
                break

            level = levels[price]
            while level and incoming.remaining_quantity > 0:
                resting = level[0]
                if resting.order_id not in live:  # cancelled earlier, drop it
                    level.popleft()
                    continue
                quantity = min(incoming.remaining_quantity, resting.remaining_quantity)
                resting.remaining_quantity -= quantity
                incoming.remaining_quantity -= quantity
                sizes[price] -= quantity
                if aggressor_buys:
                    trades.append(
                        Trade(
                            timestamp,
                            price,
                            quantity,
                            incoming.order_id,
                            resting.order_id,
                            incoming.trader_id,
                            resting.trader_id,
                            Side.BUY,
                        )
                    )
                else:
                    trades.append(
                        Trade(
                            timestamp,
                            price,
                            quantity,
                            resting.order_id,
                            incoming.order_id,
                            resting.trader_id,
                            incoming.trader_id,
                            Side.SELL,
                        )
                    )
                if resting.remaining_quantity == 0:
                    level.popleft()
                    del live[resting.order_id]

            if not level or sizes[price] <= 0:
                del sizes[price]
                del levels[price]

        return trades


def limit_order(
    engine: MatchingEngine,
    side: Side,
    price_ticks: int,
    quantity: int,
    timestamp: float = 0.0,
    trader_id: str = NOISE_TRADER,
) -> Order:
    """Build a limit order with an engine-issued id (does not submit it)."""
    return Order(
        engine.next_order_id(), side, price_ticks, quantity, timestamp, trader_id, OrderType.LIMIT
    )


def market_order(
    engine: MatchingEngine,
    side: Side,
    quantity: int,
    timestamp: float = 0.0,
    trader_id: str = NOISE_TRADER,
) -> Order:
    """Build a market order with an engine-issued id (does not submit it)."""
    return Order(engine.next_order_id(), side, 0, quantity, timestamp, trader_id, OrderType.MARKET)


__all__ = ["MatchingEngine", "limit_order", "market_order", "MARKET_MAKER", "NOISE_TRADER"]
