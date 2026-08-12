"""Limit order book with price-time (FIFO) priority.

Layout::

        ASKS   100.04  25          <- worst ask
               100.03  18
               100.02  10          <- best ask
        ----------------------
        BIDS    99.99  12          <- best bid
                99.98  22
                99.97  31          <- worst bid

Each price level is a `deque` of resting orders in arrival order, so the order that arrived
first at a price is the order that fills first at that price. Because resting orders are real
objects in a queue, a strategy quote sitting behind 500 shares only fills after those 500
shares trade: queue position is modelled implicitly rather than assumed away.

Best prices come from a heap per side with lazy deletion. Cancellation is O(1): the order is
dropped from the live-order table and the matching loop discards queue entries that are no
longer live. `bid_size` / `ask_size` hold the resting quantity per price level and, because
empty levels are deleted, double as the set of live price levels.
"""

from __future__ import annotations

from collections import deque
from heapq import heappop, heappush

from .order import Order, Side


class OrderBook:
    __slots__ = (
        "bids",
        "asks",
        "bid_size",
        "ask_size",
        "orders",
        "_bid_heap",
        "_ask_heap",
        "_bid_in_heap",
        "_ask_in_heap",
    )

    def __init__(self) -> None:
        self.bids: dict[int, deque[Order]] = {}
        self.asks: dict[int, deque[Order]] = {}
        self.bid_size: dict[int, int] = {}
        self.ask_size: dict[int, int] = {}
        self.orders: dict[int, Order] = {}
        self._bid_heap: list[int] = []  # negated prices -> max-heap
        self._ask_heap: list[int] = []
        self._bid_in_heap: set[int] = set()
        self._ask_in_heap: set[int] = set()

    # ------------------------------------------------------------------ writes

    def add(self, order: Order) -> None:
        """Rest a limit order at the back of its price level's queue."""
        price = order.price_ticks
        if order.side == Side.BUY:
            level = self.bids.get(price)
            if level is None:
                self.bids[price] = level = deque()
                self.bid_size[price] = 0
                if price not in self._bid_in_heap:
                    heappush(self._bid_heap, -price)
                    self._bid_in_heap.add(price)
            level.append(order)
            self.bid_size[price] += order.remaining_quantity
        else:
            level = self.asks.get(price)
            if level is None:
                self.asks[price] = level = deque()
                self.ask_size[price] = 0
                if price not in self._ask_in_heap:
                    heappush(self._ask_heap, price)
                    self._ask_in_heap.add(price)
            level.append(order)
            self.ask_size[price] += order.remaining_quantity
        self.orders[order.order_id] = order

    def cancel(self, order_id: int) -> Order | None:
        """Remove a resting order. Returns the order, or None if it is already gone."""
        order = self.orders.pop(order_id, None)
        if order is None:
            return None
        self._reduce_level(order.side, order.price_ticks, order.remaining_quantity)
        return order

    def _reduce_level(self, side: Side, price: int, quantity: int) -> None:
        sizes = self.bid_size if side == Side.BUY else self.ask_size
        remaining = sizes[price] - quantity
        if remaining > 0:
            sizes[price] = remaining
        else:
            del sizes[price]
            del (self.bids if side == Side.BUY else self.asks)[price]

    # ------------------------------------------------------------------- reads

    def best_bid(self) -> int | None:
        heap, live = self._bid_heap, self.bid_size
        while heap:
            price = -heap[0]
            if price in live:
                return price
            heappop(heap)
            self._bid_in_heap.discard(price)
        return None

    def best_ask(self) -> int | None:
        heap, live = self._ask_heap, self.ask_size
        while heap:
            price = heap[0]
            if price in live:
                return price
            heappop(heap)
            self._ask_in_heap.discard(price)
        return None

    def mid_ticks(self) -> float | None:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return 0.5 * (bid + ask)

    def spread_ticks(self) -> int | None:
        bid, ask = self.best_bid(), self.best_ask()
        if bid is None or ask is None:
            return None
        return ask - bid

    def depth(self, side: Side, levels: int) -> list[tuple[int, int]]:
        """Top `levels` price levels on `side` as (price_ticks, quantity), best first."""
        sizes = self.bid_size if side == Side.BUY else self.ask_size
        prices = sorted(sizes, reverse=side == Side.BUY)[:levels]
        return [(price, sizes[price]) for price in prices]

    def quantity_at(self, side: Side, price: int) -> int:
        sizes = self.bid_size if side == Side.BUY else self.ask_size
        return sizes.get(price, 0)

    def queue_ahead_of(self, order_id: int) -> int:
        """Resting quantity that must trade before `order_id` fills at its price level."""
        order = self.orders.get(order_id)
        if order is None:
            return 0
        levels = self.bids if order.side == Side.BUY else self.asks
        ahead = 0
        for resting in levels[order.price_ticks]:
            if resting.order_id == order_id:
                break
            if resting.order_id in self.orders:
                ahead += resting.remaining_quantity
        return ahead

    def __len__(self) -> int:
        return len(self.orders)
