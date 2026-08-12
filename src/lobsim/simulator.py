"""Discrete event simulation loop.

::

    initialise book, strategy, streams
    draw the next arrival time
    while t < horizon:
        advance the clock to the event
        diffuse the efficient price over the elapsed time
        build and process the event (limit / market / cancel)
        book the strategy's fills
        let the strategy re-quote
        record a snapshot if one is due
        draw the next arrival time

The efficient price is diffused *before* the event is built, so an arriving limit order is
placed relative to the fair value at its own arrival time rather than the previous event's.

Two recorders share the loop. `SampledRecorder` writes a fixed number of snapshots into
preallocated arrays and is what Monte Carlo runs use. `FullRecorder` additionally appends a
dictionary with the full book depth on every event, which is the obvious first implementation
and is kept as the benchmark reference (`config.fast=False`). Both compute the summary from the
same sampled path, so the two modes return identical numbers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import sqrt

import numpy as np

from .config import SimulationConfig
from .events import EventType
from .matching_engine import MatchingEngine
from .metrics import max_drawdown, sharpe_ratio
from .order import MARKET_MAKER, NOISE_TRADER, Order, OrderType, Side
from .order_book import OrderBook
from .order_flow import PoissonOrderFlow
from .portfolio import Portfolio
from .rng import Streams
from .strategies.base import MarketState
from .strategies.market_maker import STRATEGIES

SNAPSHOT_FIELDS = (
    "time",
    "best_bid",
    "best_ask",
    "mid",
    "efficient_price",
    "inventory",
    "cash",
    "equity",
    "realized_pnl",
    "unrealized_pnl",
)


class SampledRecorder:
    """Snapshots on a fixed time grid, written into preallocated arrays."""

    __slots__ = ("grid", "index", "columns", "_next_time", "_count")

    def __init__(self, horizon: float, count: int) -> None:
        step = horizon / count
        self.grid = [step * (i + 1) for i in range(count)]
        self.columns = {name: np.empty(count) for name in SNAPSHOT_FIELDS}
        self.index = 0
        self._count = count
        self._next_time = self.grid[0]

    def record(self, now, book, portfolio, price, mid_ticks, tick_size) -> None:
        self._snapshot(now, book, portfolio, price, mid_ticks, tick_size)

    def finalize(self, now, book, portfolio, price, mid_ticks, tick_size) -> None:
        """Fill any grid points left between the last event and the horizon."""
        self._snapshot(now, book, portfolio, price, mid_ticks, tick_size)

    def _snapshot(self, now, book, portfolio, price, mid_ticks, tick_size) -> None:
        if now < self._next_time:
            return
        bid, ask = book.best_bid(), book.best_ask()
        columns = self.columns
        equity = portfolio.equity(price)
        while self.index < self._count and now >= self._next_time:
            i = self.index
            columns["time"][i] = self._next_time
            columns["best_bid"][i] = np.nan if bid is None else bid * tick_size
            columns["best_ask"][i] = np.nan if ask is None else ask * tick_size
            columns["mid"][i] = mid_ticks * tick_size
            columns["efficient_price"][i] = price
            columns["inventory"][i] = portfolio.inventory
            columns["cash"][i] = portfolio.cash
            columns["equity"][i] = equity
            columns["realized_pnl"][i] = portfolio.realized_pnl
            columns["unrealized_pnl"][i] = portfolio.unrealized_pnl(price)
            self.index = i + 1
            if self.index < self._count:
                self._next_time = self.grid[self.index]

    def path(self) -> dict[str, np.ndarray]:
        return {name: column[: self.index] for name, column in self.columns.items()}

    def events(self) -> list[dict] | None:
        return None


class FullRecorder(SampledRecorder):
    """Reference recorder: a dictionary per event, including the full visible book depth."""

    __slots__ = ("rows", "depth_levels")

    def __init__(self, horizon: float, count: int, depth_levels: int = 5) -> None:
        super().__init__(horizon, count)
        self.rows: list[dict] = []
        self.depth_levels = depth_levels

    def record(self, now, book, portfolio, price, mid_ticks, tick_size) -> None:
        self._snapshot(now, book, portfolio, price, mid_ticks, tick_size)
        bid, ask = book.best_bid(), book.best_ask()
        self.rows.append(
            {
                "time": now,
                "best_bid": None if bid is None else bid * tick_size,
                "best_ask": None if ask is None else ask * tick_size,
                "mid": mid_ticks * tick_size,
                "efficient_price": price,
                "inventory": portfolio.inventory,
                "cash": portfolio.cash,
                "equity": portfolio.equity(price),
                "realized_pnl": portfolio.realized_pnl,
                "unrealized_pnl": portfolio.unrealized_pnl(price),
                "bid_depth": book.depth(Side.BUY, self.depth_levels),
                "ask_depth": book.depth(Side.SELL, self.depth_levels),
            }
        )

    def events(self) -> list[dict] | None:
        return self.rows


@dataclass(slots=True)
class SimulationResult:
    summary: dict[str, float]
    path: dict[str, np.ndarray]
    event_log: list[dict] | None = None


def seed_initial_book(engine: MatchingEngine, config: SimulationConfig) -> list[int]:
    """Populate symmetric depth around the initial price. Returns the resting order ids."""
    market = config.market
    center = market.initial_price_ticks
    order_ids = []
    for offset, quantity in enumerate(market.initial_depth, start=1):
        for side, price in ((Side.BUY, center - offset), (Side.SELL, center + offset)):
            order = Order(engine.next_order_id(), side, price, quantity, 0.0, NOISE_TRADER)
            engine.submit(order)
            order_ids.append(order.order_id)
    return order_ids


def run_simulation(
    config: SimulationConfig,
    strategy_name: str,
    seed: int,
    keep_event_log: bool = False,
) -> SimulationResult:
    market = config.market
    tick = market.tick_size
    horizon = market.horizon
    volatility = market.volatility
    impact_per_share = market.impact_per_share
    quote_size = config.strategy.quote_size
    maker_rebate = config.maker_rebate
    adverse_horizon = config.adverse_selection_horizon

    book = OrderBook()
    engine = MatchingEngine(book)
    noise_ids = seed_initial_book(engine, config)
    streams = Streams.from_seed(seed, batched=config.batched_rng)
    flow = PoissonOrderFlow(market, streams)
    portfolio = Portfolio(config.initial_cash)
    strategy = STRATEGIES[strategy_name](config.strategy)
    recorder: SampledRecorder = (
        FullRecorder(horizon, config.snapshot_count)
        if config.record_every_event or keep_event_log
        else SampledRecorder(horizon, config.snapshot_count)
    )

    interarrival = streams.interarrival
    price_noise = streams.price_noise
    cancel_pick = streams.cancel_pick
    mean_interarrival = flow.mean_interarrival

    now = 0.0
    price = market.initial_price  # latent efficient price, dollars
    mid_ticks = float(market.initial_price_ticks)
    state = MarketState(0.0, None, None, mid_ticks, 0)

    bid_order: Order | None = None
    ask_order: Order | None = None
    bid_touched = False
    ask_touched = False
    quotes_submitted = 0
    quotes_filled = 0

    event_count = 0
    total_trades = 0
    total_volume = 0
    mm_trades = 0
    mm_buy_shares = 0
    mm_sell_shares = 0
    max_abs_inventory = 0
    pending_marks: deque[tuple[float, float, int, int, float]] = deque()
    adverse_sum = 0.0
    edge_sum = 0.0
    adverse_shares = 0

    while True:
        elapsed = mean_interarrival * interarrival.next()
        now += elapsed
        if now >= horizon:
            break
        price += volatility * sqrt(elapsed) * price_noise.next()
        reference_ticks = int(price / tick + 0.5)
        event = flow.build_event(now, reference_ticks)
        event_count += 1
        event_type = event.event_type

        # ---------------------------------------------------------- market event
        if event_type == EventType.CANCEL:
            while noise_ids:
                index = int(cancel_pick.next() * len(noise_ids))
                order_id = noise_ids[index]
                noise_ids[index] = noise_ids[-1]
                noise_ids.pop()
                if order_id in book.orders:
                    engine.cancel(order_id)
                    break
            trades = ()
            order_type = OrderType.CANCEL
        else:
            order_type = (
                OrderType.MARKET
                if event_type == EventType.MARKET_BUY or event_type == EventType.MARKET_SELL
                else OrderType.LIMIT
            )
            incoming = Order(
                engine.next_order_id(),
                event.side,
                event.price_ticks,
                event.quantity,
                now,
                NOISE_TRADER,
                order_type,
            )
            trades = engine.submit(incoming)
            if order_type == OrderType.LIMIT and incoming.remaining_quantity > 0:
                noise_ids.append(incoming.order_id)

        # ------------------------------------------------------- strategy fills
        executed_volume = 0
        for trade in trades:
            total_trades += 1
            total_volume += trade.quantity
            executed_volume += trade.quantity
            if trade.buyer == MARKET_MAKER:
                side = Side.BUY
                order_id = trade.buy_order_id
                mm_buy_shares += trade.quantity
            elif trade.seller == MARKET_MAKER:
                side = Side.SELL
                order_id = trade.sell_order_id
                mm_sell_shares += trade.quantity
            else:
                continue
            fill_price = trade.price_ticks * tick
            mm_trades += 1
            portfolio.on_fill(side, fill_price, trade.quantity, maker_rebate * trade.quantity)
            inventory = portfolio.inventory
            if inventory > max_abs_inventory:
                max_abs_inventory = inventory
            elif -inventory > max_abs_inventory:
                max_abs_inventory = -inventory
            pending_marks.append(
                (
                    now + adverse_horizon,
                    fill_price,
                    int(side),
                    trade.quantity,
                    abs(trade.price_ticks - mid_ticks) * tick,  # edge quoted, against the mid
                )
            )
            if bid_order is not None and order_id == bid_order.order_id:
                bid_touched = True
            elif ask_order is not None and order_id == ask_order.order_id:
                ask_touched = True

        # Market order volume moves the fair value permanently, in the direction of the
        # aggressor: this is the information content of a trade, and it is what allows a
        # resting quote to be adversely selected. Only market orders carry it. A limit order
        # that crosses a stale book is chasing a move that already happened, and letting it
        # push the fair value further would feed a sweep back into the price that caused it.
        if executed_volume and order_type == OrderType.MARKET:
            price += impact_per_share * event.side * executed_volume

        while pending_marks and pending_marks[0][0] <= now:
            _, fill_price, sign, quantity, edge = pending_marks.popleft()
            adverse_sum += sign * (price - fill_price) * quantity
            edge_sum += edge * quantity
            adverse_shares += quantity

        # ------------------------------------------------------------- re-quote
        best_bid = book.best_bid()
        best_ask = book.best_ask()
        if best_bid is not None and best_ask is not None:
            mid_ticks = 0.5 * (best_bid + best_ask)
        state.time = now
        state.best_bid = best_bid
        state.best_ask = best_ask
        state.mid_ticks = mid_ticks
        state.inventory = portfolio.inventory
        target_bid, target_ask = strategy.quotes(state)

        # The strategy provides liquidity: never let a quote cross the touch.
        if target_bid is not None and best_ask is not None and target_bid >= best_ask:
            target_bid = best_ask - 1
        if target_ask is not None and best_bid is not None and target_ask <= best_bid:
            target_ask = best_bid + 1

        if bid_order is not None and bid_order.order_id not in book.orders:
            quotes_filled += bid_touched
            bid_order, bid_touched = None, False
        if bid_order is not None and bid_order.price_ticks != target_bid:
            engine.cancel(bid_order.order_id)
            quotes_filled += bid_touched
            bid_order, bid_touched = None, False
        if bid_order is None and target_bid is not None:
            bid_order = Order(
                engine.next_order_id(), Side.BUY, target_bid, quote_size, now, MARKET_MAKER
            )
            engine.submit(bid_order)
            quotes_submitted += 1

        if ask_order is not None and ask_order.order_id not in book.orders:
            quotes_filled += ask_touched
            ask_order, ask_touched = None, False
        if ask_order is not None and ask_order.price_ticks != target_ask:
            engine.cancel(ask_order.order_id)
            quotes_filled += ask_touched
            ask_order, ask_touched = None, False
        if ask_order is None and target_ask is not None:
            ask_order = Order(
                engine.next_order_id(), Side.SELL, target_ask, quote_size, now, MARKET_MAKER
            )
            engine.submit(ask_order)
            quotes_submitted += 1

        recorder.record(now, book, portfolio, price, mid_ticks, tick)

    quotes_filled += bid_touched + ask_touched
    recorder.finalize(horizon, book, portfolio, price, mid_ticks, tick)
    path = recorder.path()
    summary = _summarize(
        config=config,
        strategy_name=strategy_name,
        seed=seed,
        path=path,
        price=price,
        portfolio=portfolio,
        event_count=event_count,
        total_trades=total_trades,
        total_volume=total_volume,
        mm_trades=mm_trades,
        mm_buy_shares=mm_buy_shares,
        mm_sell_shares=mm_sell_shares,
        max_abs_inventory=max_abs_inventory,
        quotes_submitted=quotes_submitted,
        quotes_filled=quotes_filled,
        adverse_sum=adverse_sum,
        edge_sum=edge_sum,
        adverse_shares=adverse_shares,
    )
    return SimulationResult(summary, path, recorder.events() if keep_event_log else None)


def _summarize(
    *,
    config,
    strategy_name,
    seed,
    path,
    price,
    portfolio,
    event_count,
    total_trades,
    total_volume,
    mm_trades,
    mm_buy_shares,
    mm_sell_shares,
    max_abs_inventory,
    quotes_submitted,
    quotes_filled,
    adverse_sum,
    edge_sum,
    adverse_shares,
) -> dict[str, float]:
    equity = path["equity"]
    inventory = path["inventory"]
    drawdown, drawdown_dollars = max_drawdown(equity)
    mm_volume = mm_buy_shares + mm_sell_shares
    # Time-averaged quoted spread, including the strategy's own quotes. It explains most of the
    # differences between regimes: what a maker earns per fill is set by the spread it can quote
    # into, and that widens on its own when cancellations outpace passive arrivals.
    spread_ticks = (path["best_ask"] - path["best_bid"]) / config.market.tick_size
    quoted_spread = float(np.nanmean(spread_ticks)) if spread_ticks.size else float("nan")
    return {
        "strategy": strategy_name,
        "seed": seed,
        "half_spread_ticks": config.strategy.half_spread_ticks,
        "volatility": config.market.volatility,
        "imbalance": config.market.imbalance,
        "final_pnl": portfolio.total_pnl(price),
        "realized_pnl": portfolio.realized_pnl,
        "unrealized_pnl": portfolio.unrealized_pnl(price),
        "sharpe": sharpe_ratio(equity, portfolio.initial_cash),
        "max_drawdown": drawdown,
        "max_drawdown_dollars": drawdown_dollars,
        "final_inventory": portfolio.inventory,
        "mean_inventory": float(inventory.mean()) if inventory.size else 0.0,
        "mean_abs_inventory": float(np.abs(inventory).mean()) if inventory.size else 0.0,
        "inventory_std": float(inventory.std(ddof=1)) if inventory.size > 1 else 0.0,
        "max_abs_inventory": max_abs_inventory,
        "quotes_submitted": quotes_submitted,
        "quotes_filled": quotes_filled,
        "fill_rate": quotes_filled / quotes_submitted if quotes_submitted else 0.0,
        "mm_trades": mm_trades,
        "mm_volume": mm_volume,
        "round_trip_shares": min(mm_buy_shares, mm_sell_shares),
        "realized_per_share": portfolio.realized_pnl / mm_volume if mm_volume else 0.0,
        # Decomposition of what a fill is worth, per share, over the second after it happens:
        #   markout = quoted edge - adverse selection
        # The edge is the distance from the mid at which the fill happened; the adverse cost is
        # how much of it the subsequent move took back. Comparing raw markouts across regimes
        # would confuse a maker that quotes further out with one that is selected against less.
        "markout_per_share": adverse_sum / adverse_shares if adverse_shares else 0.0,
        "quoted_edge_per_share": edge_sum / adverse_shares if adverse_shares else 0.0,
        "adverse_selection_per_share": (edge_sum - adverse_sum) / adverse_shares
        if adverse_shares
        else 0.0,
        "mean_quoted_spread_ticks": quoted_spread,
        "total_trades": total_trades,
        "total_volume": total_volume,
        "events": event_count,
    }
