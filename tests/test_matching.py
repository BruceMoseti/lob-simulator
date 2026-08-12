"""Deterministic matching cases. If these are wrong, every later result is meaningless."""

import pytest

from lobsim.matching_engine import MatchingEngine, limit_order, market_order
from lobsim.order import MARKET_MAKER, Side


@pytest.fixture
def engine():
    return MatchingEngine()


def rest(engine, side, price, qty, trader="NOISE"):
    order = limit_order(engine, side, price, qty, trader_id=trader)
    engine.submit(order)
    return order


def test_market_buy_partially_consumes_one_level(engine):
    rest(engine, Side.SELL, 10001, 10)
    trades = engine.submit(market_order(engine, Side.BUY, 4))
    assert [(t.price_ticks, t.quantity) for t in trades] == [(10001, 4)]
    assert engine.book.quantity_at(Side.SELL, 10001) == 6


def test_market_buy_walks_multiple_levels(engine):
    rest(engine, Side.SELL, 10001, 5)
    rest(engine, Side.SELL, 10002, 10)
    trades = engine.submit(market_order(engine, Side.BUY, 8))
    assert [(t.price_ticks, t.quantity) for t in trades] == [(10001, 5), (10002, 3)]
    assert engine.book.best_ask() == 10002
    assert engine.book.quantity_at(Side.SELL, 10002) == 7


def test_market_sell_walks_the_bid_side_downward(engine):
    rest(engine, Side.BUY, 9999, 8)
    rest(engine, Side.BUY, 9998, 12)
    trades = engine.submit(market_order(engine, Side.SELL, 15))
    assert [(t.price_ticks, t.quantity) for t in trades] == [(9999, 8), (9998, 7)]
    assert engine.book.quantity_at(Side.BUY, 9998) == 5


def test_market_order_respects_time_priority_within_a_level(engine):
    first = rest(engine, Side.SELL, 10001, 5)
    second = rest(engine, Side.SELL, 10001, 4)
    trades = engine.submit(market_order(engine, Side.BUY, 6))
    assert [t.sell_order_id for t in trades] == [first.order_id, second.order_id]
    assert [t.quantity for t in trades] == [5, 1]


def test_unfilled_market_remainder_is_discarded(engine):
    rest(engine, Side.SELL, 10001, 3)
    trades = engine.submit(market_order(engine, Side.BUY, 10))
    assert sum(t.quantity for t in trades) == 3
    assert engine.book.best_bid() is None
    assert len(engine.book) == 0


def test_market_order_into_empty_book_does_nothing(engine):
    assert engine.submit(market_order(engine, Side.BUY, 10)) == []


def test_non_crossing_limit_orders_rest(engine):
    rest(engine, Side.SELL, 10001, 10)
    trades = engine.submit(limit_order(engine, Side.BUY, 9999, 5))
    assert trades == []
    assert engine.book.best_bid() == 9999
    assert engine.book.spread_ticks() == 2


def test_crossing_limit_buy_executes_then_rests_the_remainder(engine):
    rest(engine, Side.SELL, 10001, 4)
    rest(engine, Side.SELL, 10002, 3)
    trades = engine.submit(limit_order(engine, Side.BUY, 10002, 10))
    assert [(t.price_ticks, t.quantity) for t in trades] == [(10001, 4), (10002, 3)]
    assert engine.book.best_ask() is None
    assert engine.book.quantity_at(Side.BUY, 10002) == 3


def test_crossing_limit_stops_at_its_limit_price(engine):
    rest(engine, Side.SELL, 10001, 4)
    rest(engine, Side.SELL, 10003, 10)
    trades = engine.submit(limit_order(engine, Side.BUY, 10002, 10))
    assert [(t.price_ticks, t.quantity) for t in trades] == [(10001, 4)]
    assert engine.book.quantity_at(Side.BUY, 10002) == 6
    assert engine.book.best_ask() == 10003


def test_aggressor_receives_price_improvement(engine):
    rest(engine, Side.SELL, 10001, 5)
    trades = engine.submit(limit_order(engine, Side.BUY, 10005, 5))
    assert trades[0].price_ticks == 10001


def test_cancelled_order_does_not_fill(engine):
    stale = rest(engine, Side.SELL, 10001, 5)
    behind = rest(engine, Side.SELL, 10001, 5)
    engine.cancel(stale.order_id)
    trades = engine.submit(market_order(engine, Side.BUY, 5))
    assert [t.sell_order_id for t in trades] == [behind.order_id]


def test_trade_records_both_sides_and_the_aggressor(engine):
    maker = rest(engine, Side.BUY, 9999, 5, trader=MARKET_MAKER)
    taker = market_order(engine, Side.SELL, 5, timestamp=1.5)
    trade = engine.submit(taker)[0]
    assert trade.buyer == MARKET_MAKER
    assert trade.seller == "NOISE"
    assert trade.buy_order_id == maker.order_id
    assert trade.sell_order_id == taker.order_id
    assert trade.aggressor_side is Side.SELL
    assert trade.timestamp == 1.5


def test_book_conserves_quantity_across_a_sweep(engine):
    rest(engine, Side.SELL, 10001, 5)
    rest(engine, Side.SELL, 10002, 5)
    rest(engine, Side.SELL, 10003, 5)
    traded = sum(t.quantity for t in engine.submit(market_order(engine, Side.BUY, 12)))
    resting = sum(qty for _, qty in engine.book.depth(Side.SELL, 10))
    assert traded + resting == 15
