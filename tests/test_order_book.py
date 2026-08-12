import pytest

from lobsim.order import Order, Side
from lobsim.order_book import OrderBook


def limit(order_id, side, price, qty, ts=0.0):
    return Order(order_id, side, price, qty, ts)


@pytest.fixture
def book():
    b = OrderBook()
    b.add(limit(1, Side.BUY, 9999, 12))
    b.add(limit(2, Side.BUY, 9998, 22))
    b.add(limit(3, Side.SELL, 10001, 10))
    b.add(limit(4, Side.SELL, 10002, 20))
    return b


def test_empty_book_has_no_prices():
    b = OrderBook()
    assert b.best_bid() is None
    assert b.best_ask() is None
    assert b.mid_ticks() is None
    assert b.spread_ticks() is None


def test_best_prices_and_mid(book):
    assert book.best_bid() == 9999
    assert book.best_ask() == 10001
    assert book.mid_ticks() == 10000.0
    assert book.spread_ticks() == 2


def test_level_aggregates_quantity(book):
    book.add(limit(5, Side.BUY, 9999, 8))
    assert book.quantity_at(Side.BUY, 9999) == 20


def test_depth_is_ordered_best_first(book):
    book.add(limit(5, Side.BUY, 9997, 31))
    assert book.depth(Side.BUY, 3) == [(9999, 12), (9998, 22), (9997, 31)]
    assert book.depth(Side.SELL, 2) == [(10001, 10), (10002, 20)]


def test_cancel_removes_quantity_and_empties_level(book):
    assert book.cancel(3).order_id == 3
    assert book.best_ask() == 10002
    assert book.quantity_at(Side.SELL, 10001) == 0
    assert len(book) == 3


def test_cancel_unknown_order_is_a_no_op(book):
    assert book.cancel(999) is None
    assert len(book) == 4


def test_cancel_keeps_other_orders_at_the_same_level(book):
    book.add(limit(5, Side.SELL, 10001, 7))
    book.cancel(3)
    assert book.quantity_at(Side.SELL, 10001) == 7
    assert book.best_ask() == 10001


def test_fifo_order_within_a_price_level(book):
    book.add(limit(5, Side.BUY, 9999, 8))
    queue = book.bids[9999]
    assert [o.order_id for o in queue] == [1, 5]


def test_queue_ahead_of_counts_only_earlier_live_orders(book):
    book.add(limit(5, Side.BUY, 9999, 8))
    book.add(limit(6, Side.BUY, 9999, 3))
    assert book.queue_ahead_of(6) == 20
    book.cancel(1)
    assert book.queue_ahead_of(6) == 8


def test_reusing_a_price_level_after_it_emptied(book):
    book.cancel(3)
    book.add(limit(5, Side.SELL, 10001, 4))
    assert book.best_ask() == 10001
    assert book.quantity_at(Side.SELL, 10001) == 4
