from lobsim.order import MARKET_MAKER, Order, OrderType, Side, Trade


def test_remaining_quantity_defaults_to_quantity():
    order = Order(1, Side.BUY, 9999, 10, 0.0)
    assert order.remaining_quantity == 10
    assert order.filled_quantity == 0
    assert not order.is_filled


def test_partial_and_full_fill_bookkeeping():
    order = Order(1, Side.SELL, 10001, 10, 0.0)
    order.remaining_quantity -= 4
    assert order.filled_quantity == 4
    assert not order.is_filled
    order.remaining_quantity = 0
    assert order.is_filled


def test_side_is_signed_multiplier():
    assert int(Side.BUY) == 1
    assert int(Side.SELL) == -1


def test_order_type_defaults_to_limit():
    assert Order(1, Side.BUY, 9999, 1, 0.0).order_type is OrderType.LIMIT


def test_trade_identifies_the_traders_side():
    trade = Trade(1.0, 10000, 5, 7, 8, MARKET_MAKER, "NOISE", Side.SELL)
    assert trade.side_of(MARKET_MAKER) is Side.BUY
    assert trade.counterparty_of(MARKET_MAKER) == "NOISE"
