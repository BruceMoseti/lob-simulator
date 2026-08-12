import pytest

from lobsim.order import Side
from lobsim.portfolio import Portfolio


@pytest.fixture
def portfolio():
    return Portfolio(100_000.0)


def test_buy_moves_cash_and_inventory(portfolio):
    portfolio.on_fill(Side.BUY, 100.0, 10)
    assert portfolio.inventory == 10
    assert portfolio.cash == pytest.approx(99_000.0)
    assert portfolio.realized_pnl == 0.0


def test_round_trip_captures_exactly_the_spread(portfolio):
    portfolio.on_fill(Side.BUY, 99.99, 10)
    portfolio.on_fill(Side.SELL, 100.01, 10)
    assert portfolio.inventory == 0
    assert portfolio.realized_pnl == pytest.approx(0.20)
    assert portfolio.total_pnl(100.0) == pytest.approx(0.20)
    assert portfolio.cash == pytest.approx(100_000.20)


def test_short_round_trip_is_symmetric(portfolio):
    portfolio.on_fill(Side.SELL, 100.01, 10)
    portfolio.on_fill(Side.BUY, 99.99, 10)
    assert portfolio.inventory == 0
    assert portfolio.realized_pnl == pytest.approx(0.20)


def test_average_cost_over_several_buys(portfolio):
    portfolio.on_fill(Side.BUY, 100.00, 10)
    portfolio.on_fill(Side.BUY, 100.10, 10)
    assert portfolio.average_cost == pytest.approx(100.05)
    portfolio.on_fill(Side.SELL, 100.15, 10)
    assert portfolio.realized_pnl == pytest.approx(1.0)
    assert portfolio.inventory == 10


def test_position_flip_realises_only_the_closed_part(portfolio):
    portfolio.on_fill(Side.BUY, 100.00, 10)
    portfolio.on_fill(Side.SELL, 100.05, 25)
    assert portfolio.inventory == -15
    assert portfolio.realized_pnl == pytest.approx(0.50)
    assert portfolio.average_cost == pytest.approx(100.05)


def test_unrealised_pnl_marks_inventory_to_the_market(portfolio):
    portfolio.on_fill(Side.BUY, 100.00, 10)
    assert portfolio.unrealized_pnl(100.05) == pytest.approx(0.50)
    assert portfolio.total_pnl(100.05) == pytest.approx(0.50)


def test_realised_plus_unrealised_equals_total_pnl(portfolio):
    fills = [(Side.BUY, 99.98, 7), (Side.SELL, 100.03, 12), (Side.BUY, 99.95, 3)]
    for side, price, quantity in fills:
        portfolio.on_fill(side, price, quantity)
    mark = 100.01
    total = portfolio.realized_pnl + portfolio.unrealized_pnl(mark)
    assert total == pytest.approx(portfolio.total_pnl(mark))


def test_short_inventory_loses_when_the_price_rises(portfolio):
    portfolio.on_fill(Side.SELL, 100.00, 10)
    assert portfolio.unrealized_pnl(100.10) == pytest.approx(-1.0)


def test_fees_and_rebates_flow_into_cash_and_realised_pnl(portfolio):
    portfolio.on_fill(Side.BUY, 100.00, 10, cash_adjustment=0.02)
    assert portfolio.cash == pytest.approx(99_000.02)
    assert portfolio.realized_pnl == pytest.approx(0.02)


def test_volume_counts_both_directions(portfolio):
    portfolio.on_fill(Side.BUY, 100.0, 10)
    portfolio.on_fill(Side.SELL, 100.0, 4)
    assert portfolio.volume == 14
