"""Cash and inventory accounting for the strategy.

Buying 10 shares at $100.00 and later selling them at $100.02 must produce exactly $0.20 of
realised PnL; `tests/test_portfolio.py` pins that and the sign conventions around short
inventory and position flips.

Realised PnL uses average cost: closing trades realise `(exit - average entry) * shares` with
the sign of the position being closed, and a trade that flips the position realises the closed
part and re-opens the remainder at the trade price. Splitting realised from unrealised matters
here, because a market maker can look profitable on captured spread while holding a losing
position.
"""

from __future__ import annotations

from .order import Side


class Portfolio:
    __slots__ = ("initial_cash", "cash", "inventory", "realized_pnl", "average_cost", "volume")

    def __init__(self, initial_cash: float) -> None:
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.inventory = 0
        self.realized_pnl = 0.0
        self.average_cost = 0.0
        self.volume = 0  # shares traded, both directions

    def on_fill(self, side: Side, price: float, quantity: int, cash_adjustment: float = 0.0) -> None:
        """Apply a fill. `cash_adjustment` carries fees (negative) and rebates (positive)."""
        signed = quantity if side == Side.BUY else -quantity
        self.cash += -signed * price + cash_adjustment
        self.realized_pnl += cash_adjustment
        self.volume += quantity

        position = self.inventory
        if position == 0 or (position > 0) == (signed > 0):
            self.average_cost = (self.average_cost * position + price * signed) / (position + signed)
        else:
            closed = min(abs(signed), abs(position))
            direction = 1.0 if position > 0 else -1.0
            self.realized_pnl += direction * closed * (price - self.average_cost)
            flipped = position + signed
            if flipped == 0:
                self.average_cost = 0.0
            elif (flipped > 0) != (position > 0):
                self.average_cost = price
        self.inventory = position + signed

    def equity(self, mark_price: float) -> float:
        return self.cash + self.inventory * mark_price

    def unrealized_pnl(self, mark_price: float) -> float:
        return self.inventory * (mark_price - self.average_cost)

    def total_pnl(self, mark_price: float) -> float:
        return self.equity(mark_price) - self.initial_cash
