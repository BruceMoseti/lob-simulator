"""Baseline market assumptions and the experiment regimes built on top of them.

Every number a simulation depends on lives here, so an experiment is "the baseline with these
fields replaced" rather than a pile of magic constants spread over the code base.

Baseline market
---------------

===========================  ==================
Initial mid price            $100.00
Tick size                    $0.01
Initial best bid / ask       $99.99 / $100.01
Initial spread               2 ticks
Starting cash                $100,000
Order sizes                  1, 2, 5, 10 shares (p = .40, .30, .20, .10)
Arrival model                independent Poisson processes
Limit buy / sell intensity   15 / sec each
Market buy / sell intensity  5 / sec each
Cancellation intensity       8 / sec
Priority                     price, then FIFO within a price
===========================  ==================

Time is measured in seconds of simulated trading. The horizon is short (2 minutes) because the
research question is about a market maker's fill and inventory dynamics, which live on the
timescale of individual events, not on the timescale of a trading day.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

TICKS_PER_DOLLAR = 100  # tick size 0.01


@dataclass(frozen=True, slots=True)
class MarketConfig:
    """The stochastic market: arrival intensities, price process, order placement."""

    tick_size: float = 0.01
    initial_price: float = 100.0
    horizon: float = 120.0

    limit_buy_rate: float = 15.0
    limit_sell_rate: float = 15.0
    market_buy_rate: float = 5.0
    market_sell_rate: float = 5.0
    cancel_rate: float = 8.0

    #: Order flow imbalance I = (lambda_B - lambda_S) / (lambda_B + lambda_S), in [-1, 1].
    imbalance: float = 0.0
    #: Diffusion volatility of the efficient price, in dollars per sqrt(second).
    volatility: float = 0.02
    #: Permanent price impact of market order volume, in dollars per share. Market orders move
    #: the efficient price in the direction of the aggressor, which is what makes taking flow
    #: informative and therefore what allows a resting quote to be adversely selected. See
    #: `experiments/impact_sweep.py` for the calibration of the default: at this value a passive
    #: fill in the medium volatility, one tick regime gives back slightly more than the edge it
    #: quoted within a second, and flow accounts for about 30% of the efficient price variance at
    #: medium volatility.
    impact_per_share: float = 0.001

    size_choices: tuple[int, ...] = (1, 2, 5, 10)
    size_probs: tuple[float, ...] = (0.40, 0.30, 0.20, 0.10)
    #: Probability that a new limit order is placed 1, 2, 3 or 4 ticks from the reference price.
    offset_probs: tuple[float, ...] = (0.50, 0.25, 0.15, 0.10)
    #: Resting quantity seeded at each of the first N levels on both sides at t = 0.
    initial_depth: tuple[int, ...] = (10, 20, 30, 40, 50)

    @property
    def initial_price_ticks(self) -> int:
        return round(self.initial_price / self.tick_size)


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    """The market maker's quoting parameters."""

    half_spread_ticks: int = 1
    quote_size: int = 5
    max_inventory: int = 50
    #: Inventory aversion for the inventory aware quoter: reservation price is skewed by
    #: `gamma_ticks * inventory` ticks. 0.04 shifts quotes one tick per 25 shares held.
    gamma_ticks: float = 0.04
    #: Volatility adaptive quoter: half spread in ticks ~= this coefficient times the estimated
    #: efficient price volatility in ticks per sqrt(second), clipped to [min, max].
    vol_coefficient: float = 1.0
    vol_halflife: float = 10.0  # seconds
    min_half_spread_ticks: int = 1
    max_half_spread_ticks: int = 6


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    market: MarketConfig = MarketConfig()
    strategy: StrategyConfig = StrategyConfig()
    initial_cash: float = 100_000.0
    #: Number of equally spaced points on the recorded equity / price path.
    snapshot_count: int = 240
    #: Horizon over which the post-fill markout and adverse selection are measured, in seconds.
    #: Fills later than this before the end of a run never mature and are excluded.
    adverse_selection_horizon: float = 1.0
    #: Per-share rebate earned for providing liquidity, or fee if negative. There is no taker
    #: fee because the strategy's quotes are clamped to stay passive: it never takes liquidity.
    maker_rebate: float = 0.0
    #: Draw random numbers in batches (optimized) rather than one per call (reference).
    batched_rng: bool = True
    #: Log every event with full book depth (reference) rather than sampling snapshots.
    record_every_event: bool = False


def reference_config(config: SimulationConfig) -> SimulationConfig:
    """The un-optimized implementation: per-event random draws and a full event log.

    This is the first implementation the simulator had, kept so that
    `experiments/benchmark.py` can measure the optimizations against something real and so that
    `tests/test_equivalence.py` can prove they changed nothing.
    """
    return replace(config, batched_rng=False, record_every_event=True)


# --------------------------------------------------------------------- regimes

@dataclass(frozen=True, slots=True)
class VolatilityRegime:
    """A volatility level and the order flow response to it.

    Volatility is not only a property of the efficient price: when the price moves faster,
    participants lift and hit more, they cancel resting quotes more aggressively, and they post
    passively less often. Changing sigma alone would understate what a market maker faces in a
    fast market.
    """

    volatility: float
    market_rate_multiplier: float
    cancel_rate_multiplier: float
    limit_rate_multiplier: float


VOLATILITY_REGIMES: dict[str, VolatilityRegime] = {
    "low": VolatilityRegime(0.005, 0.70, 0.70, 1.15),
    "medium": VolatilityRegime(0.020, 1.00, 1.00, 1.00),
    "high": VolatilityRegime(0.060, 1.60, 1.80, 0.85),
}

#: Order flow imbalance regimes. 0.30 corresponds to 65% buy / 35% sell arrivals.
IMBALANCE_REGIMES: dict[str, float] = {"sell_heavy": -0.30, "balanced": 0.0, "buy_heavy": 0.30}

#: Quoted half spread in ticks (the full quoted spread is twice this).
SPREAD_LEVELS: dict[str, int] = {"tight": 1, "medium": 2, "wide": 4}


def scenario_config(
    spread: str,
    volatility: str,
    imbalance: str,
    base: SimulationConfig | None = None,
) -> SimulationConfig:
    """Baseline configuration with one spread, volatility and imbalance regime applied."""
    base = base if base is not None else SimulationConfig()
    regime = VOLATILITY_REGIMES[volatility]
    market = replace(
        base.market,
        volatility=regime.volatility,
        limit_buy_rate=base.market.limit_buy_rate * regime.limit_rate_multiplier,
        limit_sell_rate=base.market.limit_sell_rate * regime.limit_rate_multiplier,
        market_buy_rate=base.market.market_buy_rate * regime.market_rate_multiplier,
        market_sell_rate=base.market.market_sell_rate * regime.market_rate_multiplier,
        cancel_rate=base.market.cancel_rate * regime.cancel_rate_multiplier,
        imbalance=IMBALANCE_REGIMES[imbalance],
    )
    strategy = replace(base.strategy, half_spread_ticks=SPREAD_LEVELS[spread])
    return replace(base, market=market, strategy=strategy)
