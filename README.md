# Discrete Event Limit Order Book Simulator and Market Making Backtester

[![tests](https://github.com/BruceMoseti/lob-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/BruceMoseti/lob-simulator/actions/workflows/tests.yml)
[![python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A limit order book with a real matching engine, a stochastic market driven by Poisson order
arrivals, three market making strategies, and a Monte Carlo framework that evaluates them
statistically across 27 market regimes.

**Research question.** Under what combinations of quoted spread width, volatility and order flow
imbalance does a simple market making strategy remain profitable, and what does inventory aware
quoting change?

Everything below is measured. Every number in this README comes from a CSV in
[`results/tables/`](results/tables) produced by a script in [`experiments/`](experiments), and
`make all` reproduces all of it from scratch.

---

## Headline results

**32,400 simulations** — 3 quoted spreads x 3 volatility regimes x 3 order flow imbalance regimes
= 27 scenarios, 400 independent seeds each, for 3 strategies (10,800 runs per strategy),
195.6 million events, 138 seconds of wall clock on 8 cores.

| Strategy | Mean PnL | Median PnL | P(profit) | Sharpe (per horizon) | Mean max drawdown | Fill rate | Mean abs. inventory |
|---|---|---|---|---|---|---|---|
| Fixed spread | -$2.88 | -$1.53 | 38.0% | -0.86 | $21.04 | 20.4% | 26.4 |
| Inventory aware | +$0.44 | $0.00 | 43.3% | -0.19 | $11.20 | 15.5% | 6.9 |
| Volatility adaptive | +$38.04 | +$1.64 | 62.6% | +1.60 | $6.78 | 11.1% | 8.4 |

1. **A naive market maker loses money.** Quoting one tick either side of the mid and doing nothing
   else lost money in 62% of runs, with a mean of -$2.88 on $100,000 of capital over a two minute
   horizon. It earns the spread on every round trip and still loses, which is the entire point of
   the exercise.
2. **Inventory control is a risk tool, not a profit tool.** Skewing quotes by
   $r_t = S_t - \gamma q_t$ cut mean absolute inventory by **73.9%** and mean maximum drawdown by
   **46.8%** (both paired against the fixed spread quoter on identical seeds, t = -160 and -66),
   while moving mean PnL by only +$3.33. It buys a large reduction in tail risk for very little
   return.
3. **Widening quotes helped on average, but not for free.** Mean PnL rose monotonically from
   -$20.24 (1 tick) to -$2.63 (2 ticks) to +$14.22 (4 ticks), while the fill rate collapsed from
   35.9% to 8.4%. The wide quoter makes money on a quarter of the volume.
4. **Directional flow is what fills the inventory.** Under sell heavy flow the naive maker ended
   long +36.4 shares on average and under buy heavy flow short -36.6, and both cost it about $22
   of PnL relative to balanced flow. Inventory aware quoting cut that accumulation to ±7.3 shares.
5. **A one tick quote does not cover adverse selection.** At the tight spread the naive maker
   quoted an average edge of 1.18 cents per share and gave back 1.38 cents of it within one second
   of the fill. At four ticks the edge rises to 3.48 cents while the amount given back *falls* to
   0.76 cents. Realised PnL per share is worse than the one second markout in every case, because
   the rest of the loss accrues over the minutes it takes to unwind the position the fill created.
6. **Optimizing the simulator cut runtime by 47.4% and peak memory by 91%**, with bit-for-bit
   identical results on identical seeds (`tests/test_equivalence.py`).

![Volatility x spread heatmaps](results/figures/07_heatmaps.png)

---

## Architecture

```
market configuration
        |
Poisson event generator  ---- limit buys / limit sells / market buys / market sells / cancels
        |
limit order book (price-time priority)
        |
matching engine  ---- partial fills, crossing limit orders, cancellations
        |
market making strategy  ---- quotes, inventory limits
        |
cash + inventory accounting
        |
PnL, Sharpe, drawdown, fill rate, adverse selection
        |
Monte Carlo over 27 regimes x 400 seeds x 3 strategies
        |
distributions, paired tests, factor regression
```

| Module | Responsibility |
|---|---|
| [`src/lobsim/order.py`](src/lobsim/order.py) | `Order` and `Trade` records; prices are integer ticks |
| [`src/lobsim/order_book.py`](src/lobsim/order_book.py) | Two sided book, FIFO queue per price level, O(1) cancel |
| [`src/lobsim/matching_engine.py`](src/lobsim/matching_engine.py) | Continuous double auction, partial fills, crossing limits |
| [`src/lobsim/events.py`](src/lobsim/events.py) | Discrete event records |
| [`src/lobsim/order_flow.py`](src/lobsim/order_flow.py) | Superposed Poisson arrivals, imbalance, sizes, price offsets |
| [`src/lobsim/rng.py`](src/lobsim/rng.py) | Per-stream random draws, batched and reference variants |
| [`src/lobsim/simulator.py`](src/lobsim/simulator.py) | The event loop, snapshot recorders, run summary |
| [`src/lobsim/portfolio.py`](src/lobsim/portfolio.py) | Cash, inventory, realised and unrealised PnL |
| [`src/lobsim/metrics.py`](src/lobsim/metrics.py) | Sharpe, drawdown, distribution summaries |
| [`src/lobsim/strategies/`](src/lobsim/strategies) | The three quoting rules |
| [`src/lobsim/config.py`](src/lobsim/config.py) | Every parameter, and the 27 scenario definitions |
| [`src/lobsim/experiment.py`](src/lobsim/experiment.py) | The Monte Carlo grid and its parallel runner |

The package lives under `src/lobsim/` rather than a bare `src/` so it can be installed and
imported as a normal package; the module names are otherwise as laid out above.

---

## Order book mechanics

```
ASKS   100.04   25
       100.03   18
       100.02   10   <- best ask
------------------------
        99.99   12   <- best bid
        99.98   22
        99.97   31
BIDS
```

Prices are stored as integer tick counts, never as floats, so price equality is exact and price
levels are safe dictionary keys. Each level is a `deque` of resting orders in arrival order:
price priority across levels, FIFO time priority within one. Best prices come from a heap per
side with lazy deletion, and cancellation is O(1) — the order is dropped from the live-order
table and the matching loop discards queue entries that are no longer live.

Because resting orders are real objects in a queue rather than an aggregate quantity, **queue
position is modelled implicitly**: a strategy quote sitting behind 500 shares only fills once
those 500 shares have traded.

The engine implements market buys and sells, limit buys and sells, partial fills on both sides of
a trade, multi-level sweeps, crossing limit orders, cancellations, and the empty book case. Trades
print at the resting order's price, so the aggressor receives price improvement. Unfilled market
order remainders are discarded rather than converted into resting orders.

Worked example, from [`tests/test_matching.py`](tests/test_matching.py): with 5 shares offered at
100.01 and 10 at 100.02, a market buy for 8 executes 5 @ 100.01 and 3 @ 100.02, leaving 7 at
100.02.

---

## Stochastic market model

### Poisson arrivals

Limit buys, limit sells, market buys, market sells and cancellations arrive as five independent
Poisson processes. Their superposition is Poisson with rate $\Lambda = \sum_i \lambda_i$, and each
arrival belongs to process $i$ with probability $\lambda_i / \Lambda$, so one exponential draw
gives the time to the next event and one uniform draw gives its type:

$$\Delta t \sim \mathrm{Exponential}(\Lambda), \qquad \mathbb{E}[\Delta t] = \frac{1}{\Lambda},
\qquad \mathbb{P}(\mathrm{type} = i) = \frac{\lambda_i}{\Lambda}.$$

Baseline intensities are 15/s for limit buys and limit sells, 5/s for market buys and market
sells, and 8/s for cancellations, giving $\Lambda = 48$ events per second and about 5,760 events
per two minute run.

### Order flow imbalance

Imbalance scales the two directions symmetrically,
$\lambda_B = \lambda(1+I)$ and $\lambda_S = \lambda(1-I)$, so

$$I = \frac{\lambda_B - \lambda_S}{\lambda_B + \lambda_S}$$

holds by construction and $I = \pm 0.30$ means a 65/35 split of directional arrivals.

### Efficient price

The latent fair value has two parts, a diffusion and the permanent impact of market order volume:

$$S_{t+\Delta t} = S_t + \sigma \sqrt{\Delta t} Z + \kappa \sum q \cdot \mathrm{sign(aggressor)},
\qquad Z \sim N(0,1).$$

The impact term is not decoration. Without it, order flow carries no information, a resting quote
can never be adversely selected, and market making becomes close to riskless — which is not a
market worth studying. Impact applies to market orders only: a limit order that crosses a stale
book is chasing a move that already happened, and letting it push fair value further would feed a
sweep back into the price that caused it.

$\kappa$ is the one free parameter of the market model, and
[`experiments/impact_sweep.py`](experiments/impact_sweep.py) reports what the results look like
across five values of it rather than hiding the choice. The default, $\kappa = 0.001$ per share,
is set so that a passive fill gives back a meaningful fraction of the edge it quoted within one
second and so that flow accounts for about 30% of the efficient price variance at medium
volatility.

### Volatility regimes

Volatility is not only a property of the price. When the market speeds up, participants also lift
and hit more, cancel faster and post passively less, so each regime scales the intensities too.

| Regime | $\sigma$ ($/\sqrt{s}$) | Market order rates | Cancel rate | Limit order rates |
|---|---|---|---|---|
| Low | 0.005 | x0.70 | x0.70 | x1.15 |
| Medium | 0.020 | x1.00 | x1.00 | x1.00 |
| High | 0.060 | x1.60 | x1.80 | x0.85 |

The consequence matters for reading the results: in the high volatility regime cancellations
outpace passive arrivals, the book thins out and the **quoted spread widens on its own**, from
1.3 ticks in the calm regime to 3.4 ticks in the fast one.

### Baseline assumptions

| Parameter | Value |
|---|---|
| Initial mid price | $100.00 |
| Tick size | $0.01 |
| Initial best bid / ask | $99.99 / $100.01 |
| Starting cash | $100,000 |
| Order sizes | 1, 2, 5, 10 shares with p = 0.40, 0.30, 0.20, 0.10 |
| Limit order price offsets | 1-4 ticks from the efficient price, p = 0.50, 0.25, 0.15, 0.10 |
| Initial depth | 10, 20, 30, 40, 50 shares at the first five levels each side |
| Horizon | 120 s of simulated trading |
| Strategy quote size | 5 shares |
| Inventory limit | ±50 shares (a resting 5 share quote can carry it to 54) |

---

## Strategies

Each strategy adds exactly one mechanism to the previous one, so any difference between two of
them is attributable to that mechanism. All three see only what an exchange feed would show them —
the touch, the mid, the clock and their own inventory — never the latent efficient price, which is
precisely why they can be picked off. Quotes are clamped to stay passive, so the strategy always
provides liquidity and never pays the spread.

**Fixed spread.** Quote symmetrically around the mid at a fixed half spread $h$; stop quoting a
side at the inventory limit. The control.

**Inventory aware.** Quote around a reservation price $r_t = S_t - \gamma q_t$, so a long position
pulls both quotes down: less attractive to buy more, more attractive to sell. $\gamma$ shifts the
quotes one tick per 25 shares held.

**Volatility adaptive.** Inventory aware, plus a half spread that widens with the volatility the
strategy estimates from the mid it observes — an exponentially weighted average of
$(\Delta m)^2 / \Delta t$ sampled every half second — floored at the scenario's half spread and
capped at 6 ticks.

One detail worth stating because getting it wrong silently biased an early version of this
project: quotes are placed at $\lfloor c - h \rfloor$ and $\lceil c + h \rceil$ around the centre
$c$. Rounding the centre to a tick first puts the bid at the touch and leaves the ask a tick
behind it whenever the market spread is one tick, and the maker then buys far more often than it
sells for no reason other than rounding.

---

## Monte Carlo design

| Factor | Levels |
|---|---|
| Quoted half spread | 1, 2, 4 ticks |
| Volatility | low, medium, high |
| Order flow imbalance | -0.30, 0.00, +0.30 |
| Strategies | fixed spread, inventory aware, volatility adaptive |
| Seeds per cell | 400 |

$3 \times 3 \times 3 = 27$ scenarios, $27 \times 400 = 10{,}800$ runs per strategy, 32,400 in
total. Seeds are **common random numbers**: seed $i$ is the same seed in every scenario and for
every strategy. Within a scenario the 400 runs are independent, so scenario level statistics are
unaffected, but comparisons between strategies are paired, which removes most of the sampling
noise from exactly the differences being tested.

Every run is fully determined by `(spread, volatility, imbalance, strategy, seed)` and those five
fields are stored with every row of
[`results/tables/monte_carlo_results.csv`](results/tables/monte_carlo_results.csv).

---

## Performance metrics

**PnL** — mark to market at the end of the horizon,
$PnL_T = Cash_T + q_T S_T - Cash_0$, split into realised (closed trades, average cost) and
unrealised (inventory marked at the efficient price).

**Sharpe ratio** — on the sampled equity path with $r_t = \Delta E_t / E_0$,

$$Sharpe = \frac{\bar r}{s_r}\sqrt{N}.$$

This is a **per horizon** Sharpe: the Sharpe of one two minute simulation. Annualising would mean
assuming the horizon is representative of a whole trading day, which it is not, so this code
never multiplies by $\sqrt{252}$.

**Maximum drawdown** — with $M_t = \max_{u \le t} E_u$ and $D_t = (E_t - M_t)/M_t$, reported as
$-\min_t D_t$ and in dollars.

**Fill rate** — the fraction of submitted quotes that received at least one fill before being
cancelled or replaced.

**Adverse selection** — for each fill, compare the fill price against the efficient price one
second later. The signed markout decomposes as

$$\mathrm{markout} = \mathrm{edge\ quoted} - \mathrm{adverse\ selection},$$

where the edge is the distance from the mid at which the fill happened and the adverse selection
is how much of it the next second took back. Reporting raw markouts alone would confuse a maker
that quotes further out with one that is selected against less. Fills within one second of the end
of a run never mature and are excluded.

---

## Results

### Spread width

![Parameter sensitivity](results/figures/06_sensitivity.png)

| Quoted half spread | Mean PnL | P(profit) | Fill rate | Realised $/share |
|---|---|---|---|---|
| 1 tick | -$20.24 | 20.4% | 35.9% | -$0.0215 |
| 2 ticks | -$2.63 | 42.5% | 16.9% | -$0.0106 |
| 4 ticks | +$14.22 | 51.2% | 8.4% | +$0.0101 |

*(fixed spread quoter, pooled over all volatility and imbalance regimes)*

Does widening the spread always increase profitability? In this model, on average, yes — but the
mechanism is the interesting part. Each doubling of the quoted spread roughly halves the fill
rate, so the wide quoter earns its higher PnL on a quarter of the volume, and the tight quoter is
not losing because it captures too little per fill but because it captures a *negative* amount per
share once inventory is accounted for. Quoting tighter is buying volume at a price.

### Volatility

| Volatility | Mean PnL | Median | Std | P(profit) | Mean max drawdown | Mean quoted spread |
|---|---|---|---|---|---|---|
| Low | -$5.76 | -$0.10 | $10.39 | 28.7% | $6.92 | 1.32 ticks |
| Medium | -$19.95 | -$17.58 | $21.85 | 22.1% | $25.99 | 1.86 ticks |
| High | +$17.06 | +$14.14 | $43.58 | 63.4% | $30.20 | 3.44 ticks |

*(fixed spread quoter)*

Volatility does not have a monotone effect on PnL here, and the reason is the second order effect
built into the regimes: in the fast market the book thins and the quoted spread widens from 1.3 to
3.4 ticks, so a maker that keeps quoting gets paid much more per fill. What volatility does do
monotonically is widen the distribution — the standard deviation of PnL quadruples from the calm
to the fast regime, and the mean maximum drawdown quadruples with it.

The heatmap at the top of this README makes the interaction concrete. Widening helps inside every
volatility regime — mean PnL rises from tight to wide in all three rows — but the level shifts with
volatility, which puts the best cell of the grid and one of the worst in the same row. For the
fixed spread quoter the best cell is **high volatility with wide quotes** (+$55.33, profitable in
93.3% of runs), while **high volatility with tight quotes** loses -$19.43 (profitable in 26.2%),
almost as bad as the worst cell in the grid, medium volatility with tight quotes (-$27.80, 13.1%).
The tight quoter actually loses *less* per share in the fast regime than in the medium one
(-$0.0055 against -$0.0339) because the touch it quotes into is wider, but it trades 4.5 times the
volume, which brings the loss back. The mistake is not making markets in a fast market; it is
failing to widen in one.

### Order flow imbalance

![Imbalance and inventory](results/figures/08_imbalance_inventory.png)

| Flow regime | Mean final inventory | Mean abs. inventory | Mean PnL |
|---|---|---|---|
| Sell heavy | +36.4 | 30.1 | -$10.88 |
| Balanced | +0.4 | 19.2 | +$11.80 |
| Buy heavy | -36.6 | 30.0 | -$9.58 |

*(fixed spread quoter)*

Persistent one sided flow leaves the maker holding the other side of it: sustained selling makes
it long, sustained buying makes it short, and it ends up at three quarters of its inventory limit
on average with no view. Both imbalanced regimes cost about $22 of PnL relative to balanced flow.
Inventory aware quoting cut the accumulation from ±36 shares to ±7.3 and roughly halved the
penalty.

### Strategy comparison

![PnL distribution](results/figures/05_pnl_distribution.png)

Paired against the fixed spread quoter on all 10,800 matched (scenario, seed) pairs:

| Comparison | Metric | Fixed spread | Strategy | Change | t |
|---|---|---|---|---|---|
| Inventory aware | Final PnL | -$2.88 | +$0.44 | +$3.33 | 15.0 |
| Inventory aware | Sharpe | -0.86 | -0.19 | +0.67 | 40.2 |
| Inventory aware | Max drawdown | $21.04 | $11.20 | **-46.8%** | -66.1 |
| Inventory aware | Mean abs. inventory | 26.4 | 6.9 | **-73.9%** | -159.8 |
| Volatility adaptive | Final PnL | -$2.88 | +$38.04 | +$40.92 | 86.0 |
| Volatility adaptive | Sharpe | -0.86 | +1.60 | +2.46 | 100.9 |
| Volatility adaptive | Max drawdown | $21.04 | $6.78 | **-67.8%** | -98.4 |

Two cautions about the volatility adaptive row, because the mean flatters it badly. Its **mean PnL
is +$38.04 but its median is +$1.64**: the entire average comes from the high volatility regime,
where it widens to six ticks and earns +$116 on average while being flat everywhere else. And it
earns that as the only liquidity provider in a thin book — in a real market other makers would
undercut a six tick quote long before it collected that. The inventory aware result is the more
robust one, because it is a risk reduction that shows up in every regime rather than a return that
comes from one.

### Adverse selection

![Adverse selection](results/figures/09_adverse_selection.png)

Splitting the one second markout into the edge quoted and the part the market takes back gives the
break-even condition for quoting, in cents per share (fixed spread quoter):

| Quoted half spread | Edge quoted | Taken back within 1s | Markout | Realised $/share |
|---|---|---|---|---|
| 1 tick | $0.0118 | $0.0138 | **-$0.0020** | -$0.0215 |
| 2 ticks | $0.0215 | $0.0156 | +$0.0058 | -$0.0106 |
| 4 ticks | $0.0348 | $0.0076 | +$0.0272 | +$0.0101 |

The amount taken back sits in a narrow band of roughly 0.8 to 1.6 cents per share while the edge
scales with how far out the quote sits, so **the maker needs to quote about a tick and a quarter
from the mid before a fill is worth having** (the markout crosses zero at 1.26 ticks by linear
interpolation between the first two rows). A one tick quote is below that line, which is the direct
reason the tight regime is the one that loses.

Two further points. First, realised PnL per share is worse than the markout in every row: the one
second window catches the pick-off but not the cost of unwinding the position it created, and the
gap between the two columns is the inventory channel. That is why the strategy that manages
inventory — not the one that reprices fastest — is the one that halves the drawdown.

Second, a passive quote is adversely selected even when trades carry *no* information at all. With
price impact switched off entirely, the baseline maker still quotes a 1.20 cent edge and gives
back 1.17 cents of it, because fills are not random: the quote that gets hit is the one the price
came to. Permanent impact raises the amount given back to 1.53 cents at the calibrated coefficient
([`results/tables/impact_sweep.csv`](results/tables/impact_sweep.csv)). Adverse selection here is
mostly a selection effect and only partly an information effect.

### Factor regression

Fitting each strategy's PnL on the three experimental factors turns the sensitivity plots into
coefficients:

$$PnL_i = \beta_0 + \beta_1 Spread_i + \beta_2 Volatility_i + \beta_3 Imbalance_i +
\beta_4 (Spread \times Volatility)_i + \varepsilon_i$$

Regressors are standardised, so each coefficient is the change in PnL per one standard deviation
of that factor across the grid and the three are directly comparable. Standard errors are
heteroskedasticity robust (HC0), because the PnL variance differs by an order of magnitude across
volatility regimes.

| Term | Fixed spread | Inventory aware | Volatility adaptive |
|---|---|---|---|
| Spread | +13.78 (t = 57.3) | +12.95 (t = 97.5) | +0.39 (t = 2.0) |
| Volatility | +12.07 (t = 47.3) | +2.36 (t = 15.2) | +53.37 (t = 288.1) |
| Imbalance | +0.53 (t = 2.1) | -0.09 (t = -0.7) | +0.08 (t = 0.4) |
| Spread x volatility | +11.32 (t = 43.4) | +17.53 (t = 112.4) | +0.04 (t = 0.2) |
| $R^2$ | 0.44 | 0.73 | 0.88 |

The interaction term is as large as the main effects for the two static quoters: the value of
quoting wide is concentrated in the volatile regime. For the volatility adaptive quoter the spread
coefficient collapses to near zero, which is the mechanical confirmation that it is setting its
own spread and ignoring the one the scenario handed it.

Signed imbalance barely moves PnL, but it dominates inventory: regressing mean inventory on
standardised imbalance gives -23.98 shares (t = -144) for the fixed spread quoter against -5.46
(t = -110) for the inventory aware one. The same directional pressure leaves the inventory aware
quoter holding under a quarter of the position.

---

## Model validation

Before any trading result is trusted, the generator is checked against its own configuration by
[`experiments/validate_model.py`](experiments/validate_model.py) — **23 of 23 checks pass**:

![Model validation](results/figures/00_model_validation.png)

* mean interarrival time 0.02093 s against a configured 0.02083 s ($\Lambda = 48$/s), with the
  standard deviation equal to the mean as an exponential requires;
* the empirical interarrival CDF within 0.0025 of Exponential($\Lambda$), $p = 0.15$ (at 200,000
  draws a KS *p-value* rejects on differences far too small to matter, so the pass criterion is
  the effect size and the p-value is reported alongside);
* the event count over the sampled horizon within 0.5% of $\Lambda T$;
* every event type's share within 0.0007 of $\lambda_i / \Lambda$;
* order sizes and limit price offsets within 0.0012 of their configured probabilities;
* realised buy shares of 35.2% / 50.2% / 64.7% against the requested 35% / 50% / 65%;
* realised diffusion volatility within 1.3% of $\sigma$ in all three regimes, reported alongside how
  much variance the impact term adds (82% at low volatility, 30% at medium, 8% at high — flow
  dominates price formation when the diffusion is quiet).

On top of that, [`tests/`](tests) contains 103 tests, including deterministic matching cases (a
market buy for 8 against 5 @ 100.01 and 10 @ 100.02 must produce exactly 5 @ 100.01 and 3 @
100.02), a deterministic round trip through the real engine and portfolio that must capture
exactly $0.20 on 10 shares bought at 99.99 and sold at 100.01, and the equivalence tests described
below.

---

## Performance optimization

The first implementation drew one random number per call and recorded a dictionary per event with
the full book depth on both sides. Profiling with `cProfile` put the cost in exactly those two
places, so:

* **random numbers are drawn from NumPy in blocks of 4,096** and served one at a time. A stream is
  fixed to a single distribution at construction and the exponential and normal streams are unit
  scaled, which is what makes the batched stream produce a bit-for-bit identical sequence to the
  scalar one;
* **snapshots go on a fixed time grid into preallocated arrays** instead of a growing list of
  dictionaries, and no pandas object is touched inside the event loop.

Measured on an identical seeded workload of 180 simulations (1.09M events), reporting the best of
three trials per variant:

| Variant | Runtime | Events/s | Peak memory | Runtime reduction |
|---|---|---|---|---|
| Reference | 11.75 s | 92,876 | 8.79 MB | — |
| Batched RNG only | 10.86 s | 100,437 | 8.99 MB | 7.5% |
| Sampled recording only | 7.02 s | 155,502 | 0.58 MB | 40.3% |
| **Both** | **6.18 s** | **176,562** | **0.77 MB** | **47.4%** |

![Runtime](results/figures/10_runtime.png)

The ablation rows are the point: the honest answer to "what did you optimize" is that most of the
gain came from not recording the whole book on every event, and the batched random numbers
contributed a further 7.5 points on their own. Peak memory per simulation fell by 91%, which is
what makes 32,400 runs across 8 processes comfortable.

Best-of-three rather than a single timing, because a single trial is not stable enough to quote: on
this machine the headline reduction moved between 48% and 49% and the batched RNG ablation between
7.5% and 11.5% across single-trial runs. Interference only ever makes a timing worse, so the
minimum is the cleaner estimate of what the code costs, and `runtime_s_worst` in the CSV records
the spread.

**The optimizations are required to be numerically neutral.**
[`tests/test_equivalence.py`](tests/test_equivalence.py) runs the reference and optimized
simulators on identical seeds across nine scenario and strategy combinations and asserts the
summaries and the recorded paths are identical, and the benchmark refuses to report a timing if
any variant's results differ. A faster simulator that changes the economics is a different
simulator, not an optimization.

---

## Limitations

Every one of these is a reason a real market would behave differently, and several of them are
load bearing for the results above:

* **Poisson arrivals ignore clustering.** Real order flow is bursty and self exciting; a Hawkes
  process would reproduce the clustering and autocorrelation a Poisson process cannot.
* **Order flow does not react to the book.** Real participants respond to depth imbalance, to
  recent trades and to the spread itself.
* **Price impact is linear, permanent and instantaneous.** Real impact is concave in size, has a
  transient component that decays, and depends on available liquidity. Its coefficient is the one
  parameter of this model that was calibrated rather than assumed, and the sensitivity of the
  conclusions to it is reported in `results/tables/impact_sweep.csv`.
* **The efficient price is synthetic.** It is a diffusion plus flow impact, not a real price
  series, and nothing here is calibrated to a real instrument.
* **There is no competition.** One market maker quotes against uninformed flow; nobody undercuts
  it, which is why the volatility adaptive quoter can hold a six tick spread in a thin book and
  collect it.
* **There is no latency.** The strategy re-quotes instantly after every event. Real quotes get
  picked off in the microseconds between the signal and the cancel, so this flatters every
  strategy, and most of all the fastest-reacting one.
* **Fees are off by default.** A maker rebate exists in the configuration and the headline runs set
  it to zero, so all PnL is gross of exchange economics. At the tight spread the strategy's edge is
  well within the size of a typical fee schedule.
* **Order sizes come from a four point distribution.** Real size distributions are heavy tailed
  with round number clustering.
* **Volatility is constant within a run**, and real volatility clusters.
* **The horizon is two minutes**, so Sharpe ratios are per horizon and are not annualised anywhere.

---

## How to run

```bash
git clone <this repository>
cd lob-simulator
python -m pip install -e ".[dev]"

make test        # 103 tests, ~7 s
make all         # reproduce every table and figure in results/, ~8 min on 8 cores
```

Individual stages:

```bash
python experiments/validate_model.py     # 23 checks on the stochastic model
python experiments/baseline.py           # one representative run per strategy
python experiments/monte_carlo.py        # the 32,400 run grid  (--seeds N to shorten)
python experiments/impact_sweep.py       # calibration of the price impact coefficient
python experiments/benchmark.py --profile  # runtime ablation + cProfile report
python analysis/statistics.py            # summary tables, paired tests, regressions
python analysis/plots.py                 # all figures
```

The research write-up lives in
[`notebooks/research_analysis.ipynb`](notebooks/research_analysis.ipynb), which reads the CSVs and
never re-simulates anything.

### Repository layout

```
src/lobsim/        engine, market model, strategies, metrics
experiments/       scripts that produce results/tables/*.csv
analysis/          statistics and figures, computed from those CSVs
tests/             103 tests
results/tables/    every number quoted in this README
results/figures/   every figure
notebooks/         the research write-up
```

A note on the layout: there is no `experiments/parameter_sweep.py`, because the full factorial
sweep *is* `monte_carlo.py` and a second script that swept one factor at a time would be a subset
of it with a different name.
