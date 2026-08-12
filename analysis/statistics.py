"""Statistical analysis of the Monte Carlo output.

Everything here reads `results/tables/monte_carlo_results.csv` (one row per simulation) and
writes tables back into `results/tables/`. Nothing recomputes a simulation, so the analysis can
be re-run in a second and can never disagree with the runs it describes.

Three kinds of statement are produced:

* **Distributions, not averages.** A mean PnL hides whether it came from a reliable edge or
  from a handful of lucky runs, so every summary carries the median, the dispersion and the
  5th / 95th percentiles, plus the probability of a profitable run.
* **Paired comparisons.** Strategies are run on identical seeds, so the difference between two
  strategies is measured seed by seed and tested with a paired t-test. That removes the
  scenario noise that dominates the raw distributions.
* **A factor regression.** Fitting PnL on spread, volatility, imbalance and a spread by
  volatility interaction turns "wider spreads seemed better in calm markets" into a coefficient
  with a standard error. Standard errors are heteroskedasticity robust (HC0), because the PnL
  variance differs by an order of magnitude across volatility regimes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from lobsim.config import IMBALANCE_REGIMES, SPREAD_LEVELS, VOLATILITY_REGIMES
from lobsim.metrics import distribution_summary
from lobsim.paths import TABLES

SCENARIO_KEYS = ["spread_regime", "volatility_regime", "imbalance_regime"]
SPREAD_ORDER = list(SPREAD_LEVELS)
VOLATILITY_ORDER = list(VOLATILITY_REGIMES)
IMBALANCE_ORDER = list(IMBALANCE_REGIMES)


def load_results(name: str = "monte_carlo_results.csv") -> pd.DataFrame:
    frame = pd.read_csv(TABLES / name)
    frame["spread_regime"] = pd.Categorical(frame["spread_regime"], SPREAD_ORDER, ordered=True)
    frame["volatility_regime"] = pd.Categorical(
        frame["volatility_regime"], VOLATILITY_ORDER, ordered=True
    )
    frame["imbalance_regime"] = pd.Categorical(
        frame["imbalance_regime"], IMBALANCE_ORDER, ordered=True
    )
    return frame


def _aggregate(group: pd.DataFrame) -> pd.Series:
    pnl = group["final_pnl"].to_numpy()
    return pd.Series(
        {
            "runs": len(group),
            "mean_pnl": pnl.mean(),
            "median_pnl": np.median(pnl),
            "std_pnl": pnl.std(ddof=1),
            "p5_pnl": np.percentile(pnl, 5),
            "p95_pnl": np.percentile(pnl, 95),
            "prob_profitable": (pnl > 0).mean(),
            "mean_sharpe": group["sharpe"].mean(),
            "median_sharpe": group["sharpe"].median(),
            "mean_max_drawdown": group["max_drawdown_dollars"].mean(),
            "p95_max_drawdown": np.percentile(group["max_drawdown_dollars"], 95),
            "mean_fill_rate": group["fill_rate"].mean(),
            "mean_volume": group["mm_volume"].mean(),
            "mean_abs_inventory": group["mean_abs_inventory"].mean(),
            "mean_final_inventory": group["final_inventory"].mean(),
            "max_abs_inventory": group["max_abs_inventory"].max(),
            "mean_adverse_selection": group["adverse_selection_per_share"].mean(),
            "mean_quoted_edge": group["quoted_edge_per_share"].mean(),
            "mean_markout": group["markout_per_share"].mean(),
            "realized_per_share": group["realized_per_share"].mean(),
            "mean_quoted_spread_ticks": group["mean_quoted_spread_ticks"].mean(),
        }
    )


def scenario_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per (strategy, scenario): 27 scenarios x the strategies run."""
    return (
        frame.groupby(["strategy"] + SCENARIO_KEYS, observed=True)
        .apply(_aggregate, include_groups=False)
        .reset_index()
    )


def strategy_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per strategy, pooled over every scenario."""
    rows = []
    for strategy, group in frame.groupby("strategy", observed=True):
        summary = _aggregate(group)
        pnl = group["final_pnl"].to_numpy()
        summary["tail_loss_p5_mean"] = pnl[pnl <= np.percentile(pnl, 5)].mean()
        summary["inventory_volatility"] = group["inventory_std"].mean()
        rows.append(pd.Series({"strategy": strategy, **summary}))
    return pd.DataFrame(rows).reset_index(drop=True)


def distribution_table(frame: pd.DataFrame, column: str = "final_pnl") -> pd.DataFrame:
    """Full distribution of `column` per strategy and volatility regime."""
    rows = []
    for (strategy, regime), group in frame.groupby(
        ["strategy", "volatility_regime"], observed=True
    ):
        summary = distribution_summary(group[column].to_numpy())
        rows.append(
            {
                "strategy": strategy,
                "volatility_regime": regime,
                "prob_positive": float((group[column] > 0).mean()),
                **summary,
            }
        )
    return pd.DataFrame(rows)


def sensitivity(frame: pd.DataFrame, factor: str) -> pd.DataFrame:
    """Aggregate over everything except one experimental factor."""
    return (
        frame.groupby(["strategy", factor], observed=True)
        .apply(_aggregate, include_groups=False)
        .reset_index()
    )


def paired_tests(frame: pd.DataFrame, baseline: str = "fixed_spread") -> pd.DataFrame:
    """Seed-by-seed comparison of each strategy against `baseline`.

    Common random numbers make every run of one strategy comparable to the run of another with
    the same scenario and seed, so the difference is a paired sample and the paired t-test is
    the right test. `n` is the number of matched pairs.
    """
    index = SCENARIO_KEYS + ["seed"]
    reference = frame[frame["strategy"] == baseline].set_index(index).sort_index()
    rows = []
    for strategy, group in frame.groupby("strategy", observed=True):
        if strategy == baseline:
            continue
        candidate = group.set_index(index).sort_index()
        common = reference.index.intersection(candidate.index)
        for metric in ("final_pnl", "sharpe", "max_drawdown_dollars", "mean_abs_inventory"):
            left = candidate.loc[common, metric].to_numpy()
            right = reference.loc[common, metric].to_numpy()
            mask = np.isfinite(left) & np.isfinite(right)
            difference = left[mask] - right[mask]
            test = stats.ttest_rel(left[mask], right[mask])
            rows.append(
                {
                    "strategy": strategy,
                    "baseline": baseline,
                    "metric": metric,
                    "n_pairs": int(mask.sum()),
                    "baseline_mean": right[mask].mean(),
                    "strategy_mean": left[mask].mean(),
                    "mean_difference": difference.mean(),
                    "relative_change": difference.mean() / abs(right[mask].mean())
                    if right[mask].mean() != 0
                    else np.nan,
                    "t_statistic": test.statistic,
                    "p_value": test.pvalue,
                }
            )
    return pd.DataFrame(rows)


def _ols(design: np.ndarray, response: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Least squares with HC0 (heteroskedasticity robust) standard errors."""
    coefficients, *_ = np.linalg.lstsq(design, response, rcond=None)
    residuals = response - design @ coefficients
    gram_inverse = np.linalg.inv(design.T @ design)
    meat = design.T @ (design * (residuals**2)[:, None])
    covariance = gram_inverse @ meat @ gram_inverse
    errors = np.sqrt(np.diag(covariance))
    t_statistics = coefficients / errors
    total = ((response - response.mean()) ** 2).sum()
    return pd.DataFrame(
        {
            "term": names,
            "coefficient": coefficients,
            "std_error": errors,
            "t_statistic": t_statistics,
            "p_value": 2 * stats.norm.sf(np.abs(t_statistics)),
            "r_squared": 1 - (residuals**2).sum() / total,
            "n": len(response),
        }
    )


def _standardize(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / values.std()


def factor_regression(frame: pd.DataFrame, response: str = "final_pnl") -> pd.DataFrame:
    """Regress a performance metric on the three experimental factors, per strategy.

    Regressors are standardised, so a coefficient reads as "the change in the response per one
    standard deviation of this factor across the experiment grid", and the coefficients of
    spread, volatility and imbalance are directly comparable to each other.
    """
    rows = []
    for strategy, group in frame.groupby("strategy", observed=True):
        group = group[np.isfinite(group[response])]
        spread = _standardize(group["half_spread_ticks"].to_numpy(float))
        volatility = _standardize(group["volatility"].to_numpy(float))
        imbalance = _standardize(group["imbalance"].to_numpy(float))
        design = np.column_stack(
            [np.ones(len(group)), spread, volatility, imbalance, spread * volatility]
        )
        names = ["intercept", "spread", "volatility", "imbalance", "spread x volatility"]
        table = _ols(design, group[response].to_numpy(float), names)
        table.insert(0, "response", response)
        table.insert(0, "strategy", strategy)
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def inventory_regression(frame: pd.DataFrame) -> pd.DataFrame:
    """Mean inventory on signed order flow imbalance: the inventory risk channel."""
    rows = []
    for strategy, group in frame.groupby("strategy", observed=True):
        imbalance = _standardize(group["imbalance"].to_numpy(float))
        volatility = _standardize(group["volatility"].to_numpy(float))
        design = np.column_stack([np.ones(len(group)), imbalance, volatility])
        table = _ols(
            design, group["mean_inventory"].to_numpy(float), ["intercept", "imbalance", "volatility"]
        )
        table.insert(0, "response", "mean_inventory")
        table.insert(0, "strategy", strategy)
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def heatmap(frame: pd.DataFrame, strategy: str, value: str) -> pd.DataFrame:
    """Volatility x spread grid of one aggregate, averaged over imbalance regimes."""
    summary = scenario_summary(frame[frame["strategy"] == strategy])
    return summary.pivot_table(
        index="volatility_regime", columns="spread_regime", values=value, observed=True
    ).reindex(index=VOLATILITY_ORDER, columns=SPREAD_ORDER)


def main() -> None:
    frame = load_results()
    outputs = {
        "scenario_summary.csv": scenario_summary(frame),
        "strategy_comparison.csv": strategy_comparison(frame),
        "pnl_distribution.csv": distribution_table(frame),
        "sensitivity_spread.csv": sensitivity(frame, "spread_regime"),
        "sensitivity_volatility.csv": sensitivity(frame, "volatility_regime"),
        "sensitivity_imbalance.csv": sensitivity(frame, "imbalance_regime"),
        "strategy_paired_tests.csv": paired_tests(frame),
        "pnl_regression.csv": pd.concat(
            [factor_regression(frame, "final_pnl"), factor_regression(frame, "sharpe")],
            ignore_index=True,
        ),
        "inventory_regression.csv": inventory_regression(frame),
    }
    for name, table in outputs.items():
        table.to_csv(TABLES / name, index=False)

    pd.set_option("display.width", 160, "display.max_columns", 40)
    print(f"{len(frame):,} simulations\n")
    print("--- strategy comparison (pooled over all 27 scenarios) ---")
    print(
        outputs["strategy_comparison.csv"][
            ["strategy", "mean_pnl", "median_pnl", "std_pnl", "p5_pnl", "prob_profitable",
             "mean_sharpe", "mean_max_drawdown", "mean_fill_rate", "mean_abs_inventory"]
        ].to_string(index=False, float_format=lambda value: f"{value:,.3f}")
    )
    print("\n--- paired tests against the fixed spread quoter ---")
    print(
        outputs["strategy_paired_tests.csv"].to_string(
            index=False, float_format=lambda value: f"{value:,.4f}"
        )
    )
    print("\n--- PnL regression on the experimental factors ---")
    print(
        outputs["pnl_regression.csv"].to_string(
            index=False, float_format=lambda value: f"{value:,.4f}"
        )
    )
    print(f"\nwrote {len(outputs)} tables to {TABLES}")


if __name__ == "__main__":
    main()
