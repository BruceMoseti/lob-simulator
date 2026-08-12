"""Research figures.

Every figure is built from a committed CSV in `results/tables/`, never from a fresh simulation,
so a figure in the README always corresponds to the run that produced the tables next to it.

Usage::

    python analysis/plots.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lobsim.paths import FIGURES, TABLES, ensure_directories

STRATEGY_LABELS = {
    "fixed_spread": "Fixed spread",
    "inventory_aware": "Inventory aware",
    "vol_adaptive": "Volatility adaptive",
}
STRATEGY_COLORS = {
    "fixed_spread": "#1f77b4",
    "inventory_aware": "#d62728",
    "vol_adaptive": "#2ca02c",
}
REGIME_COLORS = {"low": "#4c9f70", "medium": "#e1a53d", "high": "#c0392b"}
SPREAD_ORDER = ["tight", "medium", "wide"]
VOLATILITY_ORDER = ["low", "medium", "high"]
IMBALANCE_ORDER = ["sell_heavy", "balanced", "buy_heavy"]
IMBALANCE_LABELS = {"sell_heavy": "Sell heavy", "balanced": "Balanced", "buy_heavy": "Buy heavy"}

STYLE = {
    "figure.dpi": 130,
    "savefig.dpi": 130,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
}


def save(figure, name: str) -> None:
    path = FIGURES / name
    figure.savefig(path)
    plt.close(figure)
    print(f"wrote {path}")


def figure_book_depth() -> None:
    depth = pd.read_csv(TABLES / "baseline_book_depth.csv")
    figure, axes = plt.subplots(figsize=(6.0, 3.4))
    for side, color in (("bid", "#2c7fb8"), ("ask", "#cb4b3f")):
        rows = depth[depth["side"] == side]
        axes.bar(rows["price"], rows["quantity"], width=0.008, color=color,
                 label=f"{side.capitalize()}s")
    axes.set_xlabel("Price ($)")
    axes.set_ylabel("Resting quantity (shares)")
    axes.set_title("Visible order book depth, mid-simulation")
    axes.legend()
    save(figure, "01_book_depth.png")


def figure_price_path() -> None:
    path = pd.read_csv(TABLES / "baseline_path_fixed_spread.csv")
    figure, axes = plt.subplots(figsize=(7.5, 3.6))
    axes.plot(path["time"], path["efficient_price"], color="#333333", lw=1.2,
              label="Efficient price $S_t$")
    axes.plot(path["time"], path["best_bid"], color="#2c7fb8", lw=0.8, label="Best bid")
    axes.plot(path["time"], path["best_ask"], color="#cb4b3f", lw=0.8, label="Best ask")
    axes.fill_between(path["time"], path["best_bid"], path["best_ask"], color="#999999", alpha=0.2)
    axes.set_xlabel("Simulation time (s)")
    axes.set_ylabel("Price ($)")
    axes.set_title("Latent efficient price and the quoted market")
    axes.legend(ncol=3)
    save(figure, "02_price_path.png")


def _baseline_paths() -> dict[str, pd.DataFrame]:
    return {
        strategy: pd.read_csv(TABLES / f"baseline_path_{strategy}.csv")
        for strategy in STRATEGY_LABELS
    }


def figure_pnl_curve() -> None:
    paths = _baseline_paths()
    figure, axes = plt.subplots(2, 1, figsize=(7.5, 5.2), sharex=True, layout="constrained",
                                gridspec_kw={"height_ratios": [2, 1]})
    for strategy, path in paths.items():
        pnl = path["realized_pnl"] + path["unrealized_pnl"]
        axes[0].plot(path["time"], pnl, color=STRATEGY_COLORS[strategy], lw=1.3,
                     label=STRATEGY_LABELS[strategy])
    axes[0].axhline(0.0, color="#666666", lw=0.8, ls="--")
    axes[0].set_ylabel("Mark to market PnL ($)")
    axes[0].set_title("Strategy PnL on one representative run (baseline scenario)")
    axes[0].legend(ncol=3)

    fixed = paths["fixed_spread"]
    axes[1].plot(fixed["time"], fixed["realized_pnl"], color="#1f77b4", lw=1.1, label="Realised")
    axes[1].plot(fixed["time"], fixed["unrealized_pnl"], color="#9467bd", lw=1.1,
                 label="Unrealised")
    axes[1].axhline(0.0, color="#666666", lw=0.8, ls="--")
    axes[1].set_xlabel("Simulation time (s)")
    axes[1].set_ylabel("PnL ($)")
    axes[1].set_title("Fixed spread quoter: captured spread against inventory mark")
    axes[1].legend(ncol=2)
    save(figure, "03_pnl_curve.png")


def figure_inventory_path() -> None:
    figure, axes = plt.subplots(figsize=(7.5, 3.4))
    for strategy, path in _baseline_paths().items():
        axes.plot(path["time"], path["inventory"], color=STRATEGY_COLORS[strategy], lw=1.2,
                  label=STRATEGY_LABELS[strategy])
    axes.axhline(0.0, color="#666666", lw=0.8, ls="--")
    axes.set_xlabel("Simulation time (s)")
    axes.set_ylabel("Inventory (shares)")
    axes.set_title("Inventory path on the same run")
    axes.legend(ncol=3)
    save(figure, "04_inventory_path.png")


def figure_pnl_distribution(results: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(11.0, 3.4), sharey=True, layout="constrained")
    limit = np.percentile(np.abs(results["final_pnl"]), 99.5)
    bins = np.linspace(-limit, limit, 70)
    for panel, (strategy, label) in zip(axes, STRATEGY_LABELS.items()):
        subset = results[results["strategy"] == strategy]
        for regime in VOLATILITY_ORDER:
            values = subset.loc[subset["volatility_regime"] == regime, "final_pnl"]
            panel.hist(values, bins=bins, histtype="step", lw=1.3,
                       color=REGIME_COLORS[regime], label=f"{regime} volatility", density=True)
        panel.axvline(0.0, color="#666666", lw=0.8, ls="--")
        panel.set_title(label)
        panel.set_xlabel("Final PnL ($)")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    figure.suptitle("Monte Carlo distribution of final PnL by volatility regime", fontweight="bold")
    save(figure, "05_pnl_distribution.png")


def figure_sensitivity(results: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 6.8), layout="constrained")
    panels = [
        ("spread_regime", SPREAD_ORDER, "final_pnl", "Mean PnL ($)", "Quoted spread"),
        ("spread_regime", SPREAD_ORDER, "fill_rate", "Fill rate", "Quoted spread"),
        ("volatility_regime", VOLATILITY_ORDER, "sharpe", "Mean Sharpe (per horizon)",
         "Volatility regime"),
        ("volatility_regime", VOLATILITY_ORDER, "max_drawdown_dollars", "Mean max drawdown ($)",
         "Volatility regime"),
    ]
    for panel, (factor, order, column, ylabel, xlabel) in zip(axes.ravel(), panels):
        for strategy, label in STRATEGY_LABELS.items():
            subset = results[results["strategy"] == strategy]
            grouped = subset.groupby(factor, observed=True)[column]
            means = grouped.mean().reindex(order)
            errors = (grouped.std().reindex(order) / np.sqrt(grouped.count().reindex(order)))
            panel.errorbar(range(len(order)), means, yerr=1.96 * errors, marker="o", capsize=3,
                           color=STRATEGY_COLORS[strategy], label=label, lw=1.3)
        panel.set_xticks(range(len(order)), order)
        panel.set_xlabel(xlabel)
        panel.set_ylabel(ylabel)
        if column in ("final_pnl", "sharpe"):
            panel.axhline(0.0, color="#666666", lw=0.8, ls="--")
    axes[0, 0].set_title("Wider quotes: profit per fill against fill probability")
    axes[0, 1].set_title("Fill rate falls as quotes widen")
    axes[1, 0].set_title("Risk adjusted return against volatility")
    axes[1, 1].set_title("Drawdown against volatility")
    axes[0, 0].legend()
    figure.suptitle("Parameter sensitivity (error bars: 95% CI of the mean)", fontweight="bold")
    save(figure, "06_sensitivity.png")


def figure_heatmaps(results: pd.DataFrame) -> None:
    metrics = [
        ("final_pnl", "Mean PnL ($)", "RdYlGn", "{:.2f}"),
        ("sharpe", "Mean Sharpe", "RdYlGn", "{:.2f}"),
        ("profitable", "P(PnL > 0)", "RdYlGn", "{:.0%}"),
    ]
    figure, axes = plt.subplots(3, 3, figsize=(10.0, 8.4), layout="constrained")
    results = results.assign(profitable=(results["final_pnl"] > 0).astype(float))
    for row, (strategy, label) in enumerate(STRATEGY_LABELS.items()):
        subset = results[results["strategy"] == strategy]
        for column, (metric, title, cmap, fmt) in enumerate(metrics):
            grid = subset.pivot_table(
                index="volatility_regime", columns="spread_regime", values=metric, observed=True
            ).reindex(index=VOLATILITY_ORDER, columns=SPREAD_ORDER)
            panel = axes[row, column]
            extent = np.nanmax(np.abs(grid.to_numpy() - (0.5 if metric == "profitable" else 0.0)))
            center = 0.5 if metric == "profitable" else 0.0
            image = panel.imshow(grid, cmap=cmap, vmin=center - extent, vmax=center + extent)
            panel.set_xticks(range(3), SPREAD_ORDER)
            panel.set_yticks(range(3), VOLATILITY_ORDER)
            panel.grid(False)
            for i in range(3):
                for j in range(3):
                    panel.text(j, i, fmt.format(grid.to_numpy()[i, j]), ha="center",
                               va="center", fontsize=8)
            if row == 0:
                panel.set_title(title)
            if column == 0:
                panel.set_ylabel(f"{label}\nvolatility", fontsize=9)
            if row == 2:
                panel.set_xlabel("quoted spread")
            figure.colorbar(image, ax=panel, fraction=0.046, pad=0.04)
    figure.suptitle("Volatility x spread, averaged over the three imbalance regimes",
                    fontweight="bold")
    save(figure, "07_heatmaps.png")


def figure_imbalance(results: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), layout="constrained")
    columns = [
        ("mean_inventory", "Mean inventory (shares)"),
        ("max_abs_inventory", "Peak |inventory| (shares)"),
        ("final_pnl", "Mean PnL ($)"),
    ]
    width = 0.26
    positions = np.arange(len(IMBALANCE_ORDER))
    for panel, (column, ylabel) in zip(axes, columns):
        for offset, (strategy, label) in enumerate(STRATEGY_LABELS.items()):
            subset = results[results["strategy"] == strategy]
            means = subset.groupby("imbalance_regime", observed=True)[column].mean().reindex(
                IMBALANCE_ORDER
            )
            panel.bar(positions + (offset - 1) * width, means, width,
                      color=STRATEGY_COLORS[strategy], label=label)
        panel.set_xticks(positions, [IMBALANCE_LABELS[name] for name in IMBALANCE_ORDER])
        panel.set_ylabel(ylabel)
        panel.axhline(0.0, color="#666666", lw=0.8)
    axes[0].set_title("Directional flow pushes inventory the other way")
    axes[1].set_title("Peak inventory exposure")
    axes[2].set_title("Profitability by flow regime")
    axes[0].legend()
    figure.suptitle("Order flow imbalance and inventory risk", fontweight="bold")
    save(figure, "08_imbalance_inventory.png")


def figure_adverse_selection(results: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
    for strategy, label in STRATEGY_LABELS.items():
        subset = results[results["strategy"] == strategy]
        by_volatility = subset.groupby("volatility_regime", observed=True)[
            "adverse_selection_per_share"
        ].mean().reindex(VOLATILITY_ORDER)
        axes[0].plot(range(3), by_volatility, marker="o", color=STRATEGY_COLORS[strategy],
                     label=label)
        by_imbalance = subset.groupby("imbalance_regime", observed=True)[
            "adverse_selection_per_share"
        ].mean().reindex(IMBALANCE_ORDER)
        axes[1].plot(range(3), by_imbalance, marker="o", color=STRATEGY_COLORS[strategy],
                     label=label)
    axes[0].set_xticks(range(3), VOLATILITY_ORDER)
    axes[0].set_xlabel("Volatility regime")
    axes[1].set_xticks(range(3), [IMBALANCE_LABELS[name] for name in IMBALANCE_ORDER])
    axes[1].set_xlabel("Order flow regime")
    for panel in axes:
        panel.axhline(0.0, color="#666666", lw=0.8, ls="--")
        panel.set_ylabel("Post-fill markout ($/share)")
    axes[0].set_title("Adverse selection against volatility")
    axes[1].set_title("Adverse selection against flow imbalance")
    axes[0].legend()
    figure.suptitle("Signed markout one second after a fill (negative = adverse)", fontweight="bold")
    save(figure, "09_adverse_selection.png")


def figure_runtime() -> None:
    benchmark = pd.read_csv(TABLES / "runtime_benchmark.csv")
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), layout="constrained")
    labels = [name.replace("_", " ") for name in benchmark["variant"]]
    axes[0].barh(labels, benchmark["runtime_s"], color="#4c72b0")
    axes[0].invert_yaxis()
    axes[0].set_xlabel(f"Runtime for {int(benchmark['simulations'][0])} simulations (s)")
    for index, (runtime, reduction) in enumerate(
        zip(benchmark["runtime_s"], benchmark["runtime_reduction_vs_reference"])
    ):
        axes[0].text(runtime, index, f"  {runtime:.1f}s ({reduction:+.0%})", va="center",
                     fontsize=8)
    axes[0].set_xlim(0, benchmark["runtime_s"].max() * 1.35)
    axes[1].barh(labels, benchmark["peak_memory_mb"], color="#c44e52")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Peak memory of one simulation (MB)")
    for index, memory in enumerate(benchmark["peak_memory_mb"]):
        axes[1].text(memory, index, f"  {memory:.2f} MB", va="center", fontsize=8)
    axes[1].set_xlim(0, benchmark["peak_memory_mb"].max() * 1.35)
    figure.suptitle("Optimization: identical results, measured cost", fontweight="bold")
    save(figure, "10_runtime.png")


def figure_model_validation() -> None:
    histogram = pd.read_csv(TABLES / "interarrival_histogram.csv")
    checks = pd.read_csv(TABLES / "model_validation.csv")
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), layout="constrained")
    axes[0].bar(histogram["bin_center"], histogram["density"],
                width=np.diff(histogram["bin_center"]).mean(), color="#9ecae1",
                label="Simulated interarrival times")
    axes[0].plot(histogram["bin_center"], histogram["exponential_pdf"], color="#c0392b", lw=1.5,
                 label="Exponential($\\lambda$) density")
    axes[0].set_xlabel("Time between events (s)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Poisson arrivals: interarrival distribution")
    axes[0].legend()

    shares = checks[checks["check"].str.startswith("share of ") & checks["check"].str.endswith("events")]
    labels = [name.removeprefix("share of ").removesuffix(" events") for name in shares["check"]]
    positions = np.arange(len(labels))
    axes[1].bar(positions - 0.2, shares["requested"], 0.4, label="Configured", color="#95a5a6")
    axes[1].bar(positions + 0.2, shares["observed"], 0.4, label="Simulated", color="#2c7fb8")
    axes[1].set_xticks(positions, [label.replace("_", " ") for label in labels], rotation=20)
    axes[1].set_ylabel("Share of events")
    axes[1].set_title("Event mix matches the configured intensities")
    axes[1].legend()
    save(figure, "00_model_validation.png")


def main() -> None:
    ensure_directories()
    plt.rcParams.update(STYLE)
    results = pd.read_csv(TABLES / "monte_carlo_results.csv")
    figure_model_validation()
    figure_book_depth()
    figure_price_path()
    figure_pnl_curve()
    figure_inventory_path()
    figure_pnl_distribution(results)
    figure_sensitivity(results)
    figure_heatmaps(results)
    figure_imbalance(results)
    figure_adverse_selection(results)
    figure_runtime()


if __name__ == "__main__":
    main()
