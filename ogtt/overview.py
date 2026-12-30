"""Development and supplementary figures from aggregate tables.

Panels 2c and 2d focus on the seven final predictors. S2 omits observations
and extremes, displaying only medians, interquartile ranges and group counts.
"""
from pathlib import Path

import numpy as np

from .model import LABELS, REPEATS, FOLDS
from .plots import _COLOR, _GRAY, _panel


_NAMES = list(LABELS.values())
_UNITS = {
    "HbA1c": "%", "Age": "years", "Anion gap": "mmol/L",
    "Conjugated bilirubin": "µmol/L", "Unconjugated bilirubin": "µmol/L",
    "Platelet distribution width": "fL", "Creatinine": "µmol/L",
}
_FREQ = "top_selected_k_frequency_pct"


def _stability(source):
    # A predictor screened out in every training fold was never selected.
    series = source.set_index("feature")[_FREQ].reindex(_NAMES, fill_value=0)
    return series.sort_values(ascending=False, kind="stable")


def _horizontal(ax, series, color, label, limit=None):
    bars = ax.barh(series.index, series, height=0.66, color=color)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    bound = 100 if limit is None else max(limit, series.max())
    ax.set(xlim=(0, 1.15 * bound), xlabel=label)
    if limit is not None:
        ax.axvline(limit, ls="--", color="0.3", lw=1, zorder=0)
        if bound == limit:
            ax.set_xticks(np.linspace(0, limit, 5))


def _development(fig, colors, screen, count, stable, rates):
    from matplotlib.patches import Rectangle

    (heat, curve), (freq, miss) = fig.subplots(2, 2)
    _panel(heat, "a   Mean outer AUC after inner selection of 1–30 predictors")
    _panel(curve, "b   Predictor count (mean ± SD)")
    _panel(freq, "c   Selection stability")
    _panel(miss, "d   Missingness and 40% screening limit")
    methods = ["LASSO", "RF-RFE", "XGBoost", "Consensus"]
    classifiers = ["Logistic Regression", "Random Forest", "SVM-RBF", "XGBoost", "LightGBM"]
    scores = screen.pivot(index="feature_set", columns="model", values="mean_repeat_AUC")
    matrix = scores.loc[methods, classifiers].to_numpy()
    dx = max(np.ptp(matrix), 0.001)
    img = heat.imshow(matrix, cmap="Greys" if colors == _GRAY else "Blues",
                      vmin=matrix.min() - 0.15 * dx, vmax=matrix.max() + 0.08 * dx,
                      aspect="auto")
    heat.set_xticks(range(5), ["LR", "RF", "SVM-RBF", "XGB", "LGBM"])
    heat.set_yticks(range(4), methods)
    heat.set(xlabel="Classifier", ylabel="Feature selection")
    for (r, c), n in np.ndenumerate(matrix):
        heat.text(c, r, f"{n:.3f}", ha="center", va="center",
                  color="white" if img.norm(n) > 0.59 else "black")
    # Outline the manuscript combination even in demonstration runs.
    for border, distance in (("black" if colors == _GRAY else "#E67700", 0.0), ("white", 0.035)):
        heat.add_patch(Rectangle((-0.5 + distance, 0.5 + distance),
                                 1 - 2 * distance, 1 - 2 * distance, lw=1.2,
                                 fill=False, edgecolor=border, clip_on=False))

    count = count.sort_values("n_features")
    k = count["n_features"].to_numpy()
    mean = count["mean_AUC"].to_numpy()
    sd = count["sd_AUC"].to_numpy()
    curve.fill_between(k, mean - sd, mean + sd, color=colors[0], alpha=0.14)
    curve.plot(k, mean, "o-", ms=3.2, color=colors[0])
    curve.axvline(7, color="0.35", ls="--", lw=1.1)
    selected = mean[k == 7][0]
    curve.plot([7], [selected], marker="D", ms=7, color=colors[1],
               label=f"Seven predictors (AUC {selected:.3f})")
    curve.set(xticks=[1, 4, 7, 10, 15, 20, 25, 30], xlabel="Number of selected predictors",
              ylabel="Cross-validated AUC")
    curve.legend(frameon=False, loc="best")
    order = _stability(stable)
    _horizontal(freq, order, colors[0], "Top-seven selection frequency (%)")
    _horizontal(miss, rates.set_index("feature").loc[order.index, "missing_pct"],
                colors[0], "Overall missingness (%)", limit=40)


def _missing(fig, colors, summary):
    ax = fig.subplots()
    for i, row in enumerate(summary.itertuples(index=False)):
        ax.errorbar(row.mean_AUC, i, xerr=row.sd_AUC, color=colors[i],
                    marker=["o", "s"][i], capsize=4, lw=1.5, ms=7)
    ax.axvline(0.5, color="0.55", lw=1.1, ls="--", zorder=0)
    ax.set_yticks(np.arange(len(summary)), summary["regime"])
    ax.set(xlim=(0, 1), ylim=(len(summary) - 0.5, -0.5),
           xlabel="AUC using missingness indicators only (mean ± SD)")


def _distributions(fig, colors, data):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    axes = fig.subplots(2, 4).ravel()
    by_group = data.set_index(["feature", "group"])
    for ax, feature in zip(axes, _NAMES):
        _panel(ax, feature)
        labels = []
        for i, name in enumerate(["OGTT-negative", "OGTT-positive"]):
            values = by_group.loc[(feature, name)]
            labels.append(f"OGTT{['−', '+'][i]}\n(n={int(values.nonmissing_n)})")
            if values.nonmissing_n == 0:
                continue
            limits = [[values["median"] - values.q1], [values.q3 - values["median"]]]
            ax.errorbar(i, values["median"], yerr=limits, fmt=["o", "s"][i], color=colors[i],
                        ms=7, lw=2, capsize=6, capthick=1.5)
        ax.set_xticks([0, 1], labels)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylabel(_UNITS[feature])
        ax.margins(y=0.2)
        q = by_group.loc[feature]["q1"]
        if _UNITS[feature] == "µmol/L" and q.min() > 0:
            ax.set_yscale("log")
            ax.set_ylabel("µmol/L (log scale)")
            lo, hi = ax.get_ylim()
            ax.yaxis.set_major_locator(FixedLocator(np.geomspace(lo, hi, 4)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3g}"))
            ax.yaxis.set_minor_locator(NullLocator())
    key = axes[-1]
    key.axis("off")
    key.text(0.08, 0.70, "Group summaries", weight="bold", fontsize=11)
    for i, name in enumerate(["OGTT-negative", "OGTT-positive"]):
        y = 0.55 - i * 0.13
        key.plot(0.11, y, ["o", "s"][i], color=colors[i], ms=7)
        key.text(0.21, y, name, va="center")
    key.text(0.08, 0.12, "Markers show medians.\nBars span the 25th and\n75th percentiles.")
    key.set(xlim=(0, 1), ylim=(0, 1))


def _correlations(fig, colors, data):
    from matplotlib.colors import LinearSegmentedColormap

    ax = fig.subplots()
    rho = data.set_index("feature").loc[_NAMES, _NAMES].to_numpy(float)
    grid = np.ma.masked_where(np.triu(np.ones_like(rho, bool), 1), rho)
    palette = "Greys" if colors == _GRAY else LinearSegmentedColormap.from_list(
        "Signed", ["#A94700", "#FFFFFF", "#005D93"]
    )
    img = ax.imshow(grid, vmin=-1, vmax=1, cmap=palette)
    for r, c in zip(*np.tril_indices(len(rho))):
        n = rho[r, c]
        text = "NA" if not np.isfinite(n) else f"{n:.2f}"
        dark = (n > 0.20) if colors == _GRAY else abs(n) > 0.7
        ax.text(c, r, text, ha="center", va="center", color="white" if dark else "black")
    ax.set_yticks(np.arange(len(_NAMES)), _NAMES)
    ax.set_xticks(np.arange(len(_NAMES)), _NAMES, rotation=38, ha="right")
    fig.colorbar(img, ax=ax, shrink=0.72, label="Spearman correlation")


def _selection(fig, colors, stable):
    _horizontal(fig.subplots(), _stability(stable), colors[0],
                f"Top-seven selection frequency across {FOLDS * REPEATS} training folds (%)")


def make_overview(tables, output, *, color=False, demo=False):
    """Render only figures with complete aggregate inputs and return their paths.

    Pass demo=True to mark a synthetic run, including when rendering a single
    table without descriptive sample counts. Nothing is read from the filesystem.
    """
    import matplotlib as mpl
    from matplotlib.figure import Figure

    jobs = [
        ("figure_2_development", (12, 7.8), _development,
         ["model_screen", "feature_count", "feature_stability", "missingness_s2"]),
        ("figure_s1_missingness", (7.5, 2.9), _missing, ["missingness_summary"]),
        ("figure_s2_distributions", (12.6, 6.7), _distributions, ["distribution_s2"]),
        ("figure_s3_spearman", (7.9, 6.6), _correlations, ["spearman_s3"]),
        ("figure_s4_stability", (8.3, 3.8), _selection, ["feature_stability"]),
    ]
    style = {
        "font.family": "DejaVu Serif", "font.size": 10, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.linewidth": 0.8,
    }
    paths = []
    with mpl.rc_context(style):
        for stem, size, draw, keys in jobs:
            if any(k not in tables or tables[k].empty for k in keys):
                continue
            fig = Figure(figsize=size, layout="constrained")
            if demo:
                fig.suptitle("Synthetic demonstration data", fontsize=11, weight="bold")
            draw(fig, _COLOR if color else _GRAY, *(tables[k] for k in keys))
            path = Path(output) / (stem + ".png")
            path.parent.mkdir(exist_ok=True, parents=True)
            fig.savefig(path, dpi=300, facecolor="white")
            paths.append(path)
    return paths

