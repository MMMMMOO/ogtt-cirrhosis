"""Selected manuscript plots from in-memory aggregate tables.

No patient-level scatterplots are produced. Figures use grayscale by default.
Color mode adds the Okabe–Ito palette and preserves patterns and markers.
"""
from pathlib import Path
import re

import numpy as np


_MODELS = ["Final model", "FPG only", "HbA1c only", "FPG + HbA1c", "Treat all", "Treat none"]
_LINES = ["-", "--", "-.", ":", (0, (5, 2, 1, 2)), ":"]
_MARKERS = ["o", "s", "^", "D"]
_STRATEGIES = {"Youden": "Balanced", "Screen90": "Screening"}
_METRICS = ["sensitivity", "specificity", "PPV", "NPV"]
_GRAY = ["black", "0.38", "0.15", "0.31", "0.53", "0.49"]
_COLOR = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "0.45", "0.28"]


def _panel(ax, title, pad=10):
    ax.set_title(title, loc="left", fontweight="bold", pad=pad)
    ax.tick_params(length=3)


def _bars(ax, x, heights, errors, index, colors, label=None, width=0.34):
    fill = ["white", "0.87"] if colors == _GRAY else ["#90CDEE", "#F1C285"]
    ax.bar(x, heights, width, yerr=errors, capsize=3, color=fill[index],
           hatch="///" if index else "", edgecolor="black", linewidth=0.9, label=label,
           error_kw={"lw": 1.1, "capthick": 1.1})


def _performance(fig, colors, curves, calibration, dca, summary):
    (roc, pr), (cal, dc) = fig.subplots(2, 2)
    for ax, title, x, y in (
        (roc, "a   ROC curves", "1 − specificity", "Sensitivity"),
        (pr, "b   Precision–recall curves", "Recall", "Precision"),
        (cal, "c   Calibration", "Mean predicted probability", "Observed probability"),
        (dc, "d   Decision curves", "Threshold probability", "Net benefit"),
    ):
        _panel(ax, title)
        ax.set(xlabel=x, ylabel=y, xlim=(0, 1), ylim=(0, 1.02))
    for ax in (roc, cal):
        ax.plot([0, 1], [0, 1], lw=0.9, ls="--", color="0.6")
    # The initial PR point has recall 1 and precision equal to prevalence.
    ref = curves[(curves["curve"] == "PR") & (curves["model"] == "Final model")]
    if not ref.empty and np.isclose(ref["x"].iloc[0], 1):
        pr.axhline(ref["y"].iloc[0], lw=0.9, color="0.6", ls=":")
    if summary is not None:
        summary = summary.set_index("model")

    for i, name in enumerate(_MODELS):
        style = dict(color=colors[i], ls=_LINES[i], lw=2.0 if i == 0 else 1.3)
        if i < 4:
            for ax, kind, metric in ((roc, "ROC", "AUC"), (pr, "PR", "AP")):
                frame = curves[(curves["curve"] == kind) & (curves["model"] == name)]
                if frame.empty:
                    continue
                key = f"averaged_OOF_{metric}"
                label = name
                if summary is not None and key in summary and name in summary.index:
                    label += f" ({metric} {summary.at[name, key]:.3f})"
                # Keep curve order, including repeated x values at vertical jumps.
                ax.plot(frame["x"], frame["y"], label=label, **style)
            frame = calibration[calibration["model"] == name].sort_values("mean_predicted_probability")
            if not frame.empty:
                cal.plot(frame["mean_predicted_probability"], frame["observed_probability"],
                         marker=_MARKERS[i], markersize=4, label=name, **style)
        frame = dca[dca["model"] == name].sort_values("threshold")
        if not frame.empty:
            dc.plot(frame["threshold"], frame["net_benefit"], label=name, **style)
    # Use the manuscript's displayed range. Full curves remain in the tables.
    dc.set(xlim=(0.05, 0.60), ylim=(-0.05, 0.35))
    for ax, loc in ((roc, "lower right"), (pr, "lower left"),
                    (cal, "upper left"), (dc, "upper right")):
        ax.legend(loc=loc, fontsize=8, framealpha=0.89, edgecolor="none")


def _thresholds(fig, colors, grid, folds, repeats, confusions):
    (curve, bars), (cm, boxes) = fig.subplots(2, 2)
    _panel(curve, "a   Performance across thresholds", pad=26)
    _panel(bars, "b   Held-out performance (mean ± SD)", pad=26)
    _panel(cm, "c   Counts at median thresholds")
    _panel(boxes, "d   Thresholds selected in training folds")
    grid = grid.sort_values("threshold")
    labels = ["Sensitivity", "Specificity", "PPV", "NPV"]
    for i, metric in enumerate(_METRICS):
        curve.plot(grid["threshold"], grid[metric], color=colors[i], ls=_LINES[i], label=labels[i])
    curve.set(ylim=(0, 1.03), xlabel="Probability threshold", ylabel="Performance")
    curve.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4,
                 frameon=False, columnspacing=0.65, handlelength=1.7, fontsize=8)
    x = np.arange(len(_METRICS))
    bars.set_xticks(x, labels)
    bars.set(ylim=(0, 1.05), ylabel="Performance")
    cm.set(xlim=(-0.5, 4.0), ylim=(1.55, -1.05),
           xlabel="Predicted OGTT status", ylabel="Observed OGTT status")
    cm.set_xticks([0, 1, 2.5, 3.5], ["Negative", "Positive"] * 2)
    cm.set_yticks([0, 1], ["Negative", "Positive"])
    cm.spines[["left", "bottom"]].set_visible(False)
    cm.tick_params(length=0)
    counts = confusions.set_index("strategy")
    max_count = counts[["TN", "FP", "FN", "TP"]].to_numpy().max()
    for index, (strategy, label) in enumerate(_STRATEGIES.items()):
        selected = folds.loc[folds["strategy"] == strategy, "threshold"].to_numpy()
        median = np.median(selected)
        curve.axvline(median, lw=1, ls="--", color="0.45")
        curve.text(median - 0.008, 0.05, label, rotation=90, ha="right", va="bottom", size=8)
        frame = repeats.loc[repeats["strategy"] == strategy, _METRICS]
        _bars(bars, x + 0.34 * (index - 0.5), frame.mean(), frame.std(), index, colors, label)

        left = 2.5 * index
        mat = counts.loc[strategy, ["TN", "FP", "FN", "TP"]].to_numpy(float).reshape(2, 2)
        cm.imshow(mat, extent=(left - 0.5, left + 1.5, 1.5, -0.5),
                  cmap="Greys" if colors == _GRAY else "Blues",
                  vmin=0, vmax=max_count, interpolation="nearest", aspect="auto")
        cm.text(left + 0.5, -0.62, f"{label} ({counts.at[strategy, 'threshold']:.3f})",
                ha="center", va="bottom", fontsize=9)
        for (r, c), n in np.ndenumerate(mat):
            cm.text(left + c, r, f"{n:.0f}", ha="center", va="center", fontsize=15,
                    color="white" if n > 0.60 * max_count else "black", weight="bold")

        pos = 1 - index
        boxes.boxplot(selected, vert=False, positions=[pos], widths=0.46, whis=1.5, showfliers=False,
                      medianprops={"color": "black"}, manage_ticks=False)
        # Each dot is a training fold, never an individual observation.
        jitter = np.random.default_rng(index).uniform(-0.14, 0.14, len(selected))
        boxes.scatter(selected, pos + jitter, s=13, color="white", edgecolor=colors[index], lw=0.7)
        boxes.scatter([median], [pos], s=22, marker="D", c=colors[index], zorder=4)
        boxes.text(median, pos + 0.3, f"Median {median:.3f}", ha="center", size=9)
    boxes.set_yticks([1, 0], list(_STRATEGIES.values()))
    boxes.set(ylim=(-0.5, 1.5), xlabel="Probability threshold")
    bars.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, frameon=False)


def _importance(fig, colors, data):
    ax = fig.subplots()
    field = "mean_absolute_SHAP_log_odds"
    values = data.sort_values(field)
    bars = ax.barh(values["feature"], values[field], color=colors[0], height=0.64)
    ax.bar_label(bars, fmt="%.3f", padding=4, size=9)
    ax.set(xlim=(0, 1.16 * values[field].max()), xlabel="Mean absolute SHAP value (log odds)")


def _differences(fig, colors, data):
    axes = fig.subplots(1, 3, sharey=True)
    y = np.arange(len(data))
    for ax, title, key in zip(axes, ["a   AUC", "b   Average precision", "c   Brier score"],
                              ["delta_AUC", "delta_AP", "delta_Brier"]):
        _panel(ax, title)
        ax.axvline(0, color="0.5", ls="--", lw=1)
        ax.hlines(y, data[key + "_ci_low"], data[key + "_ci_high"], colors=colors[0], lw=1.3)
        ax.scatter(data[key], y, color=colors[0], s=25)
        ax.set_yticks(y, data["comparator"])
        ax.locator_params(axis="x", nbins=5)
    axes[0].set_ylim(len(data) - 0.5, -0.5)
    fig.supxlabel("Final model minus comparator (95% bootstrap interval)", fontsize=10)


def _referrals(fig, colors, data):
    ax, cases = fig.subplots(1, 2)
    _panel(ax, "a   Prioritized for OGTT (mean ± SD)")
    _panel(cases, "b   OGTT-positive patients")
    data = data.copy()
    data["referred"] = data["TP"] + data["FP"]
    total = data[["TP", "FP", "TN", "FN"]].sum(axis=1).iloc[0]
    positives = (data["TP"] + data["FN"]).iloc[0]
    groups = [data[data["strategy"] == k] for k in _STRATEGIES]
    referred = np.array([total] + [g["referred"].mean() for g in groups])
    sd = np.array([0] + [g["referred"].std() for g in groups])
    detected = np.array([positives] + [g["TP"].mean() for g in groups])
    missed = positives - detected
    x = np.arange(len(referred))
    ax.bar(x, referred, yerr=sd, capsize=4, width=0.58,
           color="0.75" if colors == _GRAY else "#90CDEE", edgecolor="black")
    ax.set(ylim=(0, total * 1.22), ylabel="Mean number of patients")
    cases.bar(x, detected, width=0.58, color=colors[0], label="Prioritized")
    cases.bar(x, missed, width=0.58, bottom=detected,
              color="white" if colors == _GRAY else "#F1C285",
              edgecolor="black", hatch="///", label="Not prioritized")
    cases.set(ylim=(0, positives * 1.22), ylabel="Mean number of patients")
    cases.legend(ncol=2, loc="upper center", frameon=False)
    for i in x:
        ax.text(i, referred[i] + sd[i] + 0.02 * total,
                f"{referred[i]:.1f}\n({referred[i] / total:.1%})", ha="center", size=9)
        cases.text(i, detected[i] / 2, f"{detected[i]:.1f}", color="white",
                   ha="center", va="center")
        if missed[i] > 0:
            cases.text(i, detected[i] + missed[i] / 2, f"{missed[i]:.1f}", ha="center",
                       va="center", size=9, bbox=dict(fc="white", ec="none", pad=0.6))
    for panel in (ax, cases):
        panel.set_xticks(x, ["Test all", *_STRATEGIES.values()])


def _hba1c(fig, colors, data):
    axes = fig.subplots(1, 3)
    # Retain the full seven-predictor model as the left bar.
    groups = sorted(data.groupby("candidate"), key=lambda g: "without" in g[0].lower())
    for ax, metric, title in zip(axes, ["AUC", "average_precision", "Brier"],
                                 ["a   AUC", "b   Average precision", "c   Brier score"]):
        _panel(ax, title)
        for index, (_, frame) in enumerate(groups):
            mean, sd = frame[metric].mean(), frame[metric].std()
            _bars(ax, index, mean, sd, index, colors, width=0.55)
            ax.annotate(f"{mean:.3f}", xy=(index, mean + sd), textcoords="offset points",
                        xytext=(0, 5), ha="center", fontsize=9)
        ax.set_xticks([0, 1], ["Final model", "Without HbA1c"])
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)


def make_plots(tables, output, *, color=False, demo=False):
    """Write available figures to output and return the generated paths.

    The Matplotlib import is deferred to allow non-graphical analyses to run
    without this dependency. Each plot requires all its named source tables.
    """
    import matplotlib as mpl
    from matplotlib.figure import Figure

    tables = {re.sub(r"^fig[345]_", "", k.lower()): v for k, v in tables.items()}
    jobs = [
        ("figure_3_performance", (10, 7.8), _performance,
         ["roc_pr_curves", "calibration", "dca"]),
        ("figure_4_thresholds", (11, 7.4), _thresholds,
         ["threshold_grid", "nested_thresholds", "threshold_repeat", "confusions"]),
        ("figure_5a_shap", (7.1, 3.5), _importance, ["coefficients_shap"]),
        ("figure_s5_paired_differences", (10, 3), _differences, ["paired_differences"]),
        ("figure_s6_referrals", (8.9, 4), _referrals, ["threshold_repeat"]),
        ("figure_s7_hba1c", (9.5, 3.6), _hba1c, ["hba1c_repeat"]),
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
            args = [tables[key] for key in keys]
            if draw is _performance:
                args.append(tables.get("performance_summary"))
            fig = Figure(figsize=size, layout="constrained")
            if demo:
                fig.suptitle("Synthetic demonstration data", fontsize=11, weight="bold")
            draw(fig, _COLOR if color else _GRAY, *args)
            path = Path(output) / (stem + ".png")
            path.parent.mkdir(exist_ok=True, parents=True)
            fig.savefig(path, dpi=300, facecolor="white")
            paths.append(path)
    return paths

