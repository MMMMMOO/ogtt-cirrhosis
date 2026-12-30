"""Run from the project root with python -m ogtt --help."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

from .data import demo_frame, prepare, read_input
from .model import FOLDS, REPEATS, SEED

ROOT = Path(__file__).resolve().parents[1]
ALL = ("fixed", "thresholds", "descriptive", "missingness", "development", "model-screen")
GROUPS = {"main": ALL[:2], "all": ALL}
BLACKLIST = {"studyid", "study_id", "row_index", "y_true", "oof_probability",
             "oof_classification", "raw_feature_value", "patient_id", "outcome"}


def outside(path):
    target = path.expanduser().resolve()
    if target.is_relative_to(ROOT):
        raise ValueError("Use private input and output locations outside the repository.")
    return target


def run(tasks, X, y, order, jobs):
    tables = {}
    for task in tasks:
        print(f"Running {task} ...", flush=True)
        if task == "fixed":
            from .analysis import fixed
            result = fixed(X, y, order)
        elif task == "thresholds":
            from .validation import nested_thresholds
            result = nested_thresholds(X, y)
        elif task in ("descriptive", "missingness"):
            from .diagnostics import run_diagnostics
            result = run_diagnostics(X, y, task)
        else:
            from .development import run_development
            result = run_development(X, y, task, n_jobs=jobs)
        if tables.keys() & result.keys():
            raise RuntimeError("Duplicate output table.")
        tables.update(result)
    return tables


def export(tables, folder, meta):
    for key, frame in tables.items():
        if BLACKLIST.intersection(str(c).lower() for c in frame.columns):
            raise RuntimeError("Unexpected individual-level output.")
        if not key.replace("_", "").isalnum():
            raise ValueError("Invalid table name.")
    folder.mkdir(parents=True, exist_ok=True)
    for key, frame in tables.items():
        frame.to_csv(folder / (key + ".csv"), mode="x", index=False, encoding="utf-8-sig")
    with (folder / "run.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Aggregate internal validation of OGTT prioritization.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Artificial software example.")
    source.add_argument("--input", type=Path, help="Private prepared CSV or XLSX outside this repo.")
    parser.add_argument("--sheet", default="Cleaned_model_data")
    parser.add_argument("--analysis", choices=(*GROUPS, *ALL), default="main")
    parser.add_argument("--check-only", action="store_true", help="Validate the input without fitting.")
    parser.add_argument("--output", type=Path, help="New or empty directory outside this repo.")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel development folds (default 1).")
    parser.add_argument("--plots", action="store_true", help="Draw available aggregate figures.")
    parser.add_argument("--color", action="store_true", help="Draw figures in color (implies --plots).")
    args = parser.parse_args()
    tasks = GROUPS.get(args.analysis, (args.analysis,))
    if not 1 <= args.jobs <= FOLDS * REPEATS:
        parser.error("--jobs must be a positive number up to the number of outer folds.")
    if not args.check_only and not args.output:
        parser.error("Supply --output outside the repository or use --check-only.")
    try:
        if not args.check_only:
            folder = outside(args.output)
            if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
                parser.error("Use an empty output directory to avoid mixing runs.")
        frame = demo_frame() if args.demo else read_input(outside(args.input), args.sheet)
        X, y, order = prepare(frame, tasks, demo=args.demo)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    label = "SYNTHETIC DEMO" if args.demo else "PRIVATE COHORT"
    print(f"{label} | n={len(y)}, events={int(y.sum())}, folds={FOLDS}, repeats={REPEATS}")
    if args.check_only:
        return
    tables = run(tasks, X, y, order, args.jobs)
    packages = ["pandas", "numpy", "scikit-learn", "statsmodels", "scipy", "joblib"]
    if "model-screen" in tasks:
        packages += ["xgboost", "lightgbm", "threadpoolctl"]
    if args.plots or args.color:
        packages.append("matplotlib")
    meta = dict(source=label, tasks=tasks, n=len(y), events=int(y.sum()), seed=SEED,
                folds=FOLDS, repeats=REPEATS, python=platform.python_version(),
                versions={pkg: version(pkg) for pkg in packages})
    if "model-screen" in tasks:
        from .nested import COMBOS, MAX_K, TOP_K
        meta["screening"] = dict(combinations=len(COMBOS), max_k=MAX_K, comparison_max_k=TOP_K,
                                 inner_folds=FOLDS, selection="pooled inner AUC",
                                 joint_selection=True)
    export(tables, folder, meta)
    if args.plots or args.color:
        from .plots import make_plots
        figures = make_plots(tables, folder / "figures", color=args.color, demo=args.demo)
        if set(tasks).intersection(ALL[2:]):
            from .overview import make_overview
            figures += make_overview(tables, folder / "figures", color=args.color, demo=args.demo)
        print(f"Figures: {len(figures)}")
    if "performance_summary" in tables:
        print(tables["performance_summary"][
            ["model", "mean_repeat_AUC", "mean_repeat_AP", "mean_repeat_Brier"]
        ].to_string(index=False))
    if "threshold_summary" in tables:
        print(tables["threshold_summary"][
            ["strategy", "mean_sensitivity", "mean_specificity", "mean_referred"]
        ].to_string(index=False))
    print(f"Completed {len(tables)} aggregate tables. Keep run outputs outside version control.")


if __name__ == "__main__":
    main()

