"""Command line entry point.

python run_pipeline.py eda      --data data/registry.xlsx
python run_pipeline.py prepare  --data data/registry.xlsx
python run_pipeline.py evaluate --strategy simple
python run_pipeline.py report
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from thalassemia import clinical_rules, data, eda, features, imputation, modeling
from thalassemia.config import OUTPUTS, RESULTS


def variant(args) -> str:
    return "with_target_proxy" if args.include_target_proxy else "main"


def run_eda(args):
    df = data.load_registry(args.data)
    OUTPUTS.mkdir(exist_ok=True)
    print(eda.cohort_summary(df).to_string())
    eda.missing_summary(df).to_csv(OUTPUTS / "missing_summary.csv", index=False)
    eda.plot_distributions(features.clean_measurements(df), OUTPUTS / "eda_plots")


def load_split(path):
    registry = clinical_rules.apply_clinical_rules(data.load_registry(path))
    return data.split_by_patient(registry)


def run_prepare(args):
    train, test = load_split(args.data)
    keep = data.columns_with_enough_data(train)
    train, test = train[keep], test[keep]
    folder = OUTPUTS / variant(args)
    folder.mkdir(parents=True, exist_ok=True)
    train, test = features.encode_nominal(
        features.build_features(train, args.include_target_proxy),
        features.build_features(test, args.include_target_proxy),
    )
    train.to_pickle(folder / "train.pkl")
    test.to_pickle(folder / "test.pkl")
    print(f"Train {train.shape}, test {test.shape}, saved in {folder}")


def run_evaluate(args):
    folder = OUTPUTS / variant(args)
    train, test = pd.read_pickle(folder / "train.pkl"), pd.read_pickle(folder / "test.pkl")
    train, test = imputation.STRATEGIES[args.strategy](train, test, n_jobs=args.jobs)
    metrics, curves = modeling.evaluate(train, test, args.strategy, args.jobs)
    metrics.to_csv(folder / f"metrics_{args.strategy}.csv", index=False)
    curves.to_csv(folder / f"roc_{args.strategy}.csv", index=False)


def run_history(args):
    """XGBoost with past test results and one training record per quarter."""
    train, test = load_split(args.data)
    regular = features.build_features(train[data.columns_with_enough_data(train)]).columns
    train, test = features.build_features(train), features.build_features(test)
    sparse = [c for c in train if c not in regular and train[c].notna().any()]
    columns = [*regular, *sparse]
    train = features.add_lab_history(train[columns], sparse)
    test = features.add_lab_history(test[columns], sparse)

    train = features.last_record_per_quarter(train)
    metrics, curves = modeling.evaluate(train, test, "none", args.jobs)
    folder = OUTPUTS / "main"
    folder.mkdir(parents=True, exist_ok=True)
    metrics.assign(Imputation="history").to_csv(folder / "metrics_history.csv", index=False)
    curves.to_csv(folder / "roc_history.csv", index=False)


def run_report(args):
    folder = OUTPUTS / variant(args)
    RESULTS.mkdir(exist_ok=True)
    names = [*imputation.STRATEGIES, "history"]
    done = [s for s in names if (folder / f"metrics_{s}.csv").exists()]
    if not done:
        raise SystemExit("No metrics found: run `evaluate` first.")
    table = pd.concat([pd.read_csv(folder / f"metrics_{s}.csv") for s in done])
    table.round(4).to_csv(RESULTS / f"metrics_{variant(args)}.csv", index=False)
    print(table.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, len(done), figsize=(4 * len(done), 4), sharey=True, squeeze=False)
    for ax, strategy in zip(axes[0], done, strict=True):
        for name, curve in pd.read_csv(folder / f"roc_{strategy}.csv").groupby("Model"):
            ax.plot(curve["fpr"], curve["tpr"], label=name)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set(title=strategy, xlabel="False positive rate")
        ax.legend(loc="lower right", fontsize=8)
    axes[0][0].set_ylabel("True positive rate")
    fig.tight_layout()
    fig.savefig(RESULTS / f"roc_{variant(args)}.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in (
        ("eda", run_eda),
        ("prepare", run_prepare),
        ("evaluate", run_evaluate),
        ("history", run_history),
        ("report", run_report),
    ):
        command = commands.add_parser(name)
        command.set_defaults(run=function)
        if name in ("eda", "prepare", "history"):
            command.add_argument("--data", required=True, help="registry .xlsx or .csv")
        if name == "evaluate":
            command.add_argument("--strategy", choices=imputation.STRATEGIES, required=True)
        if name in ("evaluate", "history"):
            command.add_argument("--jobs", type=int, default=-1)
        if name in ("prepare", "evaluate", "report"):
            command.add_argument(
                "--include-target-proxy",
                action="store_true",
                help="put back the heart disease flag, to show how it inflates the metrics",
            )
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
