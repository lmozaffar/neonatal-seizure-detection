"""Phase 2: window-level AUROC and AUPRC of all five arms from the saved predictions. Nothing is trained.

    .venv/bin/python -m modeling.phase2_window_summary

Reads results/predictions_SVC_set2.parquet (A0) and
results/phase2/predictions/predictions_<arm>_phase2.parquet (A1, S, C0, C1), and scores
each fold with modeling.run_experiments.evaluate (eligible windows with label 0 or 1).

Writes <out-dir>/cv_auroc_all_arms.csv and refuses to overwrite it: one row per arm and
fold, then a "mean" and an "sd" row per arm (sample SD over the five folds, ddof=1).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from modeling.phase2_features import ARMS, COMMITTED_A0, FEATURE_SET_NAME, OUT_DIR, check_out_dir
from modeling.run_experiments import evaluate

OUTPUT_NAME = "cv_auroc_all_arms.csv"
ALIGNMENT_COLUMNS = ["subject_id", "start_s", "end_s", "label", "eligible", "fold"]
METRICS = ["auroc", "auprc"]


def load_predictions(out_dir: Path) -> dict[str, pd.DataFrame]:
    """{arm: predictions}, A0 first, each checked to be row-aligned with A0 and free of missing scores."""
    predictions = {"A0": pd.read_parquet(COMMITTED_A0)}
    for arm in ARMS:
        predictions[arm] = pd.read_parquet(out_dir / "predictions" / f"predictions_{arm}_{FEATURE_SET_NAME}.parquet")
    reference = predictions["A0"]
    for arm, pred in predictions.items():
        aligned = len(pred) == len(reference) and all(
            (pred[c].to_numpy() == reference[c].to_numpy()).all() for c in ALIGNMENT_COLUMNS)
        if not aligned or pred.score.isna().any():
            raise ValueError(f"{arm}: predictions are not aligned with A0 or have missing scores")
    return predictions


def summarise(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per-fold metrics of every arm, then its mean and SD over folds."""
    rows = []
    for arm, pred in predictions.items():
        folds = pd.DataFrame([evaluate(g, FEATURE_SET_NAME, arm, int(fold)) for fold, g in pred.groupby("fold")])
        if folds[METRICS].isna().any(axis=None):
            raise ValueError(f"{arm}: a fold has no AUROC or AUPRC")
        rows += [{"arm": arm, "fold": str(r.fold), "n_windows": r.n_windows, "n_pos": r.n_pos, "auroc": r.auroc, "auprc": r.auprc}
                 for r in folds.itertuples()]
        rows.append({"arm": arm, "fold": "mean", **folds[METRICS].mean().to_dict()})
        rows.append({"arm": arm, "fold": "sd", **folds[METRICS].std(ddof=1).to_dict()})
    return pd.DataFrame(rows).astype({"n_windows": "Int64", "n_pos": "Int64"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    check_out_dir(args.out_dir)
    output = args.out_dir / OUTPUT_NAME
    if output.exists():
        raise SystemExit(f"refusing to overwrite {output}")

    table = summarise(load_predictions(args.out_dir))
    table.to_csv(output, index=False)
    print(table[table.fold.isin(["mean", "sd"])].round(4).to_string(index=False))
    print(f"\nsaved {output}")


if __name__ == "__main__":
    main()
