"""Direction 2: Esther's LightGBM, unchanged, as the per-channel classifier on the C1 / T-B / T-BD features.

    .venv/bin/python -m modeling.lgbm_channels gates                 # A-D below; nothing is trained for results
    .venv/bin/python -m modeling.lgbm_channels train --arm LGBM-TB --folds 0      # pilot (timed)
    .venv/bin/python -m modeling.lgbm_channels train --arm LGBM-TB --folds 1 2 3 4
    .venv/bin/python -m modeling.lgbm_channels evaluate --arm LGBM-TB

Arms (only LGBM-TB is approved to run; the others are defined so the comparison stays controlled):
  LGBM-TB   per-channel LightGBM on T-B's 80 columns (C1's 68 + 12 baseline-deviation columns)    PRIMARY
  LGBM-C1   on C1's 68 columns                                                                       deferred
  LGBM-TBD  on T-BD's 104 columns                                                                    deferred
Everything except the classifier is T-B's own per-channel path, reused unchanged:
modeling.phase2_features.fit_predict_channels (channel labels, valid channels, training mask of the other folds,
at most MAX_POSITIVE_ROWS = 10,000 random positive rows, seed 0) and modeling.temporal_c1.predictions_frame
(window score = maximum over scored channels). The SVC's 20,000-negative subsample is NOT applied: LightGBM trains on
every negative row of the training folds (about 0.73-0.80 M rows). Imputation (median) is fitted on the training
rows only. Temporal features are rebuilt from the saved matrices by modeling.temporal_features (frozen spec).

Classifier: modeling.lgbm_channels.ESTHER_PARAMS, checked against the LGBMClassifier call in esther-fa-reduction's
modeling/run_fa_models.py by gate B (parsed from git, not copied by hand).

Gates (all must pass before any training for results)
  A  reproduction: Esther's window-level LightGBM, refitted here on fold 0 of the set-2 feature table, reproduces
     her saved results/predictions_LightGBM_set2.parquet fold-0 scores (max |difference| <= 1e-9).
  B  configuration: hyperparameters equal hers; the fitted booster runs bagging (bagging_fraction 0.8,
     bagging_freq 1) and column sampling (feature_fraction 0.8); refitting fold 0 with subsample=1.0 changes the
     scores (so row subsampling is active), and 500 trees are built.
  C  temporal features: frozen spec hash; modeling.temporal_c1.causality_checks on the saved matrices (future
     perturbation, truncation and cross-patient checks identical, the control changes).
  D  pipeline: SVC T-B retrained here on fold 0 through the same path reproduces the saved T-B channel scores
     (results/temporal_c1/predictions/channel_scores_T-B.npy, fold 0) within 1e-6.

Evaluation (frozen in FROZEN; committed before the first evaluation): modeling.phase1_froc.run_model selections
(majority and published, 1 and 0.5 FA/h), then modeling.tb_vs_tbd.run_comparisons against SVC T-B (primary) and
Esther's window-level LightGBM (descriptive feature effect).
  Primary  majority, 1 FA/h, matched FA/h at the lower realised rate: LGBM-TB - T-B overall >= +3 points with 95%
           lower bound > 0; short lower bound >= -2 points; LGBM-TB realised FA/h <= 1.10.
  Robust   point estimate > 0 without 16, without 41, without both; ahead in >= 3 of 5 folds; top patient < 40%.
EXPLORATORY: patient-cross-fitted, not strictly nested; the same 79 patients informed the choice of features.

Outputs in results/lgbm_channels/: gates.csv, predictions/, cv_auroc.csv, positive_rows.csv, froc/ (LGBM-TB and LightGBM),
comparison tables as in modeling.tb_vs_tbd, verdict.json, summary.md
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from modeling import temporal_features as tf
from modeling.common import FEATURE_SET_2, REPO_ROOT, RESULTS_DIR, add_folds, load_feature_table, training_mask
from modeling.events import FA_TARGETS, load_all_annotations, postprocess_grid
from modeling.models import RANDOM_STATE, predict_scores
from modeling.phase1_froc import load_assignments, run_model
from modeling.phase2_features import MAX_POSITIVE_ROWS, fit_predict_channels
from modeling.protocols import MAJORITY, PUBLISHED
from modeling.run_experiments import evaluate
from modeling.tb_vs_tbd import md_table, predictions, run_comparisons, selection, verdict, write_frozen, write_tables
from modeling.temporal_c1 import causality_checks, check_frozen_spec, load_inputs, predictions_frame

OUT_DIR = RESULTS_DIR / "lgbm_channels"
LABEL = "EXPLORATORY: patient-cross-fitted, not strictly nested; not independent confirmation"
N_JOBS = 4
ESTHER_REF = "origin/esther-fa-reduction"
ESTHER_PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
                     subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", random_state=RANDOM_STATE,
                     n_jobs=N_JOBS, deterministic=True, force_row_wise=True, verbose=-1)
ARMS = {"LGBM-TB": "T-B", "LGBM-C1": "C1", "LGBM-TBD": "T-BD"}      # arm -> feature model of modeling.temporal_features
APPROVED_ARMS = ("LGBM-TB",)
PILOT_LIMIT_S = 6 * 60
GATE_A_TOL = 1e-9
GATE_D_TOL = 1e-6
FROZEN = {
    "comparison": "LGBM-TB minus SVC T-B",
    "primary": {"protocol": "majority", "fa_target": 1.0, "fa_point": "lowest_realised",
                "min_d_sensitivity": 0.03, "d_sensitivity_ci_low_above": 0.0,
                "min_d_sensitivity_short_ci_low": -0.02, "max_realised_fa_per_h": 1.10},
    "robustness": {"exclusions_point_estimate_above": 0.0, "exclusions": ["without 16", "without 41", "without 16 and 41"],
                   "min_folds_ahead": 3, "max_top_patient_share": 0.40},
    "deferred": {"other_arms": ["LGBM-C1", "LGBM-TBD"], "all_positive_rows_control": True},
    "classifier": ESTHER_PARAMS, "max_positive_rows": MAX_POSITIVE_ROWS,
}


def lightgbm(**overrides) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("model", LGBMClassifier(**{**ESTHER_PARAMS, **overrides}))])


def esther_params_from_git() -> dict:
    source = subprocess.run(["git", "show", f"{ESTHER_REF}:modeling/run_fa_models.py"], cwd=REPO_ROOT,
                            capture_output=True, text=True, check=True).stdout
    tree = ast.parse(source)
    names = {"RANDOM_STATE": RANDOM_STATE}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                names[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "LGBMClassifier"]
    if len(calls) != 1:
        raise SystemExit(f"expected one LGBMClassifier call in Esther's script, found {len(calls)}")
    return {kw.arg: (names[kw.value.id] if isinstance(kw.value, ast.Name) else ast.literal_eval(kw.value))
            for kw in calls[0].keywords}


def window_fold0(model) -> pd.DataFrame:
    df = add_folds(load_feature_table())
    train = df[training_mask(df) & (df.fold != 0)]
    held = df[df.fold == 0]
    model.fit(train[FEATURE_SET_2], train.label)
    return held.assign(score=predict_scores(model, held[FEATURE_SET_2]))[["subject_id", "start_s", "score"]]


def gate_rows() -> list[dict]:
    rows = []
    t0 = time.time()
    # A: Esther's saved fold-0 window-level scores
    mine = window_fold0(lightgbm())
    saved = pd.read_parquet(RESULTS_DIR / "predictions_LightGBM_set2.parquet")
    saved = saved[saved.fold == 0][["subject_id", "start_s", "score"]]
    j = mine.merge(saved, on=["subject_id", "start_s"], suffixes=("", "_saved"), how="outer")
    diff = float(np.nanmax(np.abs(j.score - j.score_saved))) if len(j) else np.inf
    rows.append({"gate": "A", "check": "Esther's LightGBM fold-0 scores reproduced", "value": diff,
                 "limit": GATE_A_TOL, "passed": bool(len(j) == len(saved) and j.score.notna().all()
                                                    and j.score_saved.notna().all() and diff <= GATE_A_TOL),
                 "seconds": round(time.time() - t0, 1)})
    # B: hyperparameters and active subsampling
    theirs = esther_params_from_git()
    rows.append({"gate": "B", "check": "hyperparameters equal esther-fa-reduction's LGBMClassifier call",
                 "value": json.dumps({k: (theirs.get(k), ESTHER_PARAMS.get(k)) for k in set(theirs) | set(ESTHER_PARAMS)
                                      if theirs.get(k) != ESTHER_PARAMS.get(k)}),
                 "limit": "{}", "passed": theirs == ESTHER_PARAMS})
    df = add_folds(load_feature_table())
    train = df[training_mask(df) & (df.fold != 0)]
    fitted = lightgbm().fit(train[FEATURE_SET_2], train.label).named_steps["model"]
    p = fitted.booster_.params
    active = {"bagging_fraction": p.get("bagging_fraction", p.get("subsample")),
              "bagging_freq": p.get("bagging_freq", p.get("subsample_freq")),
              "feature_fraction": p.get("feature_fraction", p.get("colsample_bytree")),
              "num_trees": fitted.booster_.num_trees()}
    rows.append({"gate": "B", "check": "booster runs bagging 0.8 every iteration, feature fraction 0.8, 500 trees",
                 "value": json.dumps(active), "limit": "0.8 / 1 / 0.8 / 500",
                 "passed": active == {"bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8, "num_trees": 500}})
    no_bag = window_fold0(lightgbm(subsample=1.0))
    d = float(np.nanmax(np.abs(no_bag.score.to_numpy() - mine.score.to_numpy())))
    rows.append({"gate": "B", "check": "subsample=1.0 changes the fold-0 scores (row subsampling is active)",
                 "value": d, "limit": "> 0", "passed": d > 0})
    # C: temporal features
    try:
        check_frozen_spec()
        rows.append({"gate": "C", "check": "temporal feature spec hash is the frozen one", "value": tf.spec_sha256(),
                     "limit": tf.FROZEN_SPEC_SHA256, "passed": True})
    except SystemExit as e:
        rows.append({"gate": "C", "check": "temporal feature spec hash is the frozen one", "value": str(e),
                     "limit": tf.FROZEN_SPEC_SHA256, "passed": False})
    inputs = load_inputs()
    fr = inputs.frame
    base = tf.base_values(inputs.c1)
    t0 = time.time()
    checks = causality_checks(base, fr.subject_id.to_numpy(), fr.window_index.to_numpy(), fr.eligible.to_numpy(bool),
                              inputs.valid)
    for item, g in checks.groupby("item"):
        rows.append({"gate": "C", "check": f"causality: {item}", "value": int(g.passed.sum()), "limit": len(g),
                     "passed": bool(g.passed.all()), "seconds": round(time.time() - t0, 1)})
    # D: SVC T-B fold 0 through this path reproduces the saved channel scores
    t0 = time.time()
    features = arm_features(inputs, "T-B")
    _, scores, _, _ = fit_predict_channels(features, inputs.labels, inputs.valid, fr.fold.to_numpy(),
                                           training_mask(fr).to_numpy(), fr.eligible.to_numpy(bool), 0)
    saved_ch = np.load(RESULTS_DIR / "temporal_c1" / "predictions" / "channel_scores_T-B.npy")[fr.fold.to_numpy() == 0]
    both = np.isfinite(scores) & np.isfinite(saved_ch)
    same_mask = bool((np.isfinite(scores) == np.isfinite(saved_ch)).all())
    dd = float(np.max(np.abs(scores[both] - saved_ch[both]))) if both.any() else np.inf
    rows.append({"gate": "D", "check": "SVC T-B fold 0 reproduces saved channel scores", "value": dd,
                 "limit": GATE_D_TOL, "passed": same_mask and dd <= GATE_D_TOL, "seconds": round(time.time() - t0, 1)})
    return rows


def arm_features(inputs, feature_model: str) -> np.ndarray:
    fr = inputs.frame
    temporal = None
    if feature_model != "C1":
        temporal = tf.temporal_features(tf.base_values(inputs.c1), fr.subject_id.to_numpy(), fr.window_index.to_numpy(),
                                        fr.eligible.to_numpy(bool), inputs.valid)
    return tf.assemble(inputs.c1, temporal, feature_model)


def params_hash() -> str:
    return hashlib.sha256(json.dumps({"params": ESTHER_PARAMS, "cap": MAX_POSITIVE_ROWS}, sort_keys=True).encode()).hexdigest()[:16]


def train(arm: str, folds, out_dir: Path) -> None:
    if arm not in APPROVED_ARMS:
        raise SystemExit(f"{arm} is not approved to run")
    gates = pd.read_csv(out_dir / "gates.csv") if (out_dir / "gates.csv").exists() else None
    if gates is None or not gates.passed.all():
        raise SystemExit("gates.csv is missing or a gate failed; run `gates` first")
    ckpt = out_dir / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs()
    fr = inputs.frame
    features = arm_features(inputs, ARMS[arm])
    trainable = training_mask(fr).to_numpy()
    for fold in folds:
        t0 = time.time()
        _, scores, seconds, n_rows = fit_predict_channels(features, inputs.labels, inputs.valid, fr.fold.to_numpy(),
                                                          trainable, fr.eligible.to_numpy(bool), int(fold),
                                                          factory=lightgbm)
        np.save(ckpt / f"{arm}__fold{fold}.npy", scores)
        n_pos = int(((inputs.labels == 1) & inputs.valid & (trainable & (fr.fold.to_numpy() != fold))[:, None]).sum())
        (ckpt / f"{arm}__fold{fold}.json").write_text(json.dumps(
            {"seconds": seconds, "n_train_rows": n_rows, "n_positive_rows_available": n_pos,
             "n_positive_rows_used": min(n_pos, MAX_POSITIVE_ROWS), "params_hash": params_hash()}, indent=2))
        print(f"{arm} fold {fold}: {seconds:.0f} s, {n_rows} training rows", flush=True)
        if seconds > PILOT_LIMIT_S:
            raise SystemExit(f"fold {fold} took {seconds:.0f} s, above the {PILOT_LIMIT_S} s limit; stopping")
    done = [f for f in range(5) if (ckpt / f"{arm}__fold{f}.npy").exists()]
    if len(done) == 5:
        finish(arm, inputs, out_dir)


def finish(arm: str, inputs, out_dir: Path) -> None:
    fr = inputs.frame
    ckpt = out_dir / "checkpoints"
    channel = np.full(inputs.valid.shape, np.nan, np.float32)
    meta = []
    for f in range(5):
        m = json.loads((ckpt / f"{arm}__fold{f}.json").read_text())
        if m["params_hash"] != params_hash():
            raise SystemExit(f"fold {f} checkpoint was trained with other settings")
        channel[fr.fold.to_numpy() == f] = np.load(ckpt / f"{arm}__fold{f}.npy")
        meta.append({"fold": f, **m})
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.save(pred_dir / f"channel_scores_{arm}.npy", channel)
    pred = predictions_frame(fr, channel)
    ref = predictions("T-B")
    for col in ("subject_id", "start_s", "end_s", "label", "eligible", "fold"):
        if not np.array_equal(pred[col].to_numpy(), ref[col].to_numpy()):
            raise SystemExit(f"{arm} predictions are not row-aligned with T-B ({col})")
    pred.to_parquet(pred_dir / f"predictions_{arm}.parquet", index=False)
    cv = pd.DataFrame([{**evaluate(pred[pred.fold == f], "channels", arm, f), "fit_s": meta[f]["seconds"]} for f in range(5)])
    cv.to_csv(out_dir / f"cv_auroc_{arm}.csv", index=False)
    pd.DataFrame(meta).to_csv(out_dir / f"positive_rows_{arm}.csv", index=False)
    print(cv[["fold", "auroc", "auprc", "fit_s"]].round(3).to_string(index=False))


def _search(pred, annotations, protocol):
    return run_model(pred, annotations, [protocol], postprocess_grid(), FA_TARGETS)


def evaluate_arm(arm: str, out_dir: Path) -> None:
    """Cross-fitted selections of the arm and of Esther's window-level LightGBM (same search), then the comparisons."""
    digest = write_frozen(out_dir, FROZEN)
    ref, window = ARMS[arm], "LightGBM"
    pred = pd.read_parquet(out_dir / "predictions" / f"predictions_{arm}.parquet")
    preds = {arm: pred, ref: predictions(ref), window: predictions(window)}
    annotations = load_all_annotations(pred.subject_id.unique())
    froc = out_dir / "froc"
    froc.mkdir(parents=True, exist_ok=True)
    searched = [(arm, "channels"), (window, "set2")]
    jobs = [(m, fs, p) for m, fs in searched for p in (MAJORITY, PUBLISHED)]
    done = Parallel(n_jobs=2)(delayed(_search)(preds[m], annotations, p) for m, _, p in jobs)
    selected, points = [], []
    for (m, fs, _), out in zip(jobs, done):
        selected += [{"model": m, "feature_set": fs, **r} for r in out["selected"]]
        points += [{"model": m, "feature_set": fs, **r} for r in out["points"]]
    pd.DataFrame(selected).to_csv(froc / "selected.csv", index=False)
    pd.DataFrame(points).to_csv(froc / "operating_points.csv", index=False)

    assigns = {}
    for p in (MAJORITY, PUBLISHED):
        for t in FA_TARGETS:
            assigns[arm, p.name, t] = load_assignments(froc, arm, "channels", p.name, t)["postprocessed"]
            assigns[window, p.name, t] = load_assignments(froc, window, "set2", p.name, t)["postprocessed"]
            assigns[ref, p.name, t] = selection(ref, p, t)
    subjects = np.sort(pred.subject_id.unique())
    res = run_comparisons([(arm, ref), (arm, window)], preds, assigns, annotations, subjects)
    write_tables(res, out_dir)
    v = verdict(FROZEN, res["comparison"], res["matched"], res["per_fold"], res["influence"], arm, ref, LABEL)
    v["frozen_sha256"] = digest
    (out_dir / "verdict.json").write_text(json.dumps(v, indent=2))
    m = res["matched"]
    cols = ["arm", "reference", "protocol", "fa_target", "exclusion", "fa_point", "fa_value", "sensitivity_arm",
            "sensitivity_ref", "d_sensitivity", "d_sensitivity_ci_low", "d_sensitivity_ci_high", "d_short",
            "d_short_ci_low", "d_long", "d_long_ci_low"]
    lines = [f"# {arm} (Direction 2)", "", f"**{LABEL}.**", "", "## Verdict", "", "```", json.dumps(v, indent=2), "```",
             "", "## Operating points", "", md_table(res["operating"]), "", "## Matched FA/h", "", md_table(m[cols]), "",
             "## Per fold", "", md_table(res["per_fold"]), "", "## Influence", "", md_table(res["influence"])]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(v, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["gates", "train", "evaluate"])
    parser.add_argument("--arm", default="LGBM-TB", choices=list(ARMS))
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "gates":
        rows = gate_rows()
        g = pd.DataFrame(rows)
        g.to_csv(args.out_dir / "gates.csv", index=False)
        print(g.to_string(index=False))
        if not g.passed.all():
            raise SystemExit("a gate failed")
    elif args.command == "train":
        train(args.arm, args.folds, args.out_dir)
    else:
        evaluate_arm(args.arm, args.out_dir)


if __name__ == "__main__":
    main()
