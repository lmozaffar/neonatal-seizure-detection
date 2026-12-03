"""Cross-fitted selections at additional FA/h targets, reusing one threshold sweep per model and reference.

    .venv/bin/python -m modeling.operating_point_search --n-jobs 3

EXPLORATORY operating points. The selection protocol is unchanged: modeling.phase1_froc.run_model sweeps the
postprocessing grid (64 configurations) over every threshold on every fold ONCE per model and reference, and its
choose() then selects, per held-out fold and on the other four folds only, each FA/h target from that sweep. A0's
sweep is already saved (results/phase1/froc/fold_curves.parquet, model "SVC"), so A0 only re-runs choose().

Targets: 0.25, 0.5, 1, 1.25, 1.5, 1.75 FA/h, majority and published references; models A0, C1, T-BD, T-B, LGBM-TB.
Gate (required before anything else is written): the re-selected 0.5 and 1 FA/h selections must equal every model's
saved selection exactly (configuration and threshold per fold). Existing result files are not modified.

Outputs in results/operating_points/: gate.csv, selected.csv, operating_points.csv, fold_curves_<model>.parquet,
manifest.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modeling.common import RESULTS_DIR
from modeling.events import load_all_annotations, postprocess_grid
from modeling.final_evaluation import MODELS, git_head, predictions, selection
from modeling.phase1_froc import choose, run_model
from modeling.protocols import MAJORITY, PUBLISHED

OUT = RESULTS_DIR / "operating_points"
TARGETS = (0.25, 0.5, 1.0, 1.25, 1.5, 1.75)
SAVED_TARGETS = (0.5, 1.0)
PROTOCOLS = {"majority": MAJORITY, "published": PUBLISHED}


def _sweep(model: str, protocol_name: str) -> tuple[str, str, dict]:
    pred = predictions(model)
    annotations = load_all_annotations(pred.subject_id.unique())
    return model, protocol_name, run_model(pred, annotations, [PROTOCOLS[protocol_name]], postprocess_grid(), TARGETS)


def a0_selected() -> tuple[list[dict], pd.DataFrame]:
    fc = pd.read_parquet(RESULTS_DIR / "phase1" / "froc" / "fold_curves.parquet")
    fc = fc[fc.model == "SVC"]
    rows = []
    for name, protocol in PROTOCOLS.items():
        f = fc[fc.protocol == name].drop(columns=["protocol", "model", "feature_set"])
        for target in TARGETS:
            _, sel = choose(f, postprocess_grid(), protocol, target)
            rows += [{"model": "A0", **r, "protocol": name} for r in sel]
    return rows, fc


def gate_rows(selected: pd.DataFrame) -> list[dict]:
    rows = []
    for model in MODELS:
        for name, protocol in PROTOCOLS.items():
            for target in SAVED_TARGETS:
                saved = selection(model, protocol, target)
                new = selected[(selected.model == model) & (selected.protocol == name) & np.isclose(selected.fa_target, target)
                               & (selected.method == "postprocessed")]
                for fold, (cfg, thr) in saved.items():
                    r = new[new.fold == fold]
                    ok = len(r) == 1 and (int(r.smooth.iloc[0]), int(r.min_duration_s.iloc[0]), int(r.merge_gap_s.iloc[0])) == \
                        (cfg.smooth, cfg.min_duration_s, cfg.merge_gap_s) and np.isclose(float(r.threshold.iloc[0]), thr, rtol=0, atol=1e-12)
                    rows.append({"model": model, "protocol": name, "fa_target": target, "fold": fold,
                                 "saved": f"{cfg.name}, {thr:.6g}",
                                 "here": f"{r.config.iloc[0]}, {float(r.threshold.iloc[0]):.6g}" if len(r) else "missing",
                                 "passed": bool(ok)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-jobs", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(m, p) for m in MODELS if m != "A0" for p in PROTOCOLS]
    done = Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(_sweep)(m, p) for m, p in jobs)
    selected, points, curves = [], [], {}
    for model, name, out in done:
        selected += [{"model": model, **r} for r in out["selected"]]
        points += [{"model": model, **r} for r in out["points"]]
        curves.setdefault(model, []).append(pd.concat(out["fold_curves"]))
    a0_rows, a0_fc = a0_selected()
    selected += a0_rows
    selected = pd.DataFrame(selected)
    gate = pd.DataFrame(gate_rows(selected))
    gate.to_csv(OUT / "gate.csv", index=False)
    print(gate.passed.value_counts().to_dict(), flush=True)
    if not gate.passed.all():
        print(gate[~gate.passed].to_string(index=False))
        raise SystemExit("saved 0.5 / 1 FA/h selections not reproduced; nothing else written")
    selected.to_csv(OUT / "selected.csv", index=False)
    pd.DataFrame(points).to_csv(OUT / "operating_points.csv", index=False)
    for model, parts in curves.items():
        pd.concat(parts).to_parquet(OUT / f"fold_curves_{model}.parquet", index=False)
    (OUT / "manifest.json").write_text(json.dumps({
        "git_head": git_head(), "targets": TARGETS, "models": list(MODELS), "configs": len(postprocess_grid()),
        "procedure": "modeling.phase1_froc.run_model / choose, unchanged; A0 from results/phase1/froc/fold_curves.parquet",
        "minutes": round((time.time() - t0) / 60, 1)}, indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
