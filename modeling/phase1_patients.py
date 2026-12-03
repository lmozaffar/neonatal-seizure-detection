"""Phase 1: event-level results per patient and per fold, and how much they vary. Descriptive.

    .venv/bin/python -m modeling.phase1_patients                  # ConvLSTM, SVC, RF on set 2
    .venv/bin/python -m modeling.phase1_patients --n-boot 500

Needs results/phase1/froc/selected.csv (python -m modeling.phase1_froc). Each
held-out fold uses its own (configuration, threshold), chosen on the other folds,
for every model, protocol (modeling.protocols), FA/h target and method
(baseline = no postprocessing, postprocessed).

Per patient: evaluable hours (all, and without expert disagreement), events,
detected events, false alarms under the protocol's definition and our strict one,
FA/h under the protocol's denominator, median latency.

Spread (dispersion.csv), per model, protocol, target and method:
  pooled sensitivity and FA/h with 95% patient-bootstrap intervals: patients are
  resampled with replacement (all of a patient's events, false alarms and hours
  together), --n-boot resamples, NumPy seed 0; the interval is the 2.5-97.5
  percentiles of the pooled ratios;
  per-patient sensitivity over seizure patients (median, IQR), seizure patients
  with no detected event, share of missed events and of false alarms in the 5
  patients with the most; patients with any false alarm;
  per-fold sensitivity and FA/h range (per_fold.csv has the rows).

Outputs in --out-dir (default results/phase1/patients/):
  per_patient.csv, per_fold.csv, dispersion.csv, patients.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from modeling.common import RESULTS_DIR
from modeling.events import DEFAULT_MODELS, load_all_annotations, match
from modeling.phase1_froc import METHODS, OUT_DIR as FROC_DIR, load_assignments, protocol_timelines
from modeling.protocols import PROTOCOLS, Protocol

OUT_DIR = RESULTS_DIR / "phase1" / "patients"
N_BOOT = 2000
SEED = 0


def patient_rows(timelines: dict, events: pd.DataFrame, assignment: dict, protocol: Protocol) -> pd.DataFrame:
    """One row per subject of the assigned folds at its fold's (configuration, threshold)."""
    rows = []
    for fold, (cfg, threshold) in assignment.items():
        tl = timelines[cfg.smooth].subset(timelines[cfg.smooth].fold == fold)
        m = match(tl, threshold, len(events), cfg.min_duration_s, cfg.merge_gap_s)
        subjects = np.unique(tl.subject_id)
        sec = pd.DataFrame({"subject_id": tl.subject_id, "evaluable": tl.evaluable,
                            "agreed": tl.evaluable & ~tl.ambiguous})
        hours = sec.groupby("subject_id")[["evaluable", "agreed"]].sum().reindex(subjects) / 3600
        fa = m["det_n_events"] == 0
        det = pd.DataFrame({"subject_id": tl.subject_id[m["det_start"]], "strict": fa,
                            "lenient": fa & ~m["det_ambiguous"]})
        det = det.groupby("subject_id")[["strict", "lenient"]].sum().reindex(subjects, fill_value=0)
        ev = events[(events.fold == fold) & (events.evaluable_s > 0)].assign(
            detected=lambda e: m["event_detected"][e.index],
            latency_s=lambda e: np.maximum(0, m["event_alarm_s"][e.index] - e.start_s))
        n_ev = ev.groupby("subject_id").size().reindex(subjects, fill_value=0)
        n_det = ev.groupby("subject_id").detected.sum().reindex(subjects, fill_value=0)
        lat = ev[ev.detected].groupby("subject_id").latency_s.median().reindex(subjects)
        out = pd.DataFrame({"subject_id": subjects, "fold": fold, "config": cfg.name, "threshold": threshold,
                            "hours": hours.evaluable.to_numpy(), "hours_agreed": hours.agreed.to_numpy(),
                            "n_events": n_ev.to_numpy(), "n_detected": n_det.to_numpy().astype(int),
                            "n_false_alarms": det.strict.to_numpy().astype(int),
                            "n_false_alarms_lenient": det.lenient.to_numpy().astype(int),
                            "latency_median_s": lat.to_numpy()})
        rows.append(out)
    out = pd.concat(rows, ignore_index=True)
    out["n_missed"] = out.n_events - out.n_detected
    out["sensitivity"] = out.n_detected / out.n_events.where(out.n_events > 0)
    out["n_false_alarms_protocol"] = out.n_false_alarms_lenient if protocol.fa_lenient else out.n_false_alarms
    out["hours_protocol"] = out.hours_agreed if protocol.hours_agreed else out.hours
    out["fa_per_h_protocol"] = out.n_false_alarms_protocol / out.hours_protocol
    return out


def bootstrap_ci(p: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """95% patient-bootstrap intervals of pooled sensitivity and protocol FA/h."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(p), size=(n_boot, len(p)))
    cols = {c: p[c].to_numpy(float) for c in ["n_detected", "n_events", "n_false_alarms_protocol", "hours_protocol"]}
    s = {c: v[idx].sum(axis=1) for c, v in cols.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        sens = s["n_detected"] / s["n_events"]
        fa = s["n_false_alarms_protocol"] / s["hours_protocol"]
    lo_s, hi_s = np.nanpercentile(sens, [2.5, 97.5])
    lo_f, hi_f = np.nanpercentile(fa, [2.5, 97.5])
    return {"sensitivity_ci_low": lo_s, "sensitivity_ci_high": hi_s, "fa_per_h_ci_low": lo_f, "fa_per_h_ci_high": hi_f}


def _top_share(values, k=5) -> float:
    v = np.sort(np.asarray(values, float))[::-1]
    return float(v[:k].sum() / v.sum()) if v.sum() else np.nan


def per_fold(p: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "protocol", "fa_target", "method", "fold"]
    f = p.groupby(keys)[["n_events", "n_detected", "n_false_alarms_protocol", "hours_protocol"]].sum().reset_index()
    f["n_seizure_patients"] = p[p.n_events > 0].groupby(keys).size().reindex(pd.MultiIndex.from_frame(f[keys]),
                                                                             fill_value=0).to_numpy()
    f["sensitivity"] = f.n_detected / f.n_events
    f["fa_per_h_protocol"] = f.n_false_alarms_protocol / f.hours_protocol
    return f


def dispersion(p: pd.DataFrame, folds: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    keys = ["model", "protocol", "fa_target", "method"]
    rows = []
    for k, g in p.groupby(keys, sort=False):
        sz = g[g.n_events > 0]
        f = folds.set_index(keys).loc[k]
        rows.append({**dict(zip(keys, k)), "n_patients": len(g), "n_seizure_patients": len(sz),
                     "n_events": int(g.n_events.sum()), "n_detected": int(g.n_detected.sum()),
                     "sensitivity": g.n_detected.sum() / g.n_events.sum(),
                     "fa_per_h_protocol": g.n_false_alarms_protocol.sum() / g.hours_protocol.sum(),
                     **bootstrap_ci(g, n_boot),
                     "patient_sensitivity_median": sz.sensitivity.median(),
                     "patient_sensitivity_q25": sz.sensitivity.quantile(0.25),
                     "patient_sensitivity_q75": sz.sensitivity.quantile(0.75),
                     "seizure_patients_none_detected": int((sz.n_detected == 0).sum()),
                     "seizure_patients_all_detected": int((sz.n_detected == sz.n_events).sum()),
                     "top5_share_of_missed": _top_share(g.n_missed), "top5_share_of_events": _top_share(g.n_events),
                     "top5_share_of_false_alarms": _top_share(g.n_false_alarms_protocol),
                     "patients_with_false_alarms": int((g.n_false_alarms_protocol > 0).sum()),
                     "fold_sensitivity_min": f.sensitivity.min(), "fold_sensitivity_max": f.sensitivity.max(),
                     "fold_fa_per_h_min": f.fa_per_h_protocol.min(), "fold_fa_per_h_max": f.fa_per_h_protocol.max()})
    return pd.DataFrame(rows)


def plot_patients(p: pd.DataFrame, models, out_path: Path, protocol="majority", fa_target=1.0) -> None:
    """Per model: each seizure patient's sensitivity against its number of events, coloured by fold."""
    from modeling.error_analysis import _figure, _save
    from modeling.events import COLORS
    from modeling.plot_results import SURFACE, TEXT

    plt, fig, axes = _figure(len(models), width=4.6)
    for ax, model in zip(axes, models):
        g = p[(p.model == model) & (p.protocol == protocol) & np.isclose(p.fa_target, fa_target)
              & (p.method == "postprocessed") & (p.n_events > 0)]
        for fold, gf in g.groupby("fold"):
            ax.scatter(gf.n_events, 100 * gf.sensitivity, s=36, color=COLORS[int(fold)], label=f"fold {fold}",
                       edgecolor=SURFACE, linewidth=0.8, zorder=3)
        pooled = g.n_detected.sum() / g.n_events.sum()
        ax.axhline(100 * pooled, color=TEXT, linewidth=1, linestyle="--", zorder=2)
        ax.set_xscale("log")
        ax.set_ylim(-5, 105)
        ax.set_xlabel("Reference events in the patient (log scale)", color=TEXT)
        ax.set_title(f"{model}: pooled {100 * pooled:.0f}%", color=TEXT, loc="left", fontsize=11)
    axes[0].set_ylabel("Patient's events detected (%)", color=TEXT)
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8, labelcolor=TEXT)
    _save(plt, fig, out_path, f"Seizure patients, postprocessed operating point chosen on other folds for "
          f"<= {fa_target:g} FA/h, {protocol} protocol. Dashed: pooled sensitivity.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--feature-set", default="set2")
    parser.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    parser.add_argument("--fa-targets", type=float, nargs="+", default=[1.0, 0.5])
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--in-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--froc-dir", type=Path, default=FROC_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    annotations, rows = {}, []
    for model in args.models:
        pred = pd.read_parquet(args.in_dir / f"predictions_{model}_{args.feature_set}.parquet")
        annotations.update(load_all_annotations(set(pred.subject_id.unique()) - set(annotations)))
        for name in args.protocols:
            points = {t: load_assignments(args.froc_dir, model, args.feature_set, name, t) for t in args.fa_targets}
            smoothings = {c.smooth for p in points.values() for a in p.values() for c, _ in a.values()}
            timelines, events = protocol_timelines(pred, annotations, PROTOCOLS[name], smoothings)
            for target, p in points.items():
                for method in METHODS:
                    rows.append(patient_rows(timelines, events, p[method], PROTOCOLS[name])
                                .assign(model=model, feature_set=args.feature_set, protocol=name,
                                        fa_target=target, method=method))

    front = ["model", "feature_set", "protocol", "fa_target", "method"]
    p = pd.concat(rows, ignore_index=True)
    p = p[front + [c for c in p if c not in front]]
    folds = per_fold(p)
    disp = dispersion(p, folds, args.n_boot)
    p.to_csv(args.out_dir / "per_patient.csv", index=False)
    folds.to_csv(args.out_dir / "per_fold.csv", index=False)
    disp.to_csv(args.out_dir / "dispersion.csv", index=False)
    plot_patients(p, args.models, args.out_dir / "patients.png")

    show = ["model", "protocol", "method", "sensitivity", "sensitivity_ci_low", "sensitivity_ci_high",
            "fa_per_h_protocol", "fa_per_h_ci_low", "fa_per_h_ci_high", "patient_sensitivity_median",
            "seizure_patients_none_detected", "n_seizure_patients", "top5_share_of_missed",
            "fold_sensitivity_min", "fold_sensitivity_max"]
    print("\n" + disp[np.isclose(disp.fa_target, 1.0)][show].round(3).to_string(index=False))
    print(f"\nsaved {args.out_dir}")


if __name__ == "__main__":
    main()
