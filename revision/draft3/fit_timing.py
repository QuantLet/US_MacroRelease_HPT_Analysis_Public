"""Refit the existing conditional timing specification for Draft 3."""
import argparse
import hashlib
import json
from pathlib import Path
from functools import partial

import numpy as np
import pandas as pd

from samples import ROOT, raw_events, rankings
from hpt_timeframes import run as timeframe
from hpt_timeframes_regularized import regularization
from hpt_train_validation import atomic_json
from prepare_inputs import event_name, filter_event

CME_DIR = ROOT / "CME_Pooled_80_20"
import sys
sys.path.insert(0, str(CME_DIR))
from run_pooled_cme import prepare as prepare_cme, install_shape, plot_shape_cv, select_by_shape
from refit_models import configure_engine, best_stable_final


def eurex(output):
    ns, code, provenance = timeframe.load_venue("EUREX")
    ranks, _, _ = rankings()
    products = set(ranks.loc[ranks.selected, "product"])
    delays = {}
    for event in raw_events("EUREX"):
        filter_event(event, products)
        if len(event.reactions) < ns["MIN_REACTIONS"]:
            continue
        values = np.array([int(t.t3a) - int(event.timestamp) for t in event.reactions], dtype=np.int64)
        values = values[(values > 0) & (values <= 100_000_000)] / 1000
        if len(values):
            delays[event_name(event)] = values
    names = sorted(delays)
    ns.update(
        EVENT_NAMES=names, delays_by_event=delays,
        Y_ALL=np.stack([np.histogram(delays[name], bins=ns["EDGES"])[0] for name in names]),
        FIT=dict(ns["FIT"], amplitude_regularization=2.0, cv_maxiter=180),
        STAGES=dict(ns["STAGES"], cv=[("cv", 256, 1.0, 0)]),
        N_STARTS_CVFULL=1, N_STARTS_FINAL=1,
    )
    existing = ROOT / "workflow/hpt_timeframes_regularized/runs/eurex_before_2021/1c760e98061ab8e1"
    before = next(p for p in timeframe.PERIODS if p.name == "eurex_before_2021")
    early = timeframe.prepare(before, (ns, code, provenance), .2, output, fixed_test_start="2020-03-04")
    reference = pd.read_csv(existing / "split_events.csv").sort_values("event").reset_index(drop=True)
    observed = early["records"].sort_values("event").reset_index(drop=True).copy()
    observed["date"] = observed.date.dt.strftime("%Y-%m-%d")
    pd.testing.assert_frame_equal(reference[observed.columns], observed)
    old_ns, _, _ = timeframe.load_venue("EUREX")
    for name in observed.event:
        np.testing.assert_array_equal(np.sort(delays[name]), np.sort(old_ns["delays_by_event"][name]))
    print("Early Eurex timing input verified identical at individual delays.", flush=True)
    period = next(p for p in timeframe.PERIODS if p.name == "eurex_from_2021")
    run = timeframe.prepare(period, (ns, code, provenance), .2, output, fixed_test_start="2024-12-02")

    def configure(namespace):
        source = ROOT / "inputs/original_model/eurex_from_2021"
        configure_engine(namespace, source)
        install_shape(namespace)

    run.update(configure_engine=configure, final_selector=best_stable_final)
    run["manifest"]["product_universe"] = sorted(products)
    run["manifest"]["raw_input_sha256"] = hashlib.sha256(
        (ROOT / "inputs/economic_event_reactions_100ms.pickle").read_bytes()
    ).hexdigest()
    return run


def cme():
    run = prepare_cme()
    ns = run["ns"]
    ns["FIT"] = dict(ns["FIT"], amplitude_regularization=2.0)
    run["manifest"]["settings"]["FIT"] = ns["FIT"]
    run["manifest"]["settings"]["STAGES"] = ns["STAGES"]
    def configure(namespace):
        regularization.install_objective(namespace, 2.0)
        install_shape(namespace)
    run.update(configure_engine=configure, final_selector=best_stable_final)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    timeframe.configure_runtime()
    runs = [eurex(args.output), cme()]
    for run in runs:
        manifest = run["manifest"]
        manifest["selection"].pop("fixed_k", None)
        manifest["selection"].update(
            objective="mean announcement-level conditional timing score",
            rule="highest score with at least two passing folds", one_se=False,
        )
        manifest["amplitude_regularization"] = {"strength": 2.0, "penalty": "sum(tau**2)"}
        manifest["draft3_driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        manifest.pop("run_key")
        key = manifest["run_key"] = timeframe.manifest_key(manifest)
        run["directory"] = args.output / manifest["name"] / key
        print(run["info"], flush=True)
    if args.audit_only:
        return
    timeframe.select_k = select_by_shape
    timeframe.plot_cv = plot_shape_cv
    timeframe.run_all(runs, args.workers, args.output)
    for run in runs:
        ns = run["ns"]
        fit = ns["final_fits"]["all"]
        profile = ns["gamma_predictive_shape"](fit["x"], fit["spec"])
        widths = np.diff(ns["EDGES"])
        train, test = ns["Y_ALL"], run["test_counts"]
        pd.DataFrame({
            "lower_us": ns["EDGES"][:-1], "upper_us": ns["EDGES"][1:],
            "fitted_probability": profile,
            "training_probability": train.sum(axis=0)/train.sum(),
            "heldout_probability": test.sum(axis=0)/test.sum(),
        }).to_csv(run["directory"] / "conditional_profile.csv", index=False)
        score = test @ np.log2(profile / (widths / widths.sum()))
        atomic_json(run["directory"] / "conditional_scores.json", {
            "pooled_bits": float(score.sum() / test.sum()),
            "announcement_bits": float(np.mean(score / test.sum(axis=1))),
        })


if __name__ == "__main__":
    main()
