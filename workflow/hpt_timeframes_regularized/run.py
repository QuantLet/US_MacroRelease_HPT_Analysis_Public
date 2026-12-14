"""Pilot, train, and compare amplitude-regularized timeframe models."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import partial
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from hpt_timeframes import run as timeframe

OUTPUT = HERE / "runs"
PILOT_PERIODS = ("eurex_before_2021", "cme_from_2024_04")
PILOT_K = 4
DEFAULT_STRENGTH = 2.0


def prepare_runs(strength=DEFAULT_STRENGTH, *, pilot=False):
    from hpt_train_validation import sha256_file
    from hpt_timeframes_regularized import regularization

    venues = {venue: timeframe.load_venue(venue) for venue in ("EUREX", "CME")}
    experiment = []
    for period in timeframe.PERIODS:
        run = timeframe.prepare(period, venues[period.venue], 0.2, timeframe.DEFAULT_OUTPUT)
        baseline = run["directory"]
        if json.loads((baseline / "manifest.json").read_text()) != json.loads(json.dumps(run["manifest"])):
            raise RuntimeError(f"{period.name} baseline provenance differs from the current inputs")

        run["baseline"] = baseline
        if period.venue == "CME" and not pilot:
            run["directory"] = OUTPUT / period.name / baseline.name
            experiment.append(run)
            continue
        manifest = run["manifest"]
        baseline_key = manifest.pop("run_key")
        manifest["amplitude_regularization"] = {
            "strength": strength,
            "objective": "base objective + 0.5 * strength * sum(tau_k**2)",
            "objective_source_sha256": sha256_file(Path(regularization.__file__)),
            "baseline_run_key": baseline_key,
            "warm_start_source_sha256": hashlib.sha256(
                (inspect.getsource(read_warm_starts) + inspect.getsource(configure_engine)).encode()
            ).hexdigest(),
        }
        manifest["run_key"] = key = timeframe.manifest_key(manifest)
        run["directory"] = OUTPUT / period.name / key
        run["previous_directory"] = run["directory"] / "legacy"
        ns = run["ns"]
        ns["FIT"] = dict(ns["FIT"], amplitude_regularization=strength)
        run["configure_engine"] = partial(configure_engine, baseline=baseline)
        experiment.append(run)
    return experiment


def seed_unregularized_runs(runs):
    """Bring the exact completed CME fits and benchmark caches into the new run."""
    from hpt_train_validation import sha256_file

    for run in runs:
        if "amplitude_regularization" in run["manifest"]:
            continue
        source, target = run["baseline"], run["directory"]
        frozen = json.loads((source / "frozen_training.json").read_text())
        if not all((source / name).is_file() for name in (*timeframe.REPORTS, "result.json")):
            raise RuntimeError(f"Unregularized run is incomplete at {source}")
        if frozen["train_events"] != run["ns"]["EVENT_NAMES"]:
            raise RuntimeError(f"Unregularized training membership differs at {source}")
        if sha256_file(source / "final_fits.pkl") != frozen["fit_sha256"]:
            raise RuntimeError(f"Unregularized fit fingerprint differs at {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with tempfile.TemporaryDirectory(prefix=".copy-", dir=target.parent) as temporary:
                staged = Path(temporary) / target.name
                shutil.copytree(source, staged)
                os.rename(staged, target)
        for name in ("manifest.json", "final_fits.pkl", "test_scores.csv"):
            if sha256_file(source / name) != sha256_file(target / name):
                raise RuntimeError(f"Cached CME artifact differs from source at {target / name}")


def set_final_phase_counts(runs, phase_counts):
    """Keep the existing CV fits and give explicitly specified final fits their own run keys."""
    for run, k in zip(runs, phase_counts, strict=True):
        original = run["manifest"]
        if k not in run["ns"]["K_GRID"]:
            raise ValueError(f"{original['name']} has no CV candidate for K={k}")
        source = run["directory"]
        if "amplitude_regularization" not in original:
            source = run["baseline"]
        manifest = {name: value for name, value in original.items() if name != "run_key"}
        manifest["selection"] = dict(original["selection"], fixed_k=k,
                                     cv_source_run_key=original["run_key"])
        manifest["run_key"] = key = timeframe.manifest_key(manifest)
        run.update(manifest=manifest, directory=run["directory"].parent / key,
                   previous_directory=source, previous_manifest=original)


def read_warm_starts(baseline):
    """Index baseline training fits by task tag, start and exact training membership."""
    starts = {}
    pattern = re.compile(r"_(cv(?:whole|fold\d+)|final)_all_K\d+_")
    for path in sorted((baseline / "cache").glob("*.pkl")):
        if not pattern.search(path.name):
            continue
        with path.open("rb") as stream:
            fit = pickle.load(stream)
        key = fit["tag"], fit["start"], tuple(fit["names"])
        if key in starts:
            raise RuntimeError(f"More than one baseline start for {baseline.name}/{fit['tag']}")
        starts[key] = fit
    return starts


def configure_engine(ns, baseline):
    from hpt_timeframes_regularized.regularization import install_objective

    install_objective(ns, ns["FIT"]["amplitude_regularization"])
    starts = read_warm_starts(baseline)
    schedule = ns["run_tasks"]

    def warm_task(task):
        if task["kind"] != "fit":
            return task
        kw = task["kw"]
        previous = starts.get((kw["tag"], kw["start"], tuple(kw["names"])))
        if previous is None or previous["spec"] != kw["spec"]:
            return task
        return dict(task, kw=dict(kw, theta0=previous["x"]))

    def run_tasks(tasks, on_done=None, **kwargs):
        def follow(task, result):
            if on_done is None:
                return []
            return [warm_task(next_task) for next_task in (on_done(task, result) or [])]

        return schedule([warm_task(task) for task in tasks], on_done=follow, **kwargs)

    ns["run_tasks"] = run_tasks
    ns["best_of"] = partial(timeframe.best_gradient_fit, tolerance=ns["FIT"]["grad_tol"])


def pilot_path(strength):
    return OUTPUT / f"pilot_strength_{strength:g}.json"


def pilot_count_metrics(ns, scores, directory, observed):
    """Use each held-out event's fold fit to predict its population total."""
    import numpy as np
    import pandas as pd
    from scipy.special import ndtr

    predictions = {}
    for fold, events in scores.groupby("fold"):
        path, = (directory / "cache").glob(f"*_cvfold{fold}_all_K{PILOT_K}_warm_*.pkl")
        with path.open("rb") as stream:
            fit = pickle.load(stream)
        if set(events.index) & set(fit["names"]):
            raise RuntimeError("The fold used its validation events for training")
        decoded = ns["decode"](fit["x"], ns["spec_of"](fit))
        alpha, tau, cap = decoded["alpha"], decoded["tau"], ns["LOG_A_MAX"]
        safe_tau = np.where(tau > 0, tau, 1.0)
        means = np.exp(alpha + tau**2 / 2) * ndtr((cap - alpha - tau**2) / safe_tau)
        means += np.exp(cap) * ndtr((alpha - cap) / safe_tau)
        means = np.where(tau > 0, means, np.exp(np.minimum(alpha, cap)))
        predictions.update(dict.fromkeys(events.index, float(means.sum())))
    predicted = pd.Series(predictions).reindex(observed.index)
    if not np.isfinite(predicted).all():
        raise RuntimeError("Incomplete validation predictions for event totals")
    errors = predicted - observed
    return {"observed_mean": float(observed.mean()), "predicted_mean": float(predicted.mean()),
            "bias": float(errors.mean()), "mae": float(errors.abs().mean())}


def pilot_result(run, cv):
    import numpy as np
    import pandas as pd

    ns, directory = run["ns"], run["directory"]
    fit = cv["whole"]["all", PILOT_K]["fit"]
    scores = cv["scores"].query("K == @PILOT_K").set_index("event").sort_index()
    baseline_cv = next(path for path in run["baseline"].glob("cv_*") if path.is_dir())
    base = pd.read_csv(baseline_cv / f"scores_all_K{PILOT_K}.csv").set_index("event").sort_index()
    if not scores.index.equals(base.index) or not np.isfinite(scores[["log_score", "mc_se"]]).all().all():
        raise RuntimeError(f"{run['info']['period']} pilot scores are incomplete")
    delta = scores.log_score - base.log_score
    error = math.hypot(delta.std(ddof=1) * math.sqrt(len(delta)),
                       np.linalg.norm(scores.mc_se), np.linalg.norm(base.mc_se))
    with (baseline_cv / f"whole_set_all_K{PILOT_K}.pkl").open("rb") as stream:
        previous = pickle.load(stream)["fit"]
    spec = ns["spec_of"](fit)
    tau = ns["decode"](fit["x"], spec)["tau"]
    before = ns["decode"](previous["x"], spec)["tau"]
    tolerance = ns["FIT"]["grad_tol"]
    fold_passes = int(cv["fits"].query("K == @PILOT_K").grad_norm.le(tolerance).sum())
    observed = run["records"].query("partition == 'train'").set_index("event").trades
    regularized_counts = pilot_count_metrics(ns, scores, directory, observed)
    baseline_counts = pilot_count_metrics(ns, base, run["baseline"], observed)
    strength = ns["FIT"]["amplitude_regularization"]
    return {
        "period": run["info"]["period"], "run_key": directory.name, "K": PILOT_K,
        "whole_grad_norm": fit["grad_norm"], "fold_gradient_passes": fold_passes,
        "whole_min_ess": fit["min_ess"], "cv_score": float(scores.log_score.sum()),
        "cv_score_difference": float(delta.sum()), "paired_se": error,
        "tau_before": before.tolist(), "tau_after": tau.tolist(),
        "strength": strength, "penalty": float(0.5 * strength * (tau @ tau)),
        "counts": regularized_counts, "baseline_counts": baseline_counts,
        "passed": bool(fit["grad_norm"] <= tolerance and fold_passes >= timeframe.MIN_CONVERGED_FOLDS),
    }


def run_pilot(runs, workers):
    from hpt_train_validation import atomic_json

    selected = [dict(run, ns=dict(run["ns"], K_GRID=[PILOT_K]))
                for run in runs if run["info"]["period"] in PILOT_PERIODS]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for run in selected:
            run["directory"].mkdir(parents=True, exist_ok=True)
            atomic_json(run["directory"].parent / "latest.json", {"run_key": run["directory"].name})
            timeframe.save_status(run["directory"], "queued")
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(timeframe.train_and_test, run, workers, cv_only=True) for run in selected]
            results = [pilot_result(run, future.result()) for run, future in zip(selected, futures)]
        atomic_json(pilot_path(runs[0]["ns"]["FIT"]["amplitude_regularization"]), results)
    for result in results:
        print(f"Pilot {result['period']}: {result['fold_gradient_passes']} passing folds, "
              f"gradient {result['whole_grad_norm']:.2g}, score change {result['cv_score_difference']:+.2f} "
              f"± {result['paired_se']:.2f}, count bias {result['counts']['bias']:+.1f}, "
              f"count MAE {result['counts']['mae']:.1f}, passed={result['passed']}", flush=True)
    if not all(result["passed"] for result in results):
        raise RuntimeError("Full run requires both K=4 pilots to pass the gradient gate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pilot", "run", "status", "benchmarks", "report"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--strength", type=float, default=DEFAULT_STRENGTH)
    parser.add_argument("--final-k", type=int, nargs=len(timeframe.PERIODS), metavar="K",
                        help="Final phase counts in order: early Eurex, later Eurex, early CME, later CME")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not math.isfinite(args.strength) or args.strength <= 0:
        parser.error("--strength must be positive and finite")
    if args.final_k and args.action not in ("run", "benchmarks"):
        parser.error("--final-k is supported for run and benchmarks")
    if args.action == "status":
        timeframe.show_status(timeframe.PERIODS, OUTPUT, args.watch)
        return
    timeframe.configure_runtime()
    if args.action == "report":
        from hpt_timeframes_regularized.report import execute_report
        execute_report()
        return
    runs = prepare_runs(args.strength, pilot=args.action == "pilot")
    if args.action == "pilot":
        run_pilot(runs, args.workers)
    if args.action == "run":
        path = pilot_path(args.strength)
        if not path.is_file():
            raise RuntimeError("Run and review the K=4 count calibration pilots before full fitting")
        results = json.loads(path.read_text())
        expected = next(run["manifest"]["run_key"] for run in runs if run["info"]["period"] == PILOT_PERIODS[0])
        if not any(result["run_key"] == expected and result["passed"] for result in results):
            raise RuntimeError("Run the Eurex K=4 pilot for the current specification before full fitting")
        if args.final_k:
            set_final_phase_counts(runs, args.final_k)
        else:
            seed_unregularized_runs(runs)
        timeframe.run_all(runs, args.workers, OUTPUT)
        # Joblib Parallel must start without the fit scheduler's reusable loky pool.
        command = [
            sys.executable, str(HERE / "run.py"), "benchmarks",
            "--strength", str(args.strength), "--workers", str(min(args.workers, 8)),
        ]
        if args.final_k:
            command.extend(["--final-k", *map(str, args.final_k)])
        subprocess.run(command, check=True)
        from hpt_timeframes_regularized.report import execute_report
        execute_report()
    if args.action == "benchmarks":
        from hpt_timeframes.benchmarks import run_benchmarks
        if args.final_k:
            set_final_phase_counts(runs, args.final_k)
        run_benchmarks(runs, min(args.workers, 8), OUTPUT)


if __name__ == "__main__":
    main()
