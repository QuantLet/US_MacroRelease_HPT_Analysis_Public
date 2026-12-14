"""Refit the top-15 Eurex models and compare them with frozen training benchmarks."""

import argparse
from functools import partial
import hashlib
import inspect
import json
from pathlib import Path
import pickle
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
WORKFLOW = ROOT / "workflow"
SOURCE_MODELS = ROOT / "inputs" / "original_model"
sys.path.insert(0, str(WORKFLOW))

from hpt_timeframes import run as timeframe


OUTPUT = WORKFLOW / "hpt_timeframes_regularized" / "runs"


def configure_engine(namespace, original):
    from hpt_timeframes_regularized.regularization import install_objective

    install_objective(namespace, namespace["FIT"]["amplitude_regularization"])
    starts = {}
    for path in (original / "cv_whole").glob("whole_set_all_K*.pkl"):
        with path.open("rb") as stream:
            fit = pickle.load(stream)["fit"]
        if fit.get("error"):
            continue
        k = int(path.stem.rsplit("K", 1)[-1])
        key = (k, "cv")
        starts[key] = fit
    with (original / "final_fits.pkl").open("rb") as stream:
        final = pickle.load(stream)["all"]
    starts[(final["spec"]["K"], "final")] = final
    schedule = namespace["run_tasks"]

    def warm_start(task):
        if task["kind"] != "fit":
            return task
        kw = task["kw"]
        kind = "cv" if kw["tag"].startswith("cvfull_") else "final" if kw["tag"].startswith("final_") else ""
        if kw["start"] != 0 or not kind:
            return task
        previous = starts.get((kw["spec"]["K"], kind))
        if previous is None or previous["spec"] != kw["spec"]:
            return task
        return dict(task, kw=dict(kw, theta0=previous["x"]))

    def run_tasks(tasks, on_done=None, **kwargs):
        def follow(task, result):
            return [warm_start(job) for job in (on_done(task, result) or [])] if on_done else []

        return schedule([warm_start(task) for task in tasks], on_done=follow, **kwargs)

    namespace["run_tasks"] = run_tasks
    namespace["best_of"] = partial(timeframe.best_gradient_fit, tolerance=namespace["FIT"]["grad_tol"])


def configure_six_phase_engine(namespace, original):
    configure_engine(namespace, original)
    with (original / "cv_whole" / "whole_set_all_K6.pkl").open("rb") as stream:
        archived = pickle.load(stream)["fit"]
    schedule = namespace["run_tasks"]

    def run_tasks(tasks, **kwargs):
        if kwargs.get("label") == "final":
            for task in tasks:
                fit = task["kw"]
                if fit["tag"] == "final_all_K6" and fit["start"] == 0:
                    if archived.get("error") or archived["spec"] != fit["spec"]:
                        raise ValueError("The archived six-phase warm start has a different specification")
                    fit["theta0"] = archived["x"]
        return schedule(tasks, **kwargs)

    namespace["run_tasks"] = run_tasks


def best_stable_final(results, tolerance):
    stable = [fit for fit in results if fit.get("converged") and fit["grad_norm"] <= tolerance]
    return timeframe.best_gradient_fit(stable or results, tolerance)


def load_runs():
    from hpt_timeframes_regularized import regularization
    from hpt_train_validation import sha256_file

    definitions = json.loads((ROOT / "inputs" / "top15_definitions.json").read_text())
    venues = {venue: timeframe.load_venue(venue) for venue in ("EUREX", "CME")}
    runs = []
    for period in timeframe.PERIODS:
        if period.venue == "CME":
            run = timeframe.prepare(period, venues[period.venue], .2, OUTPUT)
            directory = OUTPUT / period.name
            key = json.loads((directory / "latest.json").read_text())["run_key"]
            run["directory"] = directory / key
            saved = json.loads((run["directory"] / "manifest.json").read_text())
            for field in ("source_cells_sha256", "input_sha256", "test_start", "name", "runtime"):
                if saved[field] != run["manifest"][field]:
                    raise ValueError(f"Bundled CME checkpoint differs: {period.name}/{field}")
            run["manifest"] = saved
        else:
            original = SOURCE_MODELS / period.name
            old = json.loads((original / "manifest.json").read_text())
            definition = definitions[period.name]
            ns, code, provenance = venues[period.venue]
            ns = dict(ns)
            ns["FIT"] = dict(ns["FIT"], amplitude_regularization=old["amplitude_regularization"]["strength"],
                             cv_maxiter=180)
            ns["STAGES"] = dict(ns["STAGES"], cv=[("cv", 256, 1.0, 0)])
            ns["N_STARTS_CVFULL"] = 1
            # Two high-precision starts: the newly fitted CV optimum and the archived full-instrument fit.
            ns["N_STARTS_FINAL"] = 1
            run = timeframe.prepare(period, (ns, code, provenance), .2, OUTPUT,
                                    fixed_test_start=definition["test_start"])
            manifest = run["manifest"]
            manifest.pop("run_key")
            manifest["selection"] = dict(manifest["selection"], fixed_k=old["selection"]["fixed_k"])
            manifest["product_universe"] = definition
            manifest["amplitude_regularization"] = {
                "strength": ns["FIT"]["amplitude_regularization"],
                "objective": "base objective + 0.5 * strength * sum(tau_k**2)",
                "objective_source_sha256": sha256_file(Path(regularization.__file__)),
                "warm_start_source_sha256": hashlib.sha256(inspect.getsource(configure_engine).encode()).hexdigest(),
                "original_model_run_key": old["run_key"],
            }
            manifest["run_key"] = key = timeframe.manifest_key(manifest)
            run["directory"] = OUTPUT / period.name / key
            run["configure_engine"] = partial(configure_engine, original=original)
            if period.name == "eurex_before_2021":
                previous = run["directory"]
                previous_manifest = manifest
                manifest = dict(manifest)
                del manifest["run_key"]
                manifest["selection"] = dict(previous_manifest["selection"], fixed_k=6,
                                             cv_source_run_key=key, final_start_preference="strict_convergence")
                manifest["amplitude_regularization"] = dict(
                    previous_manifest["amplitude_regularization"],
                    final_warm_start_source_sha256=sha256_file(original / "cv_whole" / "whole_set_all_K6.pkl"),
                )
                manifest["run_key"] = key = timeframe.manifest_key(manifest)
                run.update(manifest=manifest, directory=previous.parent / key,
                           previous_directory=previous, previous_manifest=previous_manifest,
                           configure_engine=partial(configure_six_phase_engine, original=original),
                           final_selector=best_stable_final)
        runs.append(run)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "benchmarks", "report", "status"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    timeframe.configure_runtime()

    if args.action == "status":
        timeframe.show_status(timeframe.PERIODS, OUTPUT, args.watch)
        return
    if args.action == "report":
        from hpt_timeframes_regularized.report import execute_report
        execute_report()
        return
    runs = load_runs()
    if args.action == "plan":
        for run in runs:
            print(run["info"], run["manifest"]["run_key"])
    if args.action == "run":
        timeframe.run_all(runs, args.workers, OUTPUT)
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "benchmarks",
                        "--workers", str(min(args.workers, 6))], check=True)
        from hpt_timeframes_regularized.report import execute_report
        execute_report()
    if args.action == "benchmarks":
        from hpt_timeframes.benchmarks import run_benchmarks
        run_benchmarks(runs, args.workers, OUTPUT)


if __name__ == "__main__":
    main()
