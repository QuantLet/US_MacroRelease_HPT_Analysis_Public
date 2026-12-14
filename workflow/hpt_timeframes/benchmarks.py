"""Training-only benchmark fits and frozen held-out comparisons by timeframe."""

import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from hpt_train_validation import (
    BENCH_SOURCE, atomic_json, atomic_pickle, execute, fit_benchmark_task,
    read_cells, sha256_file, source_cell, validation_tables,
)
from hpt_timeframes.run import PROJECT, manifest_key, run_is_active, save_status


MODEL_NAME = "multiphase_gengamma"
BENCHMARK_NAMES = {
    "poisson_homogeneous", "powerlaw_omori", "hawkes", "acd_weibull",
    "mixture_exponentials", "single_gamma",
}
LABELS = {
    MODEL_NAME: "Generalized Gamma",
    "poisson_homogeneous": "Constant rate",
    "powerlaw_omori": "Omori power law",
    "hawkes": "Hawkes",
    "acd_weibull": "Weibull ACD",
    "mixture_exponentials": "Exponential mixture",
    "single_gamma": "Single gamma",
}


def atomic_csv(path, table):
    temporary = path.with_suffix(".csv.tmp")
    table.to_csv(temporary, index=False)
    os.replace(temporary, path)


def benchmark_context(run):
    """Load exactly the existing benchmark implementations with training inputs."""
    cells = read_cells(PROJECT / BENCH_SOURCE)
    config = ast.parse(source_cell(cells, "Configuration"))
    end = next(i for i, node in enumerate(config.body) if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "RUN_DIR"
                       for target in node.targets))
    definitions = [(title, code) for title, code in cells
                   if title.startswith(("Evaluation framework", "Benchmark"))]
    ns = {"__name__": "__main__", "print": lambda *args, **kwargs: None}
    execute(ast.Module(body=config.body[:end], type_ignores=[]), ns, "<benchmark imports>")
    engine = run["ns"]
    ns.update({name: engine[name] for name in ("EDGES", "LN_EDGES", "EVENT_NAMES", "Y_ALL", "delays_by_event")})
    ns["BIN_WIDTHS"] = np.diff(engine["EDGES"])
    for title, code in definitions:
        execute(code, ns, f"<{BENCH_SOURCE}: {title}>")
    if set(ns["BENCHMARKS"]) != BENCHMARK_NAMES:
        raise RuntimeError("Expected all six source benchmark implementations")
    if ns["CV_SEED"] != engine["FIT"]["seed"] or not np.array_equal(ns["EDGES"], engine["EDGES"]):
        raise RuntimeError("Benchmark settings and model data grid differ")
    provenance = {
        "protocol": "timeframe-benchmarks-v1", "model_run_key": run["manifest"]["run_key"],
        "source_cells_sha256": {
            title: hashlib.sha256(code.encode()).hexdigest() for title, code in definitions
        },
        "configuration_sha256": hashlib.sha256(ast.unparse(config).encode()).hexdigest(),
        "input_sha256": run["manifest"]["input_sha256"], "runtime": run["manifest"]["runtime"],
        "train_names": engine["EVENT_NAMES"], "test_names": run["test"].event.tolist(),
        "counts_sha256": hashlib.sha256(engine["Y_ALL"].tobytes()).hexdigest(),
        "edges_sha256": hashlib.sha256(engine["EDGES"].tobytes()).hexdigest(),
    }
    directory = run["directory"] / "benchmarks" / manifest_key(provenance)
    (directory / "cache").mkdir(parents=True, exist_ok=True)
    atomic_json(directory / "manifest.json", provenance)
    atomic_json(directory.parent / "latest.json", {"run_key": directory.name})
    return {"run": run, "ns": ns, "directory": directory, "provenance": provenance}


def fit_task(context, name):
    run, ns = context["run"], context["ns"]
    names = run["ns"]["EVENT_NAMES"]
    return (
        run["info"]["venue"], "all", name, ns["BENCHMARKS"][name]["fit_fn"],
        run["ns"]["Y_ALL"], [run["ns"]["delays_by_event"][event] for event in names], names,
        context["directory"] / "cache" / f"train_{name}.pkl", context["provenance"],
    )


def validate_predictions(means, counts, model):
    if np.shape(means) != np.shape(counts) or not np.isfinite(means).all() or np.any(means < 0):
        raise RuntimeError("Invalid predicted bin means")
    if not np.isfinite(model["phi"]) or model["phi"] <= 0:
        raise RuntimeError("Invalid fitted NB2 dispersion")


def freeze_benchmarks(context):
    """Audit membership and record every fitted object hash before test scoring."""
    run, ns, directory = context["run"], context["ns"], context["directory"]
    names = run["ns"]["EVENT_NAMES"]
    training_delays = [run["ns"]["delays_by_event"][name] for name in names]
    train_dates = run["records"].loc[run["records"].partition.eq("train"), "date"]
    if train_dates.max() >= run["test"].date.min() or set(names) & set(run["test"].event):
        raise RuntimeError("Benchmark training and test membership overlap")
    fits, parameters = {}, {}
    for name in sorted(BENCHMARK_NAMES):
        path = directory / "cache" / f"train_{name}.pkl"
        with path.open("rb") as stream:
            fitted = pickle.load(stream)
        if fitted["training_names"] != names or fitted["provenance"] != context["provenance"]:
            raise RuntimeError(f"Invalid benchmark training provenance for {name}")
        model = fitted["model"]
        means = ns["BENCHMARKS"][name]["predict_fn"](model, run["ns"]["Y_ALL"], training_delays, names)
        validate_predictions(means, run["ns"]["Y_ALL"], model)
        fits[name] = {
            "path": str(path), "sha256": sha256_file(path), "phi": float(model["phi"]),
            "training_seconds": fitted["seconds"], "training_warnings": fitted["warnings"],
            "training_total_log_score": float(ns["nb2_loglik_per_event"](run["ns"]["Y_ALL"], means, model["phi"]).sum()),
        }
        parameters[name] = {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in model.items() if key != "q"
        }
    frozen = {"training_names": names, "test_names": run["test"].event.tolist(), "benchmarks": fits}
    atomic_json(directory / "frozen_training.json", frozen)
    atomic_json(directory / "parameters.json", parameters)
    context["frozen"] = frozen


def score_benchmark(context, name):
    """Score a frozen training fit and persist its per-event result atomically."""
    run, ns = context["run"], context["ns"]
    info = context["frozen"]["benchmarks"][name]
    fit_path = Path(info["path"])
    if sha256_file(fit_path) != info["sha256"]:
        raise RuntimeError(f"Frozen benchmark changed for {name}")
    test = run["test"]
    provenance = {
        "benchmark_manifest": context["provenance"], "fit_sha256": info["sha256"],
        "test_counts_sha256": hashlib.sha256(run["test_counts"].tobytes()).hexdigest(),
    }
    path = context["directory"] / "cache" / f"test_{name}.pkl"
    if path.exists():
        with path.open("rb") as stream:
            saved = pickle.load(stream)
        if saved["provenance"] != provenance:
            raise RuntimeError(f"Test cache mismatch for {name}")
        return context["run"]["info"]["period"], name
    with fit_path.open("rb") as stream:
        model = pickle.load(stream)["model"]
    started = time.monotonic()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        means = ns["BENCHMARKS"][name]["predict_fn"](
            model, run["test_counts"], run["test_delays"], test.event.tolist(),
        )
        validate_predictions(means, run["test_counts"], model)
        scores = ns["nb2_loglik_per_event"](run["test_counts"], means, model["phi"])
    if not np.isfinite(scores).all():
        raise RuntimeError(f"Non-finite test scores for {name}")
    table = test[["event", "date", "trades"]].copy()
    table["log_score"] = scores
    atomic_pickle(path, {
        "scores": table, "provenance": provenance, "seconds": time.monotonic() - started,
        "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught}),
    })
    return run["info"]["period"], name


def combined_tables(context):
    run, directory = context["run"], context["directory"]
    frozen_file = run["directory"] / "frozen_training.json"
    frozen = json.loads(frozen_file.read_text())
    if sha256_file(run["directory"] / "final_fits.pkl") != frozen["fit_sha256"]:
        raise RuntimeError("Frozen Generalized Gamma fit changed")
    if frozen["train_events"] != run["ns"]["EVENT_NAMES"] or frozen["run_key"] != run["manifest"]["run_key"]:
        raise RuntimeError("Generalized Gamma and benchmark training memberships differ")
    main = pd.read_csv(run["directory"] / "test_scores.csv", parse_dates=["date"]).assign(model=MODEL_NAME)
    rows = [main]
    diagnostics = [{
        "model": MODEL_NAME, "selected_k": frozen["selected_k"], "phi": frozen["phi"],
        "gradient_converged": frozen["training_converged"], "grad_norm": frozen["training_grad_norm"],
        "training_min_ess": frozen["training_min_ess"],
        "test_min_ess": float(main.ess.min()), "training_warnings": frozen["training_warnings"],
        "test_warnings": json.loads((run["directory"] / "result.json").read_text())["test_warnings"],
    }]
    for name in sorted(BENCHMARK_NAMES):
        with (directory / "cache" / f"test_{name}.pkl").open("rb") as stream:
            saved = pickle.load(stream)
        rows.append(saved["scores"].assign(model=name, mc_se=np.nan, ess=np.nan))
        training = context["frozen"]["benchmarks"][name]
        diagnostics.append({
            "model": name, "phi": training["phi"], "training_seconds": training["training_seconds"],
            "training_warnings": len(training["training_warnings"]), "test_warnings": len(saved["warnings"]),
        })
    scores = pd.concat(rows, ignore_index=True)
    scores["venue"] = run["info"]["venue"]
    scores["set"] = "all"
    expected = run["test"].set_index("event")
    if scores.duplicated(["model", "event"]).any() or len(scores) != len(expected) * 7:
        raise RuntimeError("Incomplete held-out model comparison")
    for _, group in scores.groupby("model"):
        observed = group.set_index("event").reindex(expected.index)
        if (set(group.event) != set(expected.index)
                or not np.array_equal(observed.date.to_numpy(), expected.date.to_numpy())
                or not np.array_equal(observed.trades.to_numpy(), expected.trades.to_numpy())
                or not np.isfinite(observed.log_score).all()):
            raise RuntimeError("Models were scored on different held-out inputs")
    experiment = {
        "root": PROJECT, "validation_scores": scores,
        "contexts": {run["info"]["venue"]: {"namespace": {"SETS": {"all": None}}}},
    }
    summary, comparisons = validation_tables(experiment)
    summary = summary.sort_values("rank")
    for table in (scores, summary, comparisons):
        table.insert(0, "period", run["info"]["period"])
    diagnostics = pd.DataFrame(diagnostics).assign(period=run["info"]["period"])
    for name, table in (
        ("test_scores_per_event", scores), ("test_summary", summary),
        ("paired_comparisons", comparisons), ("fit_diagnostics", diagnostics),
    ):
        atomic_csv(directory / f"{name}.csv", table)
    atomic_json(directory / "completion.json", {
        "models": 7, "test_events": len(expected), "score_rows": len(scores),
        "gengamma_fit_sha256": frozen["fit_sha256"],
        "benchmark_fit_sha256": {name: info["sha256"] for name, info in context["frozen"]["benchmarks"].items()},
    })
    save_status(directory, "complete", models=7, test_events=len(expected))
    return scores, summary, comparisons, diagnostics


def draw_comparison(comparisons, output):
    import matplotlib.pyplot as plt

    periods = comparisons.period.drop_duplicates().tolist()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    try:
        for ax, period in zip(axes.flat, periods):
            table = comparisons.loc[comparisons.period.eq(period)].sort_values("mean_difference")
            ax.barh([LABELS[name] for name in table.benchmark], table.mean_difference, color="#38749b")
            ax.errorbar(table.mean_difference, range(len(table)),
                        xerr=table.paired_se_total / table.events, fmt="none", color="#333333", capsize=3)
            ax.axvline(0, color="#555555", linewidth=0.8)
            ax.set_title(period.replace("_", " "))
            ax.set_xlabel("Mean test log score gain for Generalized Gamma (±1 paired SE)")
        for ax in list(axes.flat)[len(periods):]:
            ax.set_visible(False)
        fig.savefig(output / "benchmark_comparison.png", dpi=180)
        fig.savefig(output / "benchmark_comparison.pdf")
    finally:
        plt.close(fig)


def run_benchmarks(runs, workers, output):
    """Fit all 24 training models in parallel, then score the frozen fits."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".benchmarks.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A benchmark run already owns {output}") from error
        contexts = [benchmark_context(run) for run in runs]
        tasks = [fit_task(context, name) for context in contexts for name in sorted(BENCHMARK_NAMES)]
        tasks.sort(key=lambda task: (0 if task[2] == "acd_weibull" else 1 if task[2] == "hawkes" else 2))
        for context in contexts:
            save_status(context["directory"], "training_benchmarks", models=6)
        print(f"Training {len(tasks)} benchmark fits on {workers} workers", flush=True)
        try:
            for result in Parallel(n_jobs=workers, backend="loky", return_as="generator_unordered")(
                delayed(fit_benchmark_task)(*task) for task in tasks
            ):
                print(f"{Path(result['path']).parents[4].name} {result['benchmark']} "
                      f"{'cached' if result['cache_hit'] else 'trained'}", flush=True)
            for context in contexts:
                freeze_benchmarks(context)
                save_status(context["directory"], "testing_benchmarks", models=6)
            for _ in Parallel(n_jobs=workers, backend="loky", return_as="generator_unordered")(
                delayed(score_benchmark)(context, name)
                for context in contexts for name in sorted(BENCHMARK_NAMES)
            ):
                pass
            completed = {}
            waiting = list(contexts)
            while waiting:
                for context in list(waiting):
                    run = context["run"]
                    if (run["directory"] / "result.json").is_file():
                        completed[run["info"]["period"]] = combined_tables(context)
                        waiting.remove(context)
                        print(f"{run['info']['period']} benchmark comparison complete", flush=True)
                    else:
                        save_status(context["directory"], "awaiting_gengamma")
                if waiting:
                    if not run_is_active(output):
                        raise RuntimeError("Generalized Gamma results are pending and its runner is inactive. Run the pipeline to resume.")
                    time.sleep(30)
            if len(runs) == 4:
                ordered_results = [completed[run["info"]["period"]] for run in runs]
                for index, name in enumerate((
                    "comparison_scores_per_event", "comparison_summary",
                    "comparison_paired", "comparison_diagnostics",
                )):
                    atomic_csv(output / f"{name}.csv", pd.concat([result[index] for result in ordered_results], ignore_index=True))
                draw_comparison(pd.concat([result[2] for result in ordered_results], ignore_index=True), output)
                atomic_json(output / "comparison_manifest.json", {
                    "timeframes": {context["run"]["info"]["period"]: str(context["directory"]) for context in contexts},
                    "score_rows": sum(len(result[0]) for result in ordered_results),
                    "models_per_timeframe": 7, "test_events": sum(run["info"]["test_events"] for run in runs),
                })
        except BaseException as error:
            for context in contexts:
                state = json.loads((context["directory"] / "status.json").read_text())
                if state["stage"] != "complete":
                    save_status(context["directory"], "failed", error=f"{type(error).__name__}: {error}")
            raise
