"""Train and test the existing Generalized Gamma model within venue timeframes."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
from threading import Lock
import time


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DEFAULT_OUTPUT = HERE / "runs"
PLOT_LOCK = Lock()
PROTOCOL = "pooled-chronological-v2"
GROUP = "all"
MIN_CONVERGED_FOLDS = 2
REPORTS = (
    "split_events.csv", "frozen_training.json", "final_fits.pkl", "parameters.csv",
    "final_starts.csv", "cv_selection.csv", "cv_scores.png", "test_scores.csv",
)


@dataclass(frozen=True)
class Period:
    name: str
    venue: str
    start: str | None = None
    stop: str | None = None


PERIODS = (
    Period("eurex_before_2021", "EUREX", stop="2021-01-01"),
    Period("eurex_from_2021", "EUREX", start="2021-01-01"),
    Period("cme_before_2024_04", "CME", stop="2024-04-01"),
    Period("cme_from_2024_04", "CME", start="2024-04-01"),
)
INPUT_FILES = {
    "EUREX": "economic_event_reactions_100ms.pickle",
    "CME": "ism_reactions_CME.pickle",
}
SOURCE_CELLS = (
    "Configuration", "Load events", "Engine 1", "Engine 2",
    "Cross-validation", "CV results", "Robust selection of K", "Final fit",
)


def configure_runtime():
    # Set these before the numerical libraries or workers start.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hpt-timeframes-matplotlib"))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(PROJECT))


def load_venue(venue):
    """Use the source loader and its exact count binning, stopping before classification."""
    import joblib
    import scipy
    from hpt_train_validation import (
        MODEL_SOURCES, execute, read_cells, replace_assignments, sha256_file, source_cell,
    )

    source = MODEL_SOURCES[venue]
    cells = read_cells(PROJECT / source)
    code = {prefix: source_cell(cells, prefix) for prefix in SOURCE_CELLS}
    config = ast.parse(code["Configuration"])
    end = next(i for i, node in enumerate(config.body) if isinstance(node, ast.Assign)
               and [t.id for t in node.targets if isinstance(t, ast.Name)] == ["RUN_DIR"])
    # Supply operational paths and a file logger after the date split.
    config = ast.unparse(ast.Module(body=config.body[:end], type_ignores=[]))
    data_dir = PROJECT / "Event_data"
    ns = {"__name__": "__main__"}
    execute(replace_assignments(config, {
        "VENUE": repr(venue), "DATA_DIR": f"Path({str(data_dir)!r})",
    }), ns, f"<{source}: timeframe configuration>")
    ns.update(WARM_FROM_GAMMA=False, GAMMA_RUN_DIR=None)

    loader = ast.parse(code["Load events"])
    end = next(i for i, node in enumerate(loader.body) if isinstance(node, ast.Assign)
               and [t.id for t in node.targets if isinstance(t, ast.Name)] == ["delays_by_event"])
    definitions = ast.Module(body=loader.body[:end], type_ignores=[])
    execute(definitions, ns, f"<{source}: loader definitions>")
    for name in ("Trade", "EventReactions"):
        setattr(sys.modules["__main__"], name, ns[name])
    end_binning = next(i for i, node in enumerate(loader.body) if isinstance(node, ast.Assign)
                       and [t.id for t in node.targets if isinstance(t, ast.Name)] == ["Y_ALL"])
    count_binning = ast.Module(body=loader.body[end:end_binning + 1], type_ignores=[])
    execute(count_binning, ns, f"<{source}: load and bin events>")
    provenance = {
        "source": source,
        "source_cells_sha256": {key: hashlib.sha256(value.encode()).hexdigest() for key, value in code.items()},
        "input": INPUT_FILES[venue],
        "input_sha256": sha256_file(data_dir / INPUT_FILES[venue]),
        "runtime": {
            "python": sys.version.split()[0], "numpy": ns["np"].__version__,
            "pandas": ns["pd"].__version__, "scipy": scipy.__version__, "joblib": joblib.__version__,
        },
    }
    return ns, code, provenance


def prepare(period, venue_data, fraction, output, *, fixed_test_start=None):
    ns, code, provenance = venue_data
    pd = ns["pd"]
    names = ns["EVENT_NAMES"]
    records = pd.DataFrame({"event": names, "trades": ns["Y_ALL"].sum(axis=1).astype(int)})
    records["date"] = pd.to_datetime(records.event.str.rsplit("_", n=1).str[-1], format="%Y%m%d")
    eligible = pd.Series(True, index=records.index)
    if period.start:
        eligible &= records.date >= pd.Timestamp(period.start)
    if period.stop:
        eligible &= records.date < pd.Timestamp(period.stop)
    records = records.loc[eligible].copy()
    dates = sorted(records.date.unique())
    if fixed_test_start is None:
        n_test_dates = math.ceil(len(dates) * fraction)
        if not 0 < n_test_dates < len(dates):
            raise ValueError(f"{period.name} cannot form two date partitions with fraction {fraction:g}")
        cutoff = dates[-n_test_dates]
    else:
        cutoff = pd.Timestamp(fixed_test_start)
    records["partition"] = ns["np"].where(records.date < cutoff, "train", "test")
    train = records.loc[records.partition.eq("train")]
    test = records.loc[records.partition.eq("test")]
    if test.empty:
        raise ValueError(f"{period.name} has no retained testing events")
    if len(train) < ns["CV_FOLDS"]:
        raise ValueError(f"{period.name} has {len(train)} training events for {ns['CV_FOLDS']}-fold CV")

    manifest = {
        **asdict(period), **provenance,
        "test_fraction_of_dates": fraction, "test_start": str(pd.Timestamp(cutoff).date()),
        "random_amplitudes": "all phases",
        "settings": {k: ns[k] for k in (
            "MIN_REACTIONS", "MODEL", "FIT", "STAGES", "R_PREDICT", "K_GRID",
            "CV_FOLDS", "N_STARTS_CVFULL", "N_STARTS_FINAL", "WARM_FROM_GAMMA",
        )},
    }
    # The CV warm starts and scores still come from the original fitting
    # procedure. Eligibility and final start selection use the gradient.
    previous_manifest = dict(manifest, protocol="pooled-chronological-v1")
    previous_key = manifest_key(previous_manifest)
    manifest.update(protocol=PROTOCOL, selection={
        "convergence": "projected_gradient_norm",
        "tolerance": ns["FIT"]["grad_tol"],
        "min_converged_folds": MIN_CONVERGED_FOLDS,
        "one_se": True,
    })
    key = manifest_key(manifest)
    manifest["run_key"] = key
    info = {
        "period": period.name, "venue": period.venue, "test_start": manifest["test_start"],
        "train_events": len(train), "test_events": len(test),
        "train_trades": int(train.trades.sum()), "test_trades": int(test.trades.sum()),
    }
    training_ns = dict(
        ns, EVENT_NAMES=train.event.tolist(), Y_ALL=ns["Y_ALL"][train.index],
        delays_by_event={name: ns["delays_by_event"][name] for name in train.event},
    )
    return {
        "ns": training_ns, "code": code, "manifest": manifest, "info": info,
        "records": records, "test": test, "test_counts": ns["Y_ALL"][test.index],
        "test_delays": [ns["delays_by_event"][name] for name in test.event],
        "directory": output / period.name / key,
        "previous_directory": output / period.name / previous_key,
        "previous_manifest": dict(previous_manifest, run_key=previous_key),
    }


def manifest_key(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]


def reuse_fit_cache(run, cv_dir):
    """Reuse matching immutable task files and completed CV checkpoints."""
    previous = run["previous_directory"]
    manifest_path = previous / "manifest.json"
    if not manifest_path.is_file():
        return
    if json.loads(manifest_path.read_text()) != json.loads(json.dumps(run["previous_manifest"])):
        raise RuntimeError(f"Previous run provenance mismatch at {previous}")
    for pattern, destination in (
        ("cache/*.pkl", run["directory"] / "cache"),
        (f"{cv_dir.name}/*.pkl", cv_dir),
        (f"{cv_dir.name}/*.csv", cv_dir),
    ):
        for path in previous.glob(pattern):
            try:
                os.link(path, destination / path.name)
            except FileExistsError:
                pass


def save_status(directory, stage, **details):
    from hpt_train_validation import atomic_json

    atomic_json(directory / "status.json", {
        "stage": stage, "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **details,
    })


def train_and_test(run, workers, *, cv_only=False):
    from hpt_train_validation import atomic_json, execute, sha256_file

    directory = run["directory"]
    manifest, ns, info = run["manifest"], run["ns"], run["info"]
    result_file = directory / "result.json"
    if not cv_only and result_file.is_file() and all((directory / name).is_file() for name in REPORTS):
        save_status(directory, "complete", reused=True)
        return json.loads(result_file.read_text()), True

    (directory / "cache").mkdir(exist_ok=True)
    code = run["code"]
    logger = logging.Logger(info["period"])
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(directory / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    # The source schedulers in all four coordinator threads use the same reusable
    # loky executor and worker limit. Each namespace has its own data and results.
    ns.update(
        RUN_DIR=directory, PROGRESS_FILE=directory / "progress.jsonl", WORKERS=workers,
        SETS={GROUP: ns["np"].arange(len(ns["EVENT_NAMES"]))}, logger=logger,
        RUN_CV=False, RUN_FINAL=True, print=logger.info,
        display=lambda table: logger.info("\n%s", table.to_string()),
    )
    try:
        for prefix in ("Engine 1", "Engine 2"):
            execute(code[prefix], ns, f"<{manifest['source']}: {prefix}>")
        execute(
            "def set_data(s):\n"
            "    idx = SETS[s]\n"
            "    return Y_ALL[idx], [EVENT_NAMES[i] for i in idx]\n"
            "def spec_for(s, K):\n"
            "    return make_spec(K, re_first=True)\n",
            ns, "<pooled timeframe model>",
        )
        execute(code["Cross-validation"], ns, "<source CV graph>")
        if configure_engine := run.get("configure_engine"):
            configure_engine(ns)
        dump_csv = ns["_dump_csv"]
        dump_csv(run["records"].sort_values(["date", "event"]), directory / "split_events.csv")
        atomic_json(directory / "manifest.json", manifest)
        reuse_fit_cache(run, ns["CV_DIR"])
        save_status(directory, "cross_validation", candidates=len(ns["K_GRID"]))
        cross_validate(ns)
        if cv_only:
            save_status(directory, "pilot_cv_complete")
            return ns["load_cv_results"]()
        save_status(directory, "selecting_k")
        selection, k = select_k(ns)
        if fixed_k := manifest["selection"].get("fixed_k"):
            if fixed_k not in selection.K.values:
                raise ValueError(f"K={fixed_k} is missing from the completed CV results")
            k = fixed_k
        ns["BEST_K"] = {GROUP: k}
        dump_csv(selection, directory / "cv_selection.csv")
        with PLOT_LOCK:
            plot_cv(selection, k, ns["plt"], info["period"], directory)
        save_status(directory, "final_fit", selected_k=k)
        tolerance = ns["FIT"]["grad_tol"]
        final_selector = run.get("final_selector", best_gradient_fit)
        ns["best_of"] = lambda results: final_selector(results, tolerance)
        execute(code["Final fit"], ns, "<source final fit>")
        fit = ns["final_fits"][GROUP]
        if fit.get("error") or fit["names"] != ns["EVENT_NAMES"]:
            raise RuntimeError(f"Final fit missing or invalid: {fit.get('error')}")
        starts = ns["starts_table"](ns["final_runs"][GROUP])
        starts["engine_converged"] = starts["converged"]
        starts["converged"] = starts.grad_norm.le(tolerance) & starts.error.isna()
        dump_csv(starts, directory / "final_starts.csv")
        fit["engine_converged"] = fit["converged"]
        fit["converged"] = fit["grad_norm"] <= tolerance
        ns["_dump_pickle"](ns["final_fits"], directory / "final_fits.pkl")
        parameters = ns["parameter_table"](fit)
        dump_csv(parameters, directory / "parameters.csv")
        selected = selection.loc[selection.K.eq(k)].iloc[0]
        frozen = {
            "run_key": manifest["run_key"], "selected_k": k, "train_events": fit["names"],
            "fit_sha256": sha256_file(directory / "final_fits.pkl"),
            "passes_cv_reliability_gate": bool(selected.reliable),
            "cv_reliability_fallback": not bool(selection.reliable.any()),
            "training_grad_norm": float(fit["grad_norm"]),
            "training_converged": bool(fit["converged"]), "training_warnings": int(fit["n_warnings"]),
            "training_min_ess": float(fit["min_ess"]), "phi": float(ns["decode"](fit["x"], ns["spec_of"](fit))["phi"]),
        }
        atomic_json(directory / "frozen_training.json", frozen)
        save_status(directory, "testing", selected_k=k)
        result = score_test(run, fit, frozen)
        atomic_json(result_file, result)
        save_status(directory, "complete", reused=False)
        return result, False
    except BaseException as error:
        logger.exception("Timeframe run stopped")
        save_status(directory, "failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        handler.close()


def cross_validate(ns):
    def missing_candidates():
        cv_dir = ns["CV_DIR"]
        return [k for k in ns["K_GRID"] if not all(
            (cv_dir / f"{kind}_{GROUP}_K{k}.{ext}").is_file()
            for kind, ext in (("whole_set", "pkl"), ("fits", "csv"), ("scores", "csv"))
        )]

    missing = missing_candidates()
    if missing:
        graph = ns["CVGraph"]()
        jobs = [task for k in missing for task in ns["cv_jobs_whole_set"](GROUP, k)]
        folds = len(missing) * ns["CV_FOLDS"]
        ns["run_tasks"](jobs, on_done=graph.on_done, label="cv", plan={
            "A_whole_set": len(jobs), "B_fold_fit": folds, "C_heldout_score": folds,
        })
    if missing := missing_candidates():
        raise RuntimeError(f"Incomplete CV for K={missing}. See run.log for task errors.")
    scores = ns["load_cv_results"]()["scores"]
    train_names = set(ns["EVENT_NAMES"])
    for k in ns["K_GRID"]:
        events = scores.loc[scores.K.eq(k), "event"]
        if len(events) != len(train_names) or set(events) != train_names:
            raise RuntimeError(f"Invalid inner CV event membership for K={k}")


def select_k(ns):
    """Apply the paired one-SE rule to the fits that pass the gradient gate."""
    cv = ns["load_cv_results"]()
    scores = cv["scores"]
    table = ns["cv_summary"](scores, GROUP)[0].set_index("K")
    tolerance = ns["FIT"]["grad_tol"]
    fits = cv["fits"].assign(gradient_converged=cv["fits"].grad_norm.le(tolerance))
    table = table.join(fits.groupby("K").agg(
        folds_converged=("gradient_converged", "sum"),
        fold_avg_ess=("min_ess", "mean"),
        fold_min_ess=("min_ess", "min"),
        fold_warnings=("n_warnings", "sum"),
    ))
    table["whole_set_grad_norm"] = {
        k: cv["whole"][GROUP, k]["fit"]["grad_norm"] for k in table.index
    }
    table["whole_set_converged"] = table.whole_set_grad_norm.le(tolerance)
    table["reliable"] = table.folds_converged.ge(MIN_CONVERGED_FOLDS) & table.whole_set_converged
    eligible = table.index[table.reliable]
    if eligible.empty:
        ns["logger"].warning("No K passed the gradient gate. Applying the one-SE fallback to all K.")
        eligible = table.index
    reference = int(table.loc[eligible, "total_log_score"].idxmax())
    pivot = scores.pivot(index="event", columns="K", values="log_score")
    differences = pivot.sub(pivot[reference], axis=0)
    paired_se = differences.std(ddof=1) * math.sqrt(len(differences))
    np = ns["np"]
    table["reference_k"] = reference
    table["diff_vs_ref"] = differences.sum()
    table["se_total"] = np.hypot(paired_se, np.hypot(table.mc_se, table.loc[reference, "mc_se"]))
    table.loc[reference, "se_total"] = 0.0
    table["lower_1se"] = table.diff_vs_ref - table.se_total
    table["upper_1se"] = table.diff_vs_ref + table.se_total
    table["within_1se"] = table.upper_1se.ge(0)
    table["candidate"] = table.index.isin(eligible) & table.within_1se
    return table.reset_index(), int(table.index[table.candidate].min())


def plot_cv(table, selected, plt, period, directory):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    try:
        ax.errorbar(table.K, table.diff_vs_ref, yerr=table.se_total, fmt="o-", capsize=4)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.axvline(selected, color="gray", linestyle=":", label=f"Selected K = {selected}")
        ax.set(
            title=period.replace("_", " "),
            xlabel="Number of phases (K)",
            ylabel="CV log-score difference (±1 paired SE)",
            xticks=table.K,
        )
        ax.legend()
        fig.savefig(directory / "cv_scores.png", dpi=160)
    finally:
        plt.close(fig)


def best_gradient_fit(results, tolerance):
    """Prefer completed starts that meet the projected-gradient tolerance."""
    return min(results, key=lambda fit: (
        bool(fit.get("error")),
        not fit.get("grad_norm", math.inf) <= tolerance,
        fit.get("objective", math.inf),
    ))


def score_test(run, fit, frozen):
    ns, test = run["ns"], run["test"]
    names = test.event.tolist()
    if set(names).intersection(fit["names"]):
        raise RuntimeError("Training and test events overlap")
    task = ns["job"]("score", "outer_test", {
        "x": fit["x"], "spec": fit["spec"], "Yv": run["test_counts"],
        "names_v": names, "R": ns["R_PREDICT"], "label": "outer_test",
    })
    scored = ns["run_tasks"]([task], label="test")["outer_test"]
    if scored.get("error"):
        raise RuntimeError(scored["error"])
    scores = scored["scores"].merge(test[["event", "date", "trades"]], on="event", validate="one_to_one")
    if len(scores) != len(names) or not ns["np"].isfinite(scores[["log_score", "mc_se", "ess"]]).all().all():
        raise RuntimeError("Test scores are incomplete or non-finite")
    total = float(scores.log_score.sum())
    ns["_dump_csv"](scores.sort_values(["date", "event"]), run["directory"] / "test_scores.csv")
    return {
        **run["info"], "run_key": frozen["run_key"],
        **{k: frozen[k] for k in (
            "selected_k", "passes_cv_reliability_gate", "cv_reliability_fallback",
            "training_converged", "training_grad_norm", "training_warnings", "training_min_ess",
        )},
        "test_total_log_score": total, "test_mean_log_score": float(scores.log_score.mean()),
        "test_log_score_per_trade": total / int(scores.trades.sum()),
        "test_mc_se_total": float(ns["np"].linalg.norm(scores.mc_se)),
        "test_min_ess": float(scores.ess.min()), "test_warnings": scored["n_warnings"],
    }


def run_all(runs, workers, output):
    import pandas as pd
    from hpt_train_validation import atomic_json

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A run already owns {output}. Use status to follow it.") from error
        for run in runs:
            directory = run["directory"]
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(directory.parent / "latest.json", {"run_key": directory.name})
            save_status(directory, "queued")

        results, failed = {}, []
        with ThreadPoolExecutor(max_workers=min(len(runs), workers)) as coordinator:
            futures = {coordinator.submit(train_and_test, run, workers): run for run in runs}
            for future in as_completed(futures):
                run = futures[future]
                name = run["info"]["period"]
                try:
                    result, cached = future.result()
                except Exception as err:
                    failed.append(name)
                    print(f"{name} failed: {err} ({run['directory'] / 'run.log'})", file=sys.stderr, flush=True)
                else:
                    results[name] = result
                    print(f"{name} complete{' (cached)' if cached else ''} | "
                          f"K={result['selected_k']} | mean test log score {result['test_mean_log_score']:.2f}",
                          flush=True)
        if failed:
            raise RuntimeError(f"Failed timeframes: {', '.join(failed)}")
        if len(runs) == len(PERIODS):
            staged = output / "summary.csv.tmp"
            pd.DataFrame([results[p.name] for p in PERIODS]).to_csv(staged, index=False)
            os.replace(staged, output / "summary.csv")


def status_lines(periods, output):
    for period in periods:
        latest = output / period.name / "latest.json"
        if not latest.exists():
            yield period.name, "waiting", ""
            continue
        directory = latest.parent / json.loads(latest.read_text())["run_key"]
        state_file = directory / "status.json"
        state = json.loads(state_file.read_text()) if state_file.is_file() else {"stage": "queued"}
        detail = ""
        if state["stage"] == "cross_validation":
            complete = sum(1 for path in directory.glob("cv_*/scores_all_K*.csv")
                           if path.with_name(path.name.replace("scores_", "fits_", 1)).is_file())
            tasks = sum(1 for _ in (directory / "cache").glob("*.pkl"))
            detail = f"{complete}/{state['candidates']} K complete, {tasks} cached tasks"
        if "selected_k" in state:
            detail = f"K={state['selected_k']}"
        if "error" in state:
            detail = state["error"]
        benchmark_latest = directory / "benchmarks" / "latest.json"
        if benchmark_latest.is_file():
            benchmark_dir = benchmark_latest.parent / json.loads(benchmark_latest.read_text())["run_key"]
            benchmark_status = benchmark_dir / "status.json"
            benchmark_stage = (json.loads(benchmark_status.read_text())["stage"]
                               if benchmark_status.is_file() else "training")
            fitted = len(list(benchmark_dir.glob("cache/train_*.pkl")))
            scored = len(list(benchmark_dir.glob("cache/test_*.pkl")))
            detail = f"{detail} | benchmarks {benchmark_stage}, {fitted}/6 fitted, {scored}/6 scored".strip(" |")
            if state["stage"] == "complete" and benchmark_stage != "complete":
                state["stage"] = benchmark_stage
        yield period.name, state["stage"], detail


def show_status(periods, output, watch):
    previous = None
    while True:
        active = run_is_active(output) or run_is_active(output, ".benchmarks.lock")
        lines = list(status_lines(periods, output))
        if not active:
            lines = [(name, stage, detail) if stage in {"waiting", "complete", "failed"}
                     else (name, "interrupted", f"{stage} {detail}".strip())
                     for name, stage, detail in lines]
        if lines != previous:
            for name, stage, detail in lines:
                print(f"{name:<22} {stage:<18} {detail}", flush=True)
            previous = lines
        if not watch or not active:
            return
        time.sleep(30)


def run_is_active(output, lock_name=".run.lock"):
    lock_path = output / lock_name
    if not lock_path.is_file():
        return False
    with lock_path.open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="run", choices=("run", "plan", "status", "benchmarks"))
    parser.add_argument("--period", action="append", choices=[p.name for p in PERIODS])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--workers", type=int, help="Total single-threaded fit workers across all timeframes")
    parser.add_argument("--watch", action="store_true", help="Show changes every 30 seconds during a local run")
    args = parser.parse_args()
    if not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between 0 and 1")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    if args.watch and args.action != "status":
        parser.error("--watch requires status")
    periods = [p for p in PERIODS if not args.period or p.name in args.period]
    output = args.output_dir.resolve()
    if args.action == "status":
        show_status(periods, output, args.watch)
        return
    configure_runtime()
    import joblib
    import pandas as pd

    workers = args.workers or joblib.cpu_count()
    venues = {venue: load_venue(venue) for venue in dict.fromkeys(p.venue for p in periods)}
    runs = [prepare(period, venues[period.venue], args.test_fraction, output) for period in periods]
    print(pd.DataFrame([run["info"] for run in runs]).to_string(index=False), flush=True)
    if args.action == "run":
        print(f"Output: {output} | up to {workers} fit workers", flush=True)
        run_all(runs, workers, output)
    if args.action in ("run", "benchmarks"):
        from hpt_timeframes.benchmarks import run_benchmarks

        run_benchmarks(runs, min(workers, 8), output)


if __name__ == "__main__":
    main()
