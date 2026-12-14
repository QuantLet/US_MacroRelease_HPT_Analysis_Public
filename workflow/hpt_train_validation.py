"""Chronological outer validation using the existing notebook implementations.

Only data partitioning, output locations, and reporting are added here. The model,
fit, score, inner-CV, robust-K, and final-fit cells are executed from their source
notebooks. Existing full-sample fits and caches are never used as training starts.
"""

import ast
import hashlib
import json
import logging
import os
import pickle
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display


MODEL_SOURCES = {
    "EUREX": "Eurex_HPT_Multiphase_GenGamma_Model.ipynb",
    "CME": "CME_HPT_Multiphase_GenGamma_Model.ipynb",
}
BENCH_SOURCE = "HPT_Benchmark_Models.ipynb"
DEFAULT_VENUE_SETS = {"EUREX": ("fast", "slow"), "CME": ("fast",)}


# Source notebook and file helpers. Fit code and task keys come from the sources.

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str, allow_nan=False))
    os.replace(tmp, path)


def atomic_pickle(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fp:
        pickle.dump(value, fp, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def title_of(cell):
    meta = cell.get("metadata", {})
    return meta.get("title") or next(
        (v.get("title", "") for v in meta.values() if isinstance(v, dict) and v.get("title")), ""
    )


def read_cells(path):
    notebook = json.loads(Path(path).read_text())
    return [(title_of(c), "".join(c["source"])) for c in notebook["cells"]
            if c["cell_type"] == "code"]


def source_cell(cells, prefix):
    matches = [(title, code) for title, code in cells if title.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one source cell starting with {prefix!r}: {[x[0] for x in matches]}")
    return matches[0][1]


def replace_assignments(code, replacements):
    """Change explicitly listed operational assignments, never engine functions."""
    tree = ast.parse(code)
    found = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in replacements:
                node.value = ast.parse(replacements[name], mode="eval").body
                found.add(name)
    if found != set(replacements):
        raise ValueError(f"Operational source assignments missing: {set(replacements) - found}")
    return ast.fix_missing_locations(tree)


def execute(code, ns, label):
    exec(compile(code, label, "exec"), ns)


def event_date(name):
    return pd.to_datetime(name.rsplit("_", 1)[1], format="%Y%m%d")


def source_versions(root):
    files = [*MODEL_SOURCES.values(), BENCH_SOURCE, "HPT_Model_vs_Benchmarks_Tests.ipynb"]
    return {f: sha256_file(Path(root) / f) for f in files}


# Step 1. Load original data, choose a date cutoff, and isolate the two samples.

def load_original_data(root, venue, inspection_root, workers=None, data_dir=None):
    """Execute the unchanged original loader, with isolated operational paths."""
    root = Path(root).resolve()
    data_dir = root / "Event_data" if data_dir is None else Path(data_dir)
    cells = read_cells(root / MODEL_SOURCES[venue])
    ns = {"__name__": "__main__", "display": display}
    location = Path(inspection_root).resolve() / venue
    replacements = {
        "VENUE": repr(venue),
        "DATA_DIR": f"Path({str(data_dir)!r})",
        "RUN_DIR": f"Path({str(location)!r})",
        "GAMMA_RUN_DIR": f"Path({str(location / 'training_only_gamma_warmstarts')!r})",
    }
    if workers is not None:
        replacements["WORKERS"] = repr(int(workers))
    execute(replace_assignments(source_cell(cells, "Configuration"), replacements), ns, "<validation operational configuration>")
    ns.update(RUN_SELF_TEST=False, RUN_CV=False, RUN_FINAL=False)

    # Legacy input pickles refer to __main__.Trade and __main__.EventReactions.
    # Define them exactly as in the source before running its unchanged loader.
    load_code = source_cell(cells, "Load events")
    classes = [n for n in ast.parse(load_code).body if isinstance(n, ast.ClassDef)]
    execute(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])), ns, "<legacy record classes>")
    for name in ("Trade", "EventReactions"):
        setattr(sys.modules["__main__"], name, ns[name])
    execute(load_code, ns, f"<{MODEL_SOURCES[venue]}: original loader>")
    records = ns["typology"].copy()
    records["venue"] = venue
    records["date"] = records.event.map(event_date)
    records["label"] = records.event.str.rsplit("_", n=1).str[0]
    return {"namespace": ns, "cells": cells, "records": records}


def choose_cutoff(records, folds, requested=None):
    """Earliest date with >=folds training and >=1 validation event per group.

    This uses only dates, membership, and counts, never fitted scores or parameter
    values. All events on a date are assigned to the same side of the cutoff.
    """
    groups = list(records.groupby(["venue", "set"], sort=True))
    if not groups:
        raise ValueError("At least one included venue/stratum is required.")
    candidates = [pd.Timestamp(requested)] if requested else sorted(records.date.unique())
    for candidate in candidates:
        cutoff = pd.Timestamp(candidate)
        if all((g.date < cutoff).sum() >= folds and (g.date >= cutoff).sum() >= 1 for _, g in groups):
            return cutoff
    raise ValueError(
        f"No permitted chronological split leaves at least {folds} training and one validation event "
        "in every venue/stratum. The fold count will not be reduced silently."
    )


def build_experiment(root, venues=("EUREX", "CME"), validation_start=None, workers=None,
                     output_name="hpt_train_validation_run", venue_sets=None,
                     reuse_training_run=None, data_dir=None):
    """Prepare training namespaces and holdout arrays for a specific input and cutoff.

    The manifest has exactly the original contents for the default inputs. Its
    run key identifies scientific inputs and settings, independent of plot style.
    """
    import scipy
    import joblib

    root = Path(root).resolve()
    data_dir = (root / ("Event_data" if data_dir is None else data_dir)).resolve()
    versions = source_versions(root)
    inspection = root / output_name / "preflight"
    contexts = {v: load_original_data(root, v, inspection, workers, data_dir=data_dir) for v in venues}
    active_sets = {v: tuple((DEFAULT_VENUE_SETS if venue_sets is None else venue_sets)[v]) for v in venues}
    excluded = []
    for venue, context in contexts.items():
        included = active_sets[venue]
        if not included or len(set(included)) != len(included) or set(included) - {"fast", "slow"}:
            raise ValueError(f"Invalid included strata for {venue}: {included}")
        if set(included) - set(context["records"]["set"]):
            raise ValueError(f"An included stratum has no events for {venue}: {included}")
        keep = context["records"]["set"].isin(included)
        excluded.append(context["records"].loc[~keep].assign(reason="outside requested venue coverage"))
        context["records"] = context["records"].loc[keep].copy()
    records = pd.concat([c["records"] for c in contexts.values()], ignore_index=True)
    excluded = pd.concat(excluded, ignore_index=True)
    folds = {c["namespace"]["CV_FOLDS"] for c in contexts.values()}
    assert len(folds) == 1
    cutoff = choose_cutoff(records, folds.pop(), validation_start)
    records["partition"] = np.where(records.date < cutoff, "train", "validation")
    manifest = {
        "protocol": "chronological outer validation; original per-stratum inner 10-fold K selection",
        "cutoff_rule": "earliest common date with >=10 training and >=1 validation event per venue/stratum"
                       if validation_start is None else "explicit date",
        "validation_start": cutoff.strftime("%Y-%m-%d"),
        "active_sets": {v: list(s) for v, s in active_sets.items()},
        "sources": versions,
        "input_files": {
            str(p.relative_to(root) if p.is_relative_to(root) else p): sha256_file(p)
            for p in sorted(data_dir.glob("*.pickle"))
        },
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                    "pandas": pd.__version__, "joblib": joblib.__version__},
        "settings": {v: {k: c["namespace"][k] for k in
                         ["MODEL", "FIT", "STAGES", "K_GRID", "CV_FOLDS", "N_STARTS_CVFULL",
                          "N_STARTS_FINAL", "R_PREDICT", "RE_FIRST_FAST", "FAST_CUTOFF_US", "MIN_REACTIONS"]}
                     for v, c in contexts.items()},
        "memberships": records[["venue", "event", "set", "partition"]].to_dict("records"),
        "preserved_caveats": [
            "Exact source bin-edge construction and fast/slow classification retained, including floating-point cutoff behavior.",
            "Strata are observed ex post; validation is conditional on observed early-activity membership.",
            "Original inner-CV initialization and reliability gate, including fallback, are retained.",
            "No full-sample fit, component count, or full-sample gamma warm start is reused.",
            "Chronological cutoff uses coverage counts; this is retrospective temporal validation.",
        ],
    }
    key = hashlib.sha256(json.dumps(manifest, sort_keys=True, default=str).encode()).hexdigest()[:12]
    run_root = root / output_name / f"from_{cutoff.strftime('%Y%m%d')}_{key}"
    run_root.mkdir(parents=True, exist_ok=True)
    manifest["run_key"] = key
    atomic_json(run_root / "manifest.json", manifest)
    records.to_csv(run_root / "split_events.csv", index=False)
    excluded.to_csv(run_root / "excluded_events.csv", index=False)
    counts = records.groupby(["venue", "set", "partition"]).agg(
        events=("event", "size"), trades=("total", "sum"),
        first_date=("date", "min"), last_date=("date", "max")
    ).reset_index()
    counts.to_csv(run_root / "split_summary.csv", index=False)
    holdouts = {}
    for venue, context in contexts.items():
        ns = context["namespace"]
        all_names = list(ns["EVENT_NAMES"])
        train_names = set(records.loc[(records.venue == venue) & (records.partition == "train"), "event"])
        held_names = set(records.loc[(records.venue == venue) & (records.partition == "validation"), "event"])
        assert not train_names & held_names
        train_idx = [i for i, n in enumerate(all_names) if n in train_names]
        val_idx = [i for i, n in enumerate(all_names) if n in held_names]
        held_types = dict(zip(context["records"].event, context["records"]["set"]))
        holdouts[venue] = {
            "names": [all_names[i] for i in val_idx],
            "Y": ns["Y_ALL"][val_idx].copy(),
            "delays": {all_names[i]: ns["delays_by_event"][all_names[i]] for i in val_idx},
            "sets": {s: [all_names[i] for i in val_idx if held_types[all_names[i]] == s] for s in active_sets[venue]},
        }
        # From this point forward the engine namespace contains training data only.
        ns["EVENT_NAMES"] = [all_names[i] for i in train_idx]
        ns["Y_ALL"] = ns["Y_ALL"][train_idx].copy()
        ns["delays_by_event"] = {n: ns["delays_by_event"][n] for n in ns["EVENT_NAMES"]}
        ns["typology"] = ns["typology"].iloc[train_idx].reset_index(drop=True)
        ns["SETS"] = {s: np.flatnonzero(ns["typology"]["set"].eq(s).to_numpy()) for s in active_sets[venue]}
        ns["RUN_DIR"] = run_root / venue / "gengamma"
        ns["GAMMA_RUN_DIR"] = run_root / venue / "training_only_gamma_warmstarts"
        (ns["RUN_DIR"] / "cache").mkdir(parents=True, exist_ok=True)
        ns["PROGRESS_FILE"] = ns["RUN_DIR"] / "progress.jsonl"
        logger = logging.getLogger(f"hpt_train_validation_{venue}")
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)
        handler = logging.FileHandler(ns["RUN_DIR"] / "run.log")
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        ns["logger"] = logger
        for title, code in context["cells"]:
            if title.startswith("Engine"):
                execute(code, ns, f"<{MODEL_SOURCES[venue]}: {title} unchanged>")
        assert set(ns["EVENT_NAMES"]) == train_names
        assert all(event_date(n) < cutoff for n in ns["EVENT_NAMES"])
        assert all(len(ns["set_data"](s)[1]) >= ns["CV_FOLDS"] for s in ns["SETS"])
        context.update(train_names=train_names, validation_names=held_names)
    experiment = dict(root=root, run_root=run_root, cutoff=cutoff, contexts=contexts, data_dir=data_dir,
                      holdouts=holdouts, records=records, split_summary=counts, manifest=manifest,
                      source_versions=versions, benchmark_results={}, excluded_records=excluded)
    if reuse_training_run is not None:
        reuse_training_caches(experiment, reuse_training_run)
    atomic_json(root / output_name / "latest_run.json", {"run_root": str(run_root), "validation_start": str(cutoff.date())})
    status(experiment, "prepared")
    return experiment


# Step 2. Reuse training tasks only after checking their existing provenance.

def reuse_training_caches(experiment, previous_run):
    """Import only exact-input task caches from a verified chronological run.

    No fitted model is selected here, and no previous validation scores are read.
    Original task keys and benchmark provenance still govern cache acceptance.
    """
    previous_run = Path(previous_run).resolve()
    if previous_run == experiment["run_root"]:
        return
    previous = json.loads((previous_run / "manifest.json").read_text())
    current_manifest = json.loads((experiment["run_root"] / "manifest.json").read_text())
    frozen = json.loads((previous_run / "frozen_training.json").read_text())
    if json.loads((previous_run / "status.json").read_text())["stage"] != "completed":
        raise ValueError("Only a completed chronological run can supply training caches.")
    for key in ("protocol", "validation_start", "sources", "input_files", "runtime"):
        if previous[key] != current_manifest[key]:
            raise ValueError(f"Previous training cache provenance differs: {key}")
    prior_members = pd.DataFrame(previous["memberships"])
    copied = []

    def copy_verified(source, destination, expected_hash=None):
        digest = sha256_file(source)
        if expected_hash is not None and digest != expected_hash:
            raise ValueError(f"Previous frozen training artifact changed: {source}")
        if destination.exists():
            if sha256_file(destination) != digest:
                raise ValueError(f"Conflicting exact-key training cache: {destination}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".import.tmp")
            shutil.copyfile(source, temporary)
            os.replace(temporary, destination)
        copied.append({"source": str(source.relative_to(previous_run)),
                       "destination": str(destination.relative_to(experiment["run_root"])), "sha256": digest})

    for venue, context in experiment["contexts"].items():
        ns = context["namespace"]
        if previous["settings"][venue] != current_manifest["settings"][venue]:
            raise ValueError(f"Previous training settings differ for {venue}.")
        if sha256_file(frozen["venues"][venue]["final_fit_file"]) != frozen["venues"][venue]["sha256"]:
            raise ValueError(f"Previous frozen final fits changed for {venue}.")
        for stratum in ns["SETS"]:
            old = prior_members.loc[prior_members.venue.eq(venue) & prior_members["set"].eq(stratum)]
            current = experiment["records"].loc[experiment["records"].venue.eq(venue)
                                                 & experiment["records"]["set"].eq(stratum)]
            if set(zip(old.event, old.partition)) != set(zip(current.event, current.partition)):
                raise ValueError(f"Previous training/validation membership differs for {venue}/{stratum}.")
            for source in sorted((previous_run / venue / "gengamma" / "cache").glob(f"*_{stratum}_*.pkl")):
                copy_verified(source, ns["RUN_DIR"] / "cache" / source.name)
            for key, info in frozen["venues"][venue]["benchmarks"].items():
                if key.split("/", 1)[0] == stratum:
                    source = Path(info["path"])
                    copy_verified(source, experiment["run_root"] / venue / "benchmarks" / "cache" / source.name,
                                  expected_hash=info["sha256"])
    atomic_json(experiment["run_root"] / "cache_reuse.json", {
        "previous_chronological_run": str(previous_run), "validation_scores_reused": False,
        "files": copied,
    })
    print(f"Imported {len(copied)} verified training task/benchmark caches; no validation scores imported.", flush=True)


def status(experiment, stage, **extra):
    atomic_json(experiment["run_root"] / "status.json", {
        "stage": stage, "updated_utc": pd.Timestamp.now(tz="UTC").isoformat(), **extra
    })
    print(f"[{pd.Timestamp.now(tz='UTC').isoformat(timespec='seconds')}] {stage}", flush=True)


# Step 3. Fit the six benchmarks and select and fit generalized gamma models.

def benchmark_namespace(experiment, venue):
    context = experiment["contexts"][venue]
    engine = context["namespace"]
    cells = read_cells(experiment["root"] / BENCH_SOURCE)
    ns = {"__name__": "__main__", "display": display}
    location = experiment["run_root"] / venue / "benchmarks"
    data_dir = experiment.get("data_dir", experiment["root"] / "Event_data")
    replacements = {"VENUE": repr(venue), "DATA_DIR": f"Path({str(data_dir)!r})",
                    "RUN_DIR": f"Path({str(location)!r})"}
    execute(replace_assignments(source_cell(cells, "Configuration"), replacements), ns, "<benchmark operational configuration>")
    for name in ("EVENT_NAMES", "Y_ALL", "delays_by_event", "typology", "SETS", "LN_EDGES", "EDGES"):
        ns[name] = engine[name]
    ns["BIN_WIDTHS"] = np.diff(ns["EDGES"])
    for title, code in cells:
        if title.startswith(("Evaluation framework", "Benchmark")):
            execute(code, ns, f"<{BENCH_SOURCE}: {title} unchanged>")
    if len(ns.get("BENCHMARKS", {})) != 6:
        raise RuntimeError(f"Six source benchmark definitions were expected; found {[t for t, _ in cells]}")
    assert ns["CV_FOLDS"] == engine["CV_FOLDS"]
    assert ns["CV_SEED"] == engine["FIT"]["seed"]
    assert np.array_equal(ns["EDGES"], engine["EDGES"])
    return ns


def fit_benchmark_task(venue, stratum, name, fit_fn, Y, delays, names, destination, provenance):
    from threadpoolctl import threadpool_limits
    destination = Path(destination)
    if destination.exists():
        with destination.open("rb") as fp:
            saved = pickle.load(fp)
        if saved["provenance"] != provenance:
            raise ValueError(f"Training-only benchmark cache mismatch: {destination}")
        return {"venue": venue, "set": stratum, "benchmark": name, "path": str(destination), "cache_hit": True}
    started = time.monotonic()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        model = fit_fn(Y, delays, names)
    atomic_pickle(destination, {"model": model, "training_names": list(names), "provenance": provenance,
                               "seconds": time.monotonic() - started,
                               "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught})})
    return {"venue": venue, "set": stratum, "benchmark": name, "path": str(destination), "cache_hit": False}


def train_benchmarks(experiment):
    from joblib import Parallel, delayed
    status(experiment, "training_benchmarks")
    tasks = []
    for venue in experiment["contexts"]:
        ns = benchmark_namespace(experiment, venue)
        experiment["contexts"][venue]["benchmark_namespace"] = ns
        engine = experiment["contexts"][venue]["namespace"]
        for stratum in engine["SETS"]:
            Y, names = engine["set_data"](stratum)
            delays = [engine["delays_by_event"][n] for n in names]
            for name, functions in ns["BENCHMARKS"].items():
                destination = experiment["run_root"] / venue / "benchmarks" / "cache" / f"train_{name}_{stratum}.pkl"
                provenance = {"source": experiment["source_versions"][BENCH_SOURCE], "venue": venue,
                              "set": stratum, "benchmark": name, "names": names,
                              "data": hashlib.sha256(Y.tobytes()).hexdigest()}
                tasks.append((venue, stratum, name, functions["fit_fn"], Y, delays, names, destination, provenance))
    # Operational scheduling only; the benchmark fit functions are untouched.
    tasks.sort(key=lambda t: (0 if t[2] == "acd_weibull" else 1 if t[2] == "hawkes" else 2))
    workers = min(8, next(iter(experiment["contexts"].values()))["namespace"]["WORKERS"])
    results = Parallel(n_jobs=workers, backend="loky", return_as="generator_unordered")(
        delayed(fit_benchmark_task)(*task) for task in tasks
    )
    for result in results:
        key = (result["venue"], result["set"], result["benchmark"])
        experiment["benchmark_results"][key] = result
        print(f"Benchmark trained {key}; cached={result['cache_hit']}", flush=True)
    assert len(experiment["benchmark_results"]) == len(tasks)
    status(experiment, "benchmarks_trained", completed=len(tasks))


def train_model(experiment, venue):
    context = experiment["contexts"][venue]
    ns = context["namespace"]
    status(experiment, "training_model", venue=venue)
    ns["RUN_CV"] = True
    execute(source_cell(context["cells"], "Cross-validation"), ns,
            f"<{MODEL_SOURCES[venue]}: training-only original inner CV>")
    expected = {(s, k) for s in ns["SETS"] for k in ns["K_GRID"]}
    observed = set(ns["load_cv_results"]()["complete"])
    if observed != expected:
        raise RuntimeError(f"Incomplete training-only CV for {venue}: missing {sorted(expected - observed)}")
    for prefix in ("CV results", "Robust selection of K"):
        execute(source_cell(context["cells"], prefix), ns, f"<{MODEL_SOURCES[venue]}: original {prefix}>")
    selection_dir = ns["RUN_DIR"] / "robust_k_selection"
    selection_dir.mkdir(exist_ok=True)
    for stratum, table in ns["robust_tables"].items():
        table.to_csv(selection_dir / f"robust_k_{stratum}.csv", index=False)
        ns["cv_tables"][stratum].to_csv(selection_dir / f"cv_table_{stratum}.csv", index=False)
    atomic_json(selection_dir / "best_k.json", {
        "best_k": {s: int(k) for s, k in ns["BEST_K"].items()}, "training_only": True,
        "validation_start": str(experiment["cutoff"].date()),
        "gate": {k: ns[k] for k in ("MIN_FOLDS_CONVERGED", "MIN_AVG_ESS", "Z_SE", "SPREAD_TOL")},
    })
    ns["RUN_FINAL"] = True
    execute(source_cell(context["cells"], "Final fit"), ns, f"<{MODEL_SOURCES[venue]}: original final fit on training only>")
    for stratum, fit in ns["final_fits"].items():
        assert set(fit["names"]) == set(ns["set_data"](stratum)[1])
        assert not set(fit["names"]) & context["validation_names"]
        if fit.get("error"):
            raise RuntimeError(f"Final fit failed for {venue}/{stratum}: {fit['error']}")
        ns["parameter_table"](fit).to_csv(ns["RUN_DIR"] / f"parameters_{stratum}.csv", index=False)
    status(experiment, "model_trained", venue=venue,
           selected_k={s: int(k) for s, k in ns["BEST_K"].items()},
           final_converged={s: bool(f["converged"]) for s, f in ns["final_fits"].items()})


# Step 4. Audit training membership and score the frozen models on later dates.

def freeze_training(experiment):
    if source_versions(experiment["root"]) != experiment["source_versions"]:
        raise RuntimeError("A source notebook changed during the run; stop rather than mixing methods.")
    frozen = {"validation_start": str(experiment["cutoff"].date()), "sources": experiment["source_versions"],
              "frozen_utc": pd.Timestamp.now(tz="UTC").isoformat(), "venues": {}}
    for venue, context in experiment["contexts"].items():
        ns = context["namespace"]
        fit_file = ns["RUN_DIR"] / "final_fits.pkl"
        if not fit_file.exists() or "final_fits" not in ns:
            raise RuntimeError(f"Training is incomplete for {venue}.")
        folds = ns["load_cv_results"]()
        for (stratum, _), bundle in folds["whole"].items():
            assert set(bundle["fit"]["names"]) == set(ns["set_data"](stratum)[1])
        for fold_file in (ns["RUN_DIR"] / "cache").glob("*cvfold*.pkl"):
            with fold_file.open("rb") as fp:
                fit = pickle.load(fp)
            assert set(fit["names"]) <= context["train_names"]
            assert not set(fit["names"]) & context["validation_names"]
        benches = {}
        for stratum in ns["SETS"]:
            for name in context["benchmark_namespace"]["BENCHMARKS"]:
                path = Path(experiment["benchmark_results"][venue, stratum, name]["path"])
                with path.open("rb") as fp:
                    fitted = pickle.load(fp)
                assert set(fitted["training_names"]) == set(ns["set_data"](stratum)[1])
                benches[f"{stratum}/{name}"] = {"path": str(path), "sha256": sha256_file(path)}
        frozen["venues"][venue] = {"selected_k": {s: int(k) for s, k in ns["BEST_K"].items()},
                                   "final_fit_file": str(fit_file), "sha256": sha256_file(fit_file),
                                   "benchmarks": benches}
    atomic_json(experiment["run_root"] / "frozen_training.json", frozen)
    experiment["frozen"] = frozen
    status(experiment, "training_frozen_before_validation_scoring")


def score_validation(experiment):
    if "frozen" not in experiment:
        raise RuntimeError("Freeze every fitted model and selected K before validation scoring.")
    status(experiment, "scoring_validation")
    rows, diagnostics = [], []
    for venue, context in experiment["contexts"].items():
        ns = context["namespace"]
        held = experiment["holdouts"][venue]
        lookup = {n: i for i, n in enumerate(held["names"])}
        bns = context["benchmark_namespace"]
        assert sha256_file(ns["RUN_DIR"] / "final_fits.pkl") == experiment["frozen"]["venues"][venue]["sha256"]
        for stratum in ns["SETS"]:
            names = held["sets"][stratum]
            Y = held["Y"][[lookup[n] for n in names]]
            delays = [held["delays"][n] for n in names]
            fit = ns["final_fits"][stratum]
            scored = ns["_score_task"](fit["x"], fit["spec"], Y, names, R=ns["R_PREDICT"],
                                        label=f"outer_validation_{stratum}_K{fit['spec']['K']}")
            if scored.get("error"):
                raise RuntimeError(scored["error"])
            scores = scored["scores"].copy()
            scores["model"] = "multiphase_gengamma"
            scores["trades"] = Y.sum(axis=1).astype(int)
            scores["venue"] = venue
            scores["set"] = stratum
            scores["date"] = scores.event.map(event_date)
            rows.append(scores)
            diagnostics.append({"venue": venue, "set": stratum, "model": "multiphase_gengamma",
                                "K": fit["spec"]["K"], "training_converged": fit["converged"],
                                "training_min_ess": fit["min_ess"], "validation_min_ess": float(scores.ess.min()),
                                "validation_warnings": scored["n_warnings"]})
            for name, functions in bns["BENCHMARKS"].items():
                path = Path(experiment["benchmark_results"][venue, stratum, name]["path"])
                frozen_info = experiment["frozen"]["venues"][venue]["benchmarks"][f"{stratum}/{name}"]
                assert sha256_file(path) == frozen_info["sha256"]
                with path.open("rb") as fp:
                    trained = pickle.load(fp)
                model = trained["model"]
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    mean = functions["predict_fn"](model, Y, delays, names)
                    ll = bns["nb2_loglik_per_event"](Y, mean, model["phi"])
                rows.append(pd.DataFrame({"event": names, "model": name, "log_score": ll,
                                          "trades": Y.sum(axis=1).astype(int), "venue": venue,
                                          "set": stratum, "date": [event_date(n) for n in names],
                                          "mc_se": np.nan, "ess": np.nan}))
                diagnostics.append({"venue": venue, "set": stratum, "model": name,
                                    "training_warnings": len(trained["warnings"]), "validation_warnings": len(caught)})
    scores = pd.concat(rows, ignore_index=True)
    assert np.isfinite(scores.log_score).all()
    expected = experiment["records"].loc[experiment["records"].partition.eq("validation")]
    assert not scores.duplicated(["venue", "model", "event"]).any()
    assert len(scores) == len(expected) * 7
    for (venue, _), group in scores.groupby(["venue", "model"]):
        assert set(group.event) == set(expected.loc[expected.venue.eq(venue), "event"])
        assert (group.date >= experiment["cutoff"]).all()
    scores.to_csv(experiment["run_root"] / "validation_scores_per_event.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(experiment["run_root"] / "fit_and_integration_diagnostics.csv", index=False)
    experiment["validation_scores"] = scores
    status(experiment, "validation_scored", rows=len(scores))
    return scores


# Step 5. Summarize held-out scores; the figure can also be drawn from the CSV.

def validation_tables(experiment):
    """Compute the score summary and paired tests from already saved event scores."""
    from scipy import stats

    scores = experiment["validation_scores"]
    # Reuse the original h=1 DM-HLN helper, unchanged, for groups with n>=2.
    compare_cells = read_cells(experiment["root"] / "HPT_Model_vs_Benchmarks_Tests.ipynb")
    funcs = [n for _, code in compare_cells for n in ast.parse(code).body
             if isinstance(n, ast.FunctionDef) and n.name == "dm_test"]
    assert len(funcs) == 1
    test_ns = {"np": np, "stats": stats}
    execute(ast.fix_missing_locations(ast.Module(body=funcs, type_ignores=[])), test_ns, "<original DM-HLN helper>")
    summary_rows, differences = [], []
    for venue, context in experiment["contexts"].items():
        strata = tuple(context["namespace"]["SETS"])
        scopes = (*strata, "all") if len(strata) > 1 else ("all",)
        for scope in scopes:
            subset = scores[scores.venue.eq(venue)]
            if scope != "all":
                subset = subset[subset["set"].eq(scope)]
            for model, group in subset.groupby("model"):
                summary_rows.append({"venue": venue, "scope": scope, "model": model, "events": len(group),
                                     "trades": int(group.trades.sum()), "total_log_score": group.log_score.sum(),
                                     "mean_log_score": group.log_score.mean(),
                                     "log_score_per_trade": group.log_score.sum() / group.trades.sum(),
                                     "mc_se_total": float(np.sqrt(np.square(group.mc_se.dropna()).sum()))
                                                    if model == "multiphase_gengamma" else np.nan})
            pivot = subset.pivot(index="event", columns="model", values="log_score")
            for benchmark in pivot.columns.drop("multiphase_gengamma"):
                delta = pivot.multiphase_gengamma - pivot[benchmark]
                result = test_ns["dm_test"](delta.to_numpy()) if len(delta) >= 2 and delta.std(ddof=1) > 0 else {}
                differences.append({"venue": venue, "scope": scope, "benchmark": benchmark,
                                    "events": len(delta), "total_difference": delta.sum(),
                                    "mean_difference": delta.mean(),
                                    "paired_se_total": delta.std(ddof=1) * np.sqrt(len(delta)) if len(delta) > 1 else np.nan,
                                    "share_events_model_better": (delta > 0).mean(), **result})
    summary = pd.DataFrame(summary_rows)
    summary["rank"] = summary.groupby(["venue", "scope"]).total_log_score.rank(ascending=False, method="min").astype(int)
    comparison = pd.DataFrame(differences)
    # Original Holm formula; each venue/scope is a family of six native-grid comparisons.
    for _, group in comparison.groupby(["venue", "scope"]):
        for column in ("p_one_sided", "p_two_sided"):
            if column not in comparison:
                continue
            p = group[column].dropna()
            order = np.argsort(p.to_numpy())
            adjusted = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p.to_numpy()[order]))
            comparison.loc[p.index.to_numpy()[order], column + "_holm"] = adjusted
    return summary, comparison


def summarize(experiment):
    """Write the final tables, comparison plot and completion diagnostics."""
    import matplotlib.pyplot as plt
    from plot_hpt_validation import draw_validation_comparison

    summary, comparison = validation_tables(experiment)
    output = experiment["run_root"]
    summary.to_csv(output / "validation_summary.csv", index=False)
    comparison.to_csv(output / "validation_paired_comparisons.csv", index=False)
    active_sets = {venue: context["namespace"]["SETS"] for venue, context in experiment["contexts"].items()}
    draw_validation_comparison(comparison, active_sets, output)
    plt.show()

    final_diagnostics = {}
    for venue, context in experiment["contexts"].items():
        final_diagnostics[venue] = {s: {"K": int(f["spec"]["K"]), "converged": bool(f["converged"]),
                                          "grad_norm": float(f["grad_norm"]), "min_ess": float(f["min_ess"])}
                                    for s, f in context["namespace"]["final_fits"].items()}
    atomic_json(experiment["run_root"] / "results.json", {
        "validation_start": str(experiment["cutoff"].date()), "final_training_diagnostics": final_diagnostics,
        "active_sets": experiment["manifest"]["active_sets"],
        "excluded_events": len(experiment["excluded_records"]),
        "validation_events": int(experiment["records"].partition.eq("validation").sum()),
        "numerically_converged_all_final_fits": all(f["converged"] for v in final_diagnostics.values() for f in v.values()),
        "limitations": ["Fast/slow membership is observed ex post, exactly as in the original model.",
                        "Coverage is restricted to the included venue/strata; omitted events are listed in excluded_events.csv.",
                        "Original numerical reliability gate and fallback remain in effect; inspect all diagnostics.",
                        "Only the native 208-bin predictive score is used; no alteration of coarse-bin likelihoods is introduced."]
    })
    assert source_versions(experiment["root"]) == experiment["source_versions"]
    status(experiment, "completed", final_training_diagnostics=final_diagnostics)
    return summary.sort_values(["venue", "scope", "rank"]), comparison
