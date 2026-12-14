"""Fit and score six benchmarks on the frozen pooled CME chronological split."""

import ast
import json
from pathlib import Path
import pickle
import sys

HERE = Path(__file__).resolve().parent
POOLED = HERE.parent
REVIEW = POOLED.parent / "revision" / "benchmark_review"
sys.path[:0] = [str(POOLED), str(REVIEW)]

from run_pooled_cme import WORKFLOW, prepare, timeframe

timeframe.configure_runtime()

import numpy as np
import pandas as pd

from arrival_models import fit_hawkes, hawkes_expected_bins, normalize
from hpt_timeframes.benchmarks import BENCHMARK_NAMES, MODEL_NAME, atomic_csv
from hpt_timeframes_regularized.timing_metrics import timing_scores
from hpt_train_validation import (
    BENCH_SOURCE, atomic_json, execute, fit_benchmark_task, read_cells, sha256_file, source_cell,
)
from restricted.run_restricted_review import PATHS_PER_SEED, SEEDS, acd_expected_gaps, fit_positive_acd

LABELS = {
    MODEL_NAME: "Generalized-gamma mixture (K = 4)",
    "poisson_homogeneous": "Constant rate",
    "powerlaw_omori": "Omori power law",
    "hawkes": "Constant-background Hawkes",
    "acd_weibull": "Positive-gap Weibull ACD",
    "mixture_exponentials": "Exponential mixture",
    "single_gamma": "Single gamma",
}
DRAWS = 9999
BOOTSTRAP_SEED = 20261130


def verify_split(run, summary):
    directory = run["directory"]
    if directory.name != summary["run_key"] or json.loads(json.dumps(run["manifest"])) != json.loads(
        (directory / "manifest.json").read_text()
    ):
        raise RuntimeError("Reconstructed pooled run differs from the archived manifest.")
    frozen = json.loads((directory / "frozen_training.json").read_text())
    if sha256_file(directory / "final_fits.pkl") != frozen["fit_sha256"]:
        raise RuntimeError("Frozen mixture file hash mismatch.")
    archived = pd.read_csv(directory / "split_events.csv")
    columns = ["event", "date", "trades", "partition"]
    current = run["records"].copy()
    current["date"] = pd.to_datetime(current.date).dt.strftime("%Y-%m-%d")
    pd.testing.assert_frame_equal(
        current[columns].sort_values("event", ignore_index=True),
        archived[columns].sort_values("event", ignore_index=True),
    )
    train = current.loc[current.partition.eq("train")]
    test = current.loc[current.partition.eq("test")]
    if set(train.event) & set(test.event) or train.date.max() >= test.date.min():
        raise RuntimeError("Pooled split has overlapping training and test observations.")
    if run["ns"]["EVENT_NAMES"] != frozen["train_events"] or set(train.event) != set(frozen["train_events"]):
        raise RuntimeError("Frozen mixture training membership mismatch.")
    return frozen


def restricted_fitters(edges, fit_phi):
    def fit_hawkes_benchmark(Y, delays, names):
        batches = [np.unique(times) for times in delays]
        n_batches = sum(map(len, batches))
        bounds = edges[[0, -1]]
        initial = np.array([n_batches / (len(batches) * np.diff(bounds)[0])])
        background, alpha, beta, diagnostics = fit_hawkes(batches, bounds, initial)
        mass = hawkes_expected_bins(edges, bounds, background, np.ones(1), alpha, beta)
        q = normalize(mass)
        amplitude = Y.sum(axis=1).mean()
        return dict(q=q, A=amplitude, phi=fit_phi(Y, amplitude * q[None, :]),
                    training_batches=n_batches, mean_predicted_batches=mass.sum(),
                    diagnostics=diagnostics)

    def fit_acd_benchmark(Y, delays, names):
        batches = [np.unique(times) for times in delays]
        params, diagnostics = fit_positive_acd(batches)
        samples, lengths = zip(*(acd_expected_gaps(edges, params, PATHS_PER_SEED, seed)
                                 for seed in SEEDS), strict=True)
        q = normalize(np.mean(samples, axis=0))
        amplitude = Y.sum(axis=1).mean()
        diagnostics.update(paths_per_seed=PATHS_PER_SEED, seeds=list(SEEDS),
                           iterations_per_seed=list(lengths),
                           mean_predicted_batches=np.mean(samples, axis=0).sum())
        return dict(q=q, A=amplitude, phi=fit_phi(Y, amplitude * q[None, :]),
                    diagnostics=diagnostics, seed_profiles=[normalize(sample) for sample in samples])

    return {"hawkes": fit_hawkes_benchmark, "acd_weibull": fit_acd_benchmark}


def training_fits(run, frozen):
    cells = read_cells(WORKFLOW / BENCH_SOURCE)
    config = ast.parse(source_cell(cells, "Configuration"))
    end = next(i for i, node in enumerate(config.body) if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "RUN_DIR" for target in node.targets))
    ns = {"__name__": "__main__", "print": lambda *args, **kwargs: None}
    execute(ast.Module(body=config.body[:end], type_ignores=[]), ns, "<benchmark configuration>")
    ns.update({name: run["ns"][name] for name in ("Y_ALL", "EVENT_NAMES", "EDGES", "LN_EDGES", "delays_by_event")})
    ns["BIN_WIDTHS"] = np.diff(ns["EDGES"])
    for title, code in cells:
        if title.startswith(("Evaluation framework", "Benchmark")):
            execute(code, ns, f"<{BENCH_SOURCE}: {title}>")
    source_files = (
        WORKFLOW / BENCH_SOURCE, WORKFLOW / "hpt_train_validation.py",
        REVIEW / "arrival_models.py", REVIEW / "restricted" / "run_restricted_review.py",
        REVIEW / "run_benchmark_review.py", Path(__file__),
    )
    provenance = {
        "pooled_model_run": run["manifest"]["run_key"],
        "pooled_frozen_fit_sha256": frozen["fit_sha256"],
        "input_sha256": run["manifest"]["input_sha256"],
        "runtime": run["manifest"]["runtime"],
        "source_sha256": {str(path.relative_to(POOLED.parent)): sha256_file(path) for path in source_files},
    }
    cache = HERE / "cache" / timeframe.manifest_key(provenance)
    cache.mkdir(parents=True, exist_ok=True)
    Y, names, edges = ns["Y_ALL"], ns["EVENT_NAMES"], ns["EDGES"]
    delays = [ns["delays_by_event"][name] for name in names]
    if set(ns["BENCHMARKS"]) != BENCHMARK_NAMES:
        raise RuntimeError("Benchmark inventory differs from the original six models.")
    fitters = {key: entry["fit_fn"] for key, entry in ns["BENCHMARKS"].items()}
    fitters.update(restricted_fitters(edges, ns["fit_phi"]))
    fits, audit = {}, {}
    for key, fit in fitters.items():
        path = cache / f"{key}.pkl"
        result = fit_benchmark_task("CME", "pooled", key, fit, Y, delays, names, path, provenance)
        with path.open("rb") as stream:
            saved = pickle.load(stream)
        if saved["training_names"] != names or saved["provenance"] != provenance:
            raise RuntimeError(f"Training provenance mismatch for {key}.")
        fits[key] = saved["model"]
        audit[key] = {
            "file": str(path.relative_to(HERE)), "sha256": sha256_file(path),
            "seconds": saved["seconds"], "warnings": saved["warnings"],
        }
        print(f"{LABELS[key]} {'cached' if result['cache_hit'] else 'fitted'}", flush=True)
    atomic_json(HERE / "fit_manifest.json", dict(provenance, training_events=names, benchmarks=audit))
    return fits, ns["nb2_loglik_per_event"]


def score(run, summary, fits, nb2):
    archive = run["directory"]
    test = run["test"]
    Y = run["test_counts"]
    edges = run["ns"]["EDGES"]
    widths = np.diff(edges)
    totals = Y.sum(axis=1)
    dates = pd.to_datetime(test.date).dt.strftime("%Y-%m-%d").to_numpy()
    empirical = Y.sum(axis=0) / totals.sum()
    old_profile = pd.read_csv(archive / "timing_profile.csv", float_precision="round_trip")
    np.testing.assert_array_equal(edges[:-1], old_profile.lower_us)
    np.testing.assert_array_equal(edges[1:], old_profile.upper_us)
    np.testing.assert_allclose(empirical, old_profile.heldout_probability, atol=1e-15)
    np.testing.assert_array_equal(totals, test.trades)
    old_joint = pd.read_csv(archive / "test_scores.csv", float_precision="round_trip").set_index("event").loc[test.event]
    np.testing.assert_array_equal(totals, old_joint.trades)
    np.testing.assert_array_equal(dates, old_joint.date)
    profiles = {MODEL_NAME: old_profile.fitted_probability.to_numpy()}
    profiles.update({key: model["q"] for key, model in fits.items()})
    fitted_bits = timing_scores(Y, profiles[MODEL_NAME], widths).timing_bits.to_numpy()
    np.testing.assert_allclose(fitted_bits.sum() / totals.sum(), summary["pooled_timing_bits_per_trade"], atol=1e-12)
    np.testing.assert_allclose(old_joint.log_score.sum() / totals.sum(), summary["test_log_score_per_trade"], atol=1e-12)
    codes, distinct_dates = pd.factorize(dates, sort=False)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(distinct_dates), size=(DRAWS, len(distinct_dates)))
    denominators = np.bincount(codes, weights=totals)[draws].sum(axis=1)
    rows, event_rows, bin_rows = [], [], []
    for key, q in profiles.items():
        if q.shape != widths.shape or not np.isfinite(q).all() or np.any(q < 0):
            raise RuntimeError(f"Invalid timing profile for {key}.")
        if np.any(Y[:, q == 0]):
            raise RuntimeError(f"Zero predictive mass on a held-out execution bin for {key}.")
        np.testing.assert_allclose(q.sum(), 1, atol=1e-12)
        event = timing_scores(Y, q, widths)
        joint = old_joint.log_score.to_numpy()
        if key != MODEL_NAME:
            model = fits[key]
            if not np.isfinite([model["A"], model["phi"]]).all() or min(model["A"], model["phi"]) <= 0:
                raise RuntimeError(f"Invalid count parameters for {key}.")
            joint = nb2(Y, model["A"] * q[None, :], model["phi"])
        if not np.isfinite(joint).all():
            raise RuntimeError(f"Nonfinite joint count score for {key}.")
        delta = event.timing_bits.to_numpy() - fitted_bits
        boot = np.bincount(codes, weights=delta)[draws].sum(axis=1) / denominators
        low, high = np.quantile(boot, [.025, .975])
        rows.append(dict(
            key=key, model=LABELS[key], pooled_bits_per_trade=event.timing_bits.sum() / totals.sum(),
            announcement_mean_bits_per_trade=event.bits_per_trade.mean(),
            gap_vs_mixture=delta.sum() / totals.sum(), gap_ci_low=low, gap_ci_high=high,
            pooled_timing_tv=.5 * np.abs(empirical - q).sum(), joint_nats_per_trade=joint.sum() / totals.sum(),
            test_announcements=len(Y), test_dates=len(distinct_dates), test_trades=int(totals.sum()),
        ))
        event_rows.append(event.assign(key=key, event=test.event.to_numpy(), date=dates,
                                       timing_gap_bits=delta, joint_log_score=joint))
        bin_rows.append(pd.DataFrame(dict(key=key, lower_us=edges[:-1], upper_us=edges[1:],
                                          fitted_mass=q, heldout_mass=empirical)))
    table = pd.DataFrame(rows).sort_values("pooled_bits_per_trade", ascending=False)
    table.insert(0, "timing_rank", np.arange(1, len(table) + 1))
    table["joint_rank"] = table.joint_nats_per_trade.rank(ascending=False, method="min").astype(int)
    atomic_csv(HERE / "heldout_benchmark_comparison.csv", table)
    atomic_csv(HERE / "heldout_announcement_scores.csv", pd.concat(event_rows, ignore_index=True))
    atomic_csv(HERE / "fitted_bin_profiles.csv", pd.concat(bin_rows, ignore_index=True))

    def json_value(value):
        if isinstance(value, dict):
            return {key: json_value(v) for key, v in value.items()}
        if isinstance(value, (list, tuple, np.ndarray)):
            return [json_value(v) for v in value]
        if isinstance(value, np.generic):
            return value.item()
        return value

    parameters = {
        key: json_value({field: value for field, value in model.items() if field not in {"q", "seed_profiles"}})
        for key, model in fits.items()
    }
    acd_scores = [float(timing_scores(Y, q, widths).timing_bits.sum() / totals.sum())
                  for q in fits["acd_weibull"]["seed_profiles"]]
    parameters["acd_weibull"]["diagnostics"].update(
        heldout_timing_by_seed=acd_scores, heldout_timing_range=max(acd_scores) - min(acd_scores),
    )
    atomic_json(HERE / "benchmark_parameters.json", parameters)
    return table


def main():
    summary = json.loads((POOLED / "summary.json").read_text())
    run = prepare()
    frozen = verify_split(run, summary)
    fits, nb2 = training_fits(run, frozen)
    table = score(run, summary, fits, nb2)
    print(table[["model", "pooled_bits_per_trade", "gap_vs_mixture", "gap_ci_low", "gap_ci_high",
                 "pooled_timing_tv", "joint_nats_per_trade"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
