"""Fit isolated Hawkes and ACD review benchmarks on the final frozen splits."""
import ast
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
from scipy import special
from scipy.optimize import minimize

from arrival_models import (
    acd_expected_bins, fit_acd, fit_first_arrival, fit_hawkes, fit_release_clock,
    hawkes_expected_bins, normalize,
)

HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parents[1] / "workflow"
sys.path.insert(0, str(WORKFLOW))
from hpt_timeframes.run import load_venue
from hpt_timeframes_regularized.timing_metrics import MODEL_NAME, timing_scores
from hpt_train_validation import BENCH_SOURCE, read_cells, source_cell

RUNS = WORKFLOW / "hpt_timeframes_regularized" / "runs"
ANALYSIS = RUNS.parent / "analysis"
TITLES = {
    "eurex_before_2021": "Eurex before January 2021",
    "eurex_from_2021": "Eurex from January 2021",
    "cme_before_2024_04": "CME before April 2024",
    "cme_from_2024_04": "CME from April 2024",
}
H = "Release-aware Hawkes"
A = "Release-aware Weibull ACD"
BASELINE = "Release clock"
FINAL = "Generalized-gamma mixture"
PATHS_PER_SEED = 32768
SEEDS = (24329, 79511)
BACKSTOP = 0.0001


def read_json(path):
    return json.loads(path.read_text())


def archived_nb2():
    code = source_cell(read_cells(WORKFLOW / BENCH_SOURCE), "Evaluation framework")
    definitions = [fn for fn in ast.parse(code).body
                   if isinstance(fn, ast.FunctionDef) and fn.name in {"nb2_loglik_per_event", "fit_phi"}]
    if len(definitions) != 2:
        raise ValueError("The original count scoring functions are unavailable.")
    namespace = {"np": np, "sps": special, "minimize": minimize}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "<archived NB2>", "exec"), namespace)
    return namespace["fit_phi"], namespace["nb2_loglik_per_event"]


def benchmark_fit(directory, frozen, name):
    path = directory / "cache" / f"train_{name}.pkl"
    record = frozen["benchmarks"][name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Frozen benchmark hash mismatch for {name}")
    with path.open("rb") as stream:
        fit = pickle.load(stream)
    if fit["training_names"] != frozen["training_names"]:
        raise ValueError(f"Training membership mismatch for {name}")
    return fit["model"]


def load_period(row, venue_data, predictions, published):
    source, provenance = venue_data
    period = RUNS / row.period / row.run_key
    directory = period / "benchmarks"
    directory = directory / read_json(directory / "latest.json")["run_key"]
    frozen = read_json(directory / "frozen_training.json")
    membership = pd.read_csv(period / "split_events.csv")
    train = membership.loc[membership.partition.eq("train")]
    test = membership.loc[membership.partition.eq("test")]
    manifest = read_json(directory / "manifest.json")
    if (manifest["input_sha256"] != provenance["input_sha256"]
            or membership.event.duplicated().any()
            or set(train.event) != set(frozen["training_names"])
            or set(test.event) != set(frozen["test_names"])
            or train.date.max() >= test.date.min()
            or set(train.event) & set(test.event)):
        raise ValueError("Archived benchmark membership or source data have changed.")
    train = train.set_index("event").loc[frozen["training_names"]].reset_index()
    test = test.set_index("event").loc[frozen["test_names"]].reset_index()
    train_data = source["Y_ALL"][[source["EVENT_NAMES"].index(e) for e in train.event]]
    test_data = source["Y_ALL"][[source["EVENT_NAMES"].index(e) for e in test.event]]
    if hashlib.sha256(train_data.tobytes()).hexdigest() != manifest["counts_sha256"]:
        raise ValueError("Archived benchmark training counts have changed.")
    np.testing.assert_array_equal(train_data.sum(axis=1), train.trades)
    np.testing.assert_array_equal(test_data.sum(axis=1), test.trades)
    edges = source["EDGES"]
    widths = np.diff(edges)
    uniform = widths/widths.sum()
    title = TITLES[row.period]
    gg_rows = predictions.loc[predictions.timeframe.eq(title) & predictions.event.eq(test.event.iloc[0])]
    np.testing.assert_allclose(gg_rows.bin_start_us, edges[:-1])
    np.testing.assert_allclose(gg_rows.bin_end_us, edges[1:])
    gg = normalize(gg_rows.fitted_density_per_us.to_numpy()*widths)
    old_h = benchmark_fit(directory, frozen, "hawkes")
    old_a = benchmark_fit(directory, frozen, "acd_weibull")
    for name, q in ((MODEL_NAME, gg), ("hawkes", old_h["q"]), ("acd_weibull", old_a["q"])):
        expected, = published.loc[published.timeframe.eq(title) & published.model.eq(name), "pooled_bits_per_trade"]
        actual = timing_scores(test_data, q, widths).timing_bits.sum()/test_data.sum()
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
    joint = pd.read_csv(period / "test_scores.csv").set_index("event").loc[test.event, "log_score"].to_numpy()
    return dict(gg=gg, gg_joint=joint, old_h=old_h, old_a=old_a, edges=edges, uniform=uniform, test=test,
                train_counts=train_data, test_counts=test_data,
                raw_times=[source["delays_by_event"][name] for name in train.event])


def fit_profiles(context):
    edges = context["edges"]
    raw = context["raw_times"]
    batches = [np.unique(t) for t in raw]
    cuts, rates, marks = fit_release_clock(edges, raw, batches)
    base = normalize(hawkes_expected_bins(edges, cuts, rates, marks, 0, 1))
    hawkes_rates, alpha, beta, h_diag = fit_hawkes(batches, cuts, rates)
    hawkes = normalize(hawkes_expected_bins(edges, cuts, hawkes_rates, marks, alpha, beta))
    acd, clock, a_diag = fit_acd(batches, cuts, rates)
    first = fit_first_arrival(np.array([t[0]-edges[0] for t in batches]), edges[-1]-edges[0])
    a_samples, runs = zip(*(acd_expected_bins(edges, cuts, marks, clock, acd, first, PATHS_PER_SEED, seed)
                            for seed in SEEDS), strict=True)
    a_mean = np.mean(a_samples, axis=0)
    a_q = (1-BACKSTOP)*(a_mean/a_mean.sum()) + BACKSTOP*base
    widths = np.diff(edges)
    test_counts = context["test_counts"]
    seed_profiles = [(1-BACKSTOP)*(mass/mass.sum()) + BACKSTOP*base for mass in a_samples]
    seed_scores = [float(timing_scores(test_counts, q, widths).timing_bits.sum()/test_counts.sum())
                   for q in seed_profiles]
    a_diag.update(
        omega=float(acd[0]), past_duration_weight=float(acd[1]), past_mean_weight=float(acd[2]),
        weibull_shape=float(acd[3]), first_arrival_log_mean=first[0], first_arrival_log_sd=first[1],
        paths_per_seed=PATHS_PER_SEED, simulation_seeds=list(SEEDS), iterations_by_seed=list(runs),
        seed_test_scores=seed_scores, seed_score_range=max(seed_scores)-min(seed_scores),
        seed_profile_tv=float(.5*np.abs(seed_profiles[0]-seed_profiles[1]).sum()),
        zero_bins_before_backstop=int(np.count_nonzero(a_mean <= 0)), backstop_mass=BACKSTOP,
        unsmoothed_pooled_bits=float(timing_scores(test_counts, a_mean/a_mean.sum(), widths).timing_bits.sum()/test_counts.sum()),
    )
    info = {
        "training_executions": sum(map(len, raw)), "training_timestamp_batches": sum(map(len, batches)),
        "clock_edges_us": cuts.tolist(), "release_clock_rates_per_us": rates.tolist(),
        "execution_multiplicity_by_band": marks.tolist(), "hawkes": h_diag, "acd": a_diag,
    }
    exact_old_h = normalize(hawkes_expected_bins(
        edges, edges[[0, -1]], np.array([context["old_h"]["mu"]]), np.ones(1),
        context["old_h"]["alpha"], context["old_h"]["beta"],
    ))
    profiles = {
        FINAL: context["gg"], BASELINE: base, H: hawkes, A: a_q,
        "Archived Hawkes (raw)": context["old_h"]["q"],
        "Archived ACD (raw)": context["old_a"]["q"],
        "Archived Hawkes (analytic)": exact_old_h,
        "Archived ACD (1% uniform)": .99*context["old_a"]["q"]+.01*context["uniform"],
    }
    return profiles, info


def score_period(title, context, profiles, fit_phi, nb2, rng, *,
                 reference_profile=BASELINE, nb2_models=(BASELINE, H, A)):
    test = context["test"]
    counts = context["test_counts"]
    totals = counts.sum(axis=1)
    widths = np.diff(context["edges"])
    train = context["train_counts"]
    amplitude = train.sum(axis=1).mean()
    fitted = timing_scores(counts, context["gg"], widths).timing_bits.to_numpy()
    clock = timing_scores(counts, profiles[reference_profile], widths).timing_bits.to_numpy()
    empirical = counts.sum(axis=0)/totals.sum()
    date_codes, dates = pd.factorize(test.date, sort=False)
    bootstrap = rng.integers(len(dates), size=(9999, len(dates)))
    dates_total = np.bincount(date_codes, weights=totals)
    denominator = dates_total[bootstrap].sum(axis=1)
    rows, events, bins = [], [], []
    for name, q in profiles.items():
        result = timing_scores(counts, q, widths)
        bits = result.timing_bits.to_numpy()
        diff = bits-fitted
        date_diff = np.bincount(date_codes, weights=diff)
        lo, hi = np.quantile(date_diff[bootstrap].sum(axis=1)/denominator, [.025, .975])
        clock_diff = bits-clock
        clock_date_diff = np.bincount(date_codes, weights=clock_diff)
        clock_lo, clock_hi = np.quantile(clock_date_diff[bootstrap].sum(axis=1)/denominator, [.025, .975])
        if name == FINAL:
            joint, phi = context["gg_joint"], np.nan
        elif name in nb2_models:
            mu = amplitude*q[None, :]
            phi = fit_phi(train, mu)
            joint = nb2(counts, mu, phi)
        else:
            joint, phi = np.full(len(totals), np.nan), np.nan
        rows.append(dict(
            timeframe=title, model=name, test_announcements=len(totals), test_dates=len(dates),
            test_executions=int(totals.sum()), pooled_bits_per_trade=result.timing_bits.sum()/totals.sum(),
            event_mean_bits_per_trade=result.bits_per_trade.mean(), gap_vs_mixture=diff.sum()/totals.sum(),
            gap_ci_low=lo, gap_ci_high=hi, pooled_timing_tv=.5*np.abs(empirical-q).sum(),
            gap_vs_clock=clock_diff.sum()/totals.sum(), clock_gap_ci_low=clock_lo, clock_gap_ci_high=clock_hi,
            exact_zero_bins=int(np.count_nonzero(q == 0)), trades_in_zero_bins=int(counts[:, q == 0].sum()),
            joint_nats_per_trade=joint.sum()/totals.sum(), nb2_phi=phi,
        ))
        events.append(result.assign(timeframe=title, model=name, event=list(test.event), date=list(test.date),
                                    joint_log_score=joint, timing_gap_bits=diff))
        bins.append(pd.DataFrame(dict(timeframe=title, model=name, bin_start_us=context["edges"][:-1],
                                     bin_end_us=context["edges"][1:], fitted_mass=q, observed_mass=empirical)))
    return rows, events, bins


def main():
    report = ANALYSIS / Path(read_json(ANALYSIS / "latest.json")["report_directory"]).name / "tables"
    predictions = pd.read_csv(report / "conditional_timing_test_predictions.csv", float_precision="round_trip")
    published = pd.read_csv(report / "conditional_timing_test_summary.csv", float_precision="round_trip")
    fit_phi, nb2 = archived_nb2()
    rng = np.random.default_rng(20261130)
    venues, diagnostics = {}, {}
    summaries, events, bins = [], [], []
    for row in pd.read_csv(RUNS / "summary.csv").itertuples(index=False):
        title = TITLES[row.period]
        if row.venue not in venues:
            source, _, provenance = load_venue(row.venue)
            venues[row.venue] = source, provenance
        context = load_period(row, venues[row.venue], predictions, published)
        print(f"Fitting {title} on {row.train_events} training announcements", flush=True)
        profiles, diagnostics[title] = fit_profiles(context)
        results, event_scores, bin_profiles = score_period(title, context, profiles, fit_phi, nb2, rng)
        summaries.extend(results)
        events.extend(event_scores)
        bins.extend(bin_profiles)
        print(pd.DataFrame(results).loc[:, ["model","pooled_bits_per_trade","gap_vs_mixture","joint_nats_per_trade"]]
              .round(4).to_string(index=False), flush=True)
    pd.DataFrame(summaries).to_csv(HERE / "heldout_benchmark_comparison.csv", index=False)
    pd.concat(events, ignore_index=True).to_csv(HERE / "heldout_announcement_scores.csv", index=False)
    pd.concat(bins, ignore_index=True).to_csv(HERE / "heldout_bin_profiles.csv", index=False)
    (HERE / "fit_diagnostics.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
