"""Fit the constant-background Hawkes and positive-gap ACD review benchmarks."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import special
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from arrival_models import acd_objective, acd_parameters, fit_hawkes, hawkes_expected_bins, normalize
from run_benchmark_review import (
    ANALYSIS, FINAL, PATHS_PER_SEED, RUNS, SEEDS, TITLES,
    archived_nb2, load_period, load_venue, read_json, score_period, timing_scores,
)

HAWKES = "Constant-background Hawkes"
ACD = "Positive-gap Weibull ACD"
UNIFORM = "Uniform timing"


def fit_positive_acd(batches):
    """Fit every positive within-announcement gap, with zero terminal exposure."""
    gaps = [np.diff(batch) for batch in batches]
    if any((gap <= 0).any() for gap in gaps):
        raise ValueError("ACD fits only strictly positive inter-batch durations.")
    pooled = np.concatenate(gaps)
    scale = pooled.mean()
    args = ([gap/scale for gap in gaps], np.zeros(len(gaps)))
    fits = []
    bounds = [(-14, 6), (-14, 14), (-14, 14), (np.log(.12), np.log(5))]
    for a, b, k in ((.15, .70, .65), (.3, .3, 1), (.05, .9, .9), (.35, .55, .4)):
        initial = [np.log(1-a-b), special.logit(a/.995),
                   special.logit(b/(.995-a)), np.log(k)]
        fit = minimize(acd_objective, initial, args=args, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 650, "ftol": 2e-13, "gtol": 1e-5})
        fits.append(fit)
    fit = min(fits, key=lambda candidate: candidate.fun)
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"ACD fit did not converge: {fit.message}")
    omega, a, b, k = acd_parameters(fit.x)
    params = float(omega*scale), float(a), float(b), float(k)
    return params, {
        "omega_us": params[0], "past_duration_weight": params[1],
        "past_mean_weight": params[2], "weibull_shape": params[3],
        "training_positive_gaps": len(pooled), "mean_training_gap_us": float(scale),
        "nll_by_start_in_gap_units": [float(f.fun + len(pooled)*np.log(scale)) for f in fits],
        "converged_starts": sum(bool(f.success) for f in fits),
    }


def acd_expected_gaps(edges, params, paths, seed):
    """Simulate from the model's unconditional mean with the same law for every wait."""
    omega, a, b, shape = params
    initial = omega/(1-a-b)
    scale_w = np.exp(-special.gammaln(1+1/shape))
    elapsed_edges = edges-edges[0]
    exponent = (elapsed_edges/(initial*scale_w))**shape
    first_bin_mass = np.exp(-exponent[:-1]) * -np.expm1(-np.diff(exponent))
    rng = np.random.default_rng(seed)
    gap = initial * scale_w * rng.weibull(shape, paths)
    current = gap[gap <= elapsed_edges[-1]]
    psi = omega + a*current + b*initial
    later = np.zeros(len(edges)-1)
    iterations = 0
    while len(current):
        gap = psi * scale_w * rng.weibull(shape, len(current))
        next_time = current + gap
        keep = next_time <= elapsed_edges[-1]
        current = next_time[keep]
        psi = omega + a*gap[keep] + b*psi[keep]
        bins = np.searchsorted(elapsed_edges, current, side="right")-1
        later += np.bincount(np.minimum(bins, len(later)-1), minlength=len(later))
        iterations += 1
        if iterations > 100000:
            raise RuntimeError("ACD simulation failed to reach the time limit.")
    return first_bin_mass+later/paths, iterations


def restricted_profiles(context):
    edges = context["edges"]
    batches = [np.unique(t) for t in context["raw_times"]]
    windows = edges[[0, -1]]
    batch_count = sum(map(len, batches))
    execution_count = sum(map(len, context["raw_times"]))
    rate = np.array([batch_count/(len(batches)*np.diff(windows)[0])])
    background, alpha, beta, hawkes_diagnostics = fit_hawkes(batches, windows, rate)
    hawkes_mass = hawkes_expected_bins(edges, windows, background, np.ones(1), alpha, beta)
    restricted_hawkes = normalize(hawkes_mass)

    acd, diagnostics = fit_positive_acd(batches)
    samples, lengths = zip(*(acd_expected_gaps(edges, acd, PATHS_PER_SEED, seed)
                             for seed in SEEDS), strict=True)
    restricted_acd = normalize(np.mean(samples, axis=0))
    widths = np.diff(edges)
    test = context["test_counts"]
    seed_scores = [float(timing_scores(test, normalize(sample), widths).timing_bits.sum()/test.sum())
                   for sample in samples]
    diagnostics.update({
        "paths_per_seed": PATHS_PER_SEED, "seeds": list(SEEDS), "iterations_per_seed": list(lengths),
        "heldout_bits_per_trade_by_seed": seed_scores, "heldout_score_range": max(seed_scores)-min(seed_scores),
        "simulated_mean_batch_count": float(np.mean(samples, axis=0).sum()),
    })
    hawkes_diagnostics.update(expected_batch_count=float(hawkes_mass.sum()))
    old_h = context["old_h"]
    exact_old = normalize(hawkes_expected_bins(
        edges, windows, np.array([old_h["mu"]]), np.ones(1), old_h["alpha"], old_h["beta"],
    ))
    profiles = {
        FINAL: context["gg"], UNIFORM: context["uniform"], HAWKES: restricted_hawkes, ACD: restricted_acd,
        "Archived Hawkes (raw)": old_h["q"], "Archived Hawkes (analytic)": exact_old,
        "Archived ACD (raw)": context["old_a"]["q"],
        "Archived ACD (1% uniform)": .99*context["old_a"]["q"]+.01*context["uniform"],
    }
    return profiles, {
        "training_executions": execution_count, "training_batches": batch_count,
        "constant_expected_multiplicity": execution_count/batch_count,
        "hawkes": hawkes_diagnostics, "acd": diagnostics,
    }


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
        profiles, diagnostics[title] = restricted_profiles(context)
        result, event_scores, masses = score_period(
            title, context, profiles, fit_phi, nb2, rng,
            reference_profile=UNIFORM, nb2_models=(UNIFORM, HAWKES, ACD),
        )
        summaries.extend(result)
        events.extend(event_scores)
        bins.extend(masses)
        print(pd.DataFrame(result).loc[:, ["model","pooled_bits_per_trade","gap_vs_mixture","joint_nats_per_trade"]]
              .round(4).to_string(index=False), flush=True)
    summary = pd.DataFrame(summaries).rename(columns={
        "gap_vs_clock": "gap_vs_uniform", "clock_gap_ci_low": "uniform_gap_ci_low",
        "clock_gap_ci_high": "uniform_gap_ci_high",
    })
    summary.to_csv(HERE / "heldout_benchmark_comparison.csv", index=False)
    pd.concat(events, ignore_index=True).to_csv(HERE / "heldout_announcement_scores.csv", index=False)
    pd.concat(bins, ignore_index=True).to_csv(HERE / "heldout_bin_profiles.csv", index=False)
    (HERE / "fit_diagnostics.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
