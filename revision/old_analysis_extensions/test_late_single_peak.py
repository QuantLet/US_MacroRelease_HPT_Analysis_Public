"""Test for a single interior rise and fall in the late Eurex mean profiles.

The peak window must exceed both flanks. The full scan allows gaps and
unequal widths. A sensitivity requires three contiguous equal-width windows.
All tests resample release dates and correct for window selection.
"""
import numpy as np
import pandas as pd

from plot_late_group_comparison import BONDS, EDGES_MS, EQUITY, event_profiles, load_eurex_profile_inputs
from test_late_modes import HERE, best_triple, bootstrap_scan, scan_setup, tail

POOLED = "All selected futures"


def adjacent_triples(windows):
    index = {tuple(w): i for i, w in enumerate(windows)}
    return np.array([(index[(a - (b-a), a)], i, index[(b, b + (b-a))])
                     for i, (a, b) in enumerate(windows)
                     if (a - (b-a), a) in index and (b, b + (b-a)) in index])


def best_adjacent(triples, windows, left, right, t_values):
    t = np.full((len(windows), len(windows)), np.nan)
    t[left, right] = t_values
    a, b, c = triples.T
    strength = np.minimum(-t[a, b], t[b, c])
    winner = strength.argmax()
    return strength[winner], triples[winner]


def scan_designs(profiles, weights, windows, basis):
    triples = adjacent_triples(windows)
    designs = {
        "all ordered windows": np.nonzero(windows[:, 1, None] <= windows[:, 0]),
        "adjacent equal-width windows": np.unique(
            np.vstack([triples[:, :2], triples[:, 1:]]), axis=0,
        ).T,
    }
    rows = []
    for design, (left, right) in designs.items():
        results = []
        for (group, metric), series in profiles.items():
            mean, _, se, t_values, maximum = bootstrap_scan(series @ basis, weights, left, right)
            if design == "all ordered windows":
                score, triple = best_triple(windows, left, right, -t_values)
            else:
                score, triple = best_adjacent(triples, windows, left, right, t_values)
            se_matrix = np.full((len(windows), len(windows)), np.nan)
            se_matrix[left, right] = se_matrix[right, left] = se
            a, b, c = triple
            contrasts = mean[b] - mean[[a, c]]
            errors = se_matrix[b, [a, c]]
            np.testing.assert_allclose(score, min(contrasts / errors))
            peak_bin = series.mean(axis=0).argmax()
            bin_stability = np.mean((weights @ series).argmax(axis=1) == peak_bin)
            results.append((group, metric, triple, contrasts, errors, score, maximum, peak_bin, bin_stability))

        joint_maximum = np.max([entry[6] for entry in results if entry[0] != POOLED], axis=0)
        for group, metric, triple, delta, se, score, maximum, peak_bin, stability in results:
            reference = joint_maximum if group != POOLED else maximum
            critical = np.quantile(reference, .95)
            labels = [f"{lo}–{hi}" for lo, hi in windows[triple]]
            rows.append(dict(
                group=group, metric=metric, release_dates=next(iter(profiles.values())).shape[0],
                design=design, left_window_ms=labels[0], peak_window_ms=labels[1], right_window_ms=labels[2],
                highest_sample_bin_ms=f"{EDGES_MS[peak_bin]}–{EDGES_MS[peak_bin+1]}",
                bootstrap_frequency_of_highest_bin=stability,
                peak_minus_left=delta[0], left_simultaneous_low=delta[0] - critical*se[0],
                left_simultaneous_high=delta[0] + critical*se[0],
                peak_minus_right=delta[1], right_simultaneous_low=delta[1] - critical*se[1],
                right_simultaneous_high=delta[1] + critical*se[1], min_t=score,
                p_adjusted_within_profile=tail(maximum, score),
                p_adjusted_across_group_outcomes=tail(joint_maximum, score) if group != POOLED else np.nan,
            ))
    return pd.DataFrame(rows)


def main():
    events, trades = load_eurex_profile_inputs()
    if events.release_date.nunique() != len(events):
        raise ValueError("Expected one recorded event per Eurex release date.")
    profiles = {}
    for group, sample in (
        (EQUITY, trades.loc[trades.product_group.eq("equity")]),
        (BONDS, trades.loc[trades.product_group.eq("government_bond")]),
        (POOLED, trades),
    ):
        for metric, series in event_profiles(sample, events.index).items():
            profiles[group, metric] = series
    result = scan_designs(profiles, *scan_setup(len(events)))
    result.to_csv(HERE / "late_eurex_single_peak_tests.csv", index=False)
    print(result[["group", "metric", "design", "peak_window_ms", "highest_sample_bin_ms",
                  "p_adjusted_within_profile", "p_adjusted_across_group_outcomes"]].to_string(index=False))


if __name__ == "__main__":
    main()
