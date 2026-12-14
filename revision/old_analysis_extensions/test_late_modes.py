"""Date-bootstrap checks of peak–trough–peak structure in the local Eurex profiles.

A unimodal rate cannot have two ordered disjoint windows with rates above that
of a disjoint window between them. A two-hump claim therefore requires both
peak-minus-trough contrasts to be positive. For a fixed triple this is an
intersection-union test. For a scan, the bootstrap maximum absolute centered
t-statistic across disjoint window pairs provides a simultaneous threshold.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from plot_late_group_comparison import BONDS, EDGES_MS, EQUITY, event_profiles, load_eurex_profile_inputs

HERE = Path(__file__).resolve().parent
REQUESTED = {
    EQUITY: ((37, 43), (43, 48), (48, 57)),
    BONDS: ((30, 40), (40, 47), (47, 53)),
}
DRAWS = 9999
MIN_WIDTH_MS = 2
MAX_WIDTH_MS = 10


def tail(bootstrap, cutoff):
    return (1 + np.count_nonzero(bootstrap >= cutoff)) / (1 + len(bootstrap))


def bootstrap_scan(values, weights, left, right):
    sample_mean = values.mean(axis=0)
    centered = values - sample_mean
    sampling_error = weights @ centered
    contrast_sd = (centered[:, left] - centered[:, right]).std(axis=0, ddof=1) / np.sqrt(len(values))
    if np.any(contrast_sd <= 0):
        raise ValueError("The window pair family contains a zero-variance contrast.")
    t_values = (sample_mean[left] - sample_mean[right]) / contrast_sd
    maximum = np.zeros(len(weights))
    # Process the window pairs in batches to keep the bootstrap arrays small.
    for start in range(0, len(left), 256):
        batch = slice(start, start + 256)
        errors = (sampling_error[:, left[batch]] - sampling_error[:, right[batch]]) / contrast_sd[batch]
        maximum = np.maximum(maximum, np.max(np.abs(errors), axis=1))
    return sample_mean, sampling_error, contrast_sd, t_values, maximum


def best_triple(windows, left, right, t_values):
    stats = np.full((len(windows), len(windows)), np.nan)
    stats[left, right] = t_values
    stats[right, left] = -t_values
    strongest = -np.inf
    winning = None
    for i, (middle_low, middle_high) in enumerate(windows):
        before = np.flatnonzero(windows[:, 1] <= middle_low)
        after = np.flatnonzero(windows[:, 0] >= middle_high)
        if not len(before) or not len(after):
            continue
        a = before[np.argmax(stats[before, i])]
        b = after[np.argmax(stats[after, i])]
        joint = min(stats[a, i], stats[b, i])
        if joint > strongest:
            strongest = joint
            winning = np.array([a, i, b])
    return strongest, winning


def fixed_window_details(triple, mean, error, se_matrix):
    earlier, trough, later = triple
    differences = mean[[earlier, later]] - mean[trough]
    errors = error[:, [earlier, later]] - error[:, trough, None]
    lower, upper = np.quantile(errors + differences, [.025, .975], axis=0)
    ses = se_matrix[[earlier, later], trough]
    p_values = [tail(errors[:, i], difference) for i, difference in enumerate(differences)]
    return mean[triple], differences, lower, upper, p_values, min(differences / ses)


def scan_setup(n):
    indices = np.random.default_rng(20261130).integers(n, size=(DRAWS, n))
    weights = np.zeros(indices.shape)
    np.add.at(weights, (np.arange(DRAWS)[:, None], indices), 1 / n)
    windows = np.array([(lo, hi) for lo in EDGES_MS[:-1] for hi in EDGES_MS
                        if MIN_WIDTH_MS <= hi - lo <= MAX_WIDTH_MS])
    means_by_window = ((EDGES_MS[:-1, None] >= windows[:, 0])
                       & (EDGES_MS[1:, None] <= windows[:, 1])) / np.diff(windows, axis=1).ravel()
    return weights, windows, means_by_window


def main():
    events, trades = load_eurex_profile_inputs()
    n = len(events)
    if events.release_date.nunique() != n:
        raise ValueError("Expected one recorded event per Eurex release date.")
    weights, windows, means_by_window = scan_setup(n)
    window_index = {tuple(window): i for i, window in enumerate(windows)}
    left, right = np.nonzero(windows[:, 1, None] <= windows[:, 0])

    rows, result_null = [], {}
    for label, group in ((EQUITY, "equity"), (BONDS, "government_bond")):
        profiles = event_profiles(trades.loc[trades.product_group.eq(group)], events.index)
        for metric, profile in profiles.items():
            mean, error, se, t_values, maximum = bootstrap_scan(profile @ means_by_window, weights, left, right)
            result_null[label, metric] = maximum
            se_matrix = np.full((len(windows), len(windows)), np.nan)
            se_matrix[left, right] = se_matrix[right, left] = se
            proposed = np.array([window_index[window] for window in REQUESTED[label]])
            best_t, best = best_triple(windows, left, right, t_values)
            for case, trio in (("proposed bands", proposed), ("strongest scanned bands", best)):
                levels, delta, low, high, p_one, test_t = fixed_window_details(trio, mean, error, se_matrix)
                if case == "strongest scanned bands":
                    np.testing.assert_allclose(test_t, best_t)
                rows.append({
                    "group": label, "metric": metric, "case": case, "release_dates": n,
                    "early_window": f"{windows[trio[0], 0]}–{windows[trio[0], 1]}",
                    "trough_window": f"{windows[trio[1], 0]}–{windows[trio[1], 1]}",
                    "late_window": f"{windows[trio[2], 0]}–{windows[trio[2], 1]}",
                    "early_level": levels[0], "trough_level": levels[1], "late_level": levels[2],
                    "early_minus_trough": delta[0], "early_ci_low": low[0], "early_ci_high": high[0],
                    "late_minus_trough": delta[1], "late_ci_low": low[1], "late_ci_high": high[1],
                    "early_p_nominal": p_one[0], "late_p_nominal": p_one[1],
                    "both_above_trough_p_nominal": max(p_one), "min_t": test_t,
                    "p_adjusted_within_profile": tail(maximum, test_t),
                })

    global_maximum = np.max(list(result_null.values()), axis=0)
    result = pd.DataFrame(rows)
    result["p_adjusted_all_four_profiles"] = [tail(global_maximum, t) for t in result.min_t]
    result.to_csv(HERE / "late_eurex_two_hump_tests.csv", index=False)
    print(f"{n} dates, {len(windows)} windows, {len(left)} disjoint pairwise contrasts per profile")
    print(result[["group", "metric", "case", "early_window", "trough_window", "late_window",
                  "both_above_trough_p_nominal", "min_t", "p_adjusted_within_profile",
                  "p_adjusted_all_four_profiles"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
