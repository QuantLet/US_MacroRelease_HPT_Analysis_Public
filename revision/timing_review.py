"""Evaluate objective timing breaks, cutoff sensitivity and the reported late hump."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import xlogy

from reaction_data import BROAD_GROUPS
from release_surprise_settings import PMI


CUTOFF_DATE = pd.Timestamp("2023-01-01")
CAPTURE_US = 100_000
ORIGINAL_BOUNDARIES = {"EUREX": (2.5, 80, 30_000), "CME": (18, 80, 80_000)}
N_SEGMENTS = 8
MIN_BINS = 3
UNIFORM_MIX = .001


def timing_edges(bins):
    return np.unique(np.r_[0, np.rint(np.geomspace(1, CAPTURE_US * 1000, bins)).astype("int64")])


def event_histograms(events, trades, edges):
    ids = pd.Index(events.event_id)
    sample = trades.loc[trades.event_id.isin(ids) & trades.delay_ns.gt(0) & trades.delay_ns.le(edges[-1])]
    row = ids.get_indexer(sample.event_id)
    col = np.searchsorted(edges, sample.delay_ns, side="left") - 1
    counts = np.zeros((len(events), len(edges) - 1), dtype=np.int64)
    np.add.at(counts, (row, col), 1)
    return counts


def optimal_partitions(counts, widths, max_segments=N_SEGMENTS):
    """Maximize profiled piecewise-constant Poisson intensity for each segment count."""
    n = len(counts)
    cumulative_count = np.r_[0, counts.cumsum()]
    cumulative_width = np.r_[0, widths.cumsum()]
    count = cumulative_count[None, :] - cumulative_count[:, None]
    width = cumulative_width[None, :] - cumulative_width[:, None]
    allowed = np.arange(n + 1)[None, :] - np.arange(n + 1)[:, None] >= MIN_BINS
    rate = np.divide(count, width, where=allowed, out=np.ones_like(width))
    score = np.where(allowed, xlogy(count, rate), -np.inf)

    paths = {}
    best = np.full(n + 1, -np.inf)
    best[0] = 0
    history = []
    for k in range(1, max_segments + 1):
        candidates = best[:, None] + score
        predecessor = candidates.argmax(axis=0)
        best = candidates.max(axis=0)
        history.append(predecessor)
        end, breaks = n, [n]
        for parent in reversed(history):
            end = int(parent[end])
            breaks.append(end)
        if breaks[-1] != 0 or min(np.diff(breaks[::-1])) < MIN_BINS:
            raise ValueError("No feasible timing segmentation")
        paths[k] = np.array(breaks[::-1], dtype=int)
    return paths


def fit_mass(counts, widths, breaks):
    probabilities = np.zeros(len(widths))
    if counts.sum() == 0:
        raise ValueError("Timing fit has no trades")
    for start, stop in zip(breaks[:-1], breaks[1:]):
        w = widths[start:stop]
        probabilities[start:stop] = counts[start:stop].sum() / counts.sum() * w / w.sum()
    return (1 - UNIFORM_MIX) * probabilities + UNIFORM_MIX * widths / widths.sum()


def event_scores(counts, widths, probabilities):
    return counts @ np.log2(probabilities / (widths / widths.sum()))


def split_mass(probabilities, source_edges, target_edges):
    """Project a piecewise-constant density onto a refinement of its grid."""
    source_bin = np.searchsorted(source_edges, target_edges[:-1], side="right") - 1
    return probabilities[source_bin] * np.diff(target_edges) / np.diff(source_edges)[source_bin]


def ratio(values, totals):
    return np.divide(values, totals, where=totals > 0, out=np.full(len(totals), np.nan))


def paired_ci(differences, rng, count=3000):
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan"), float("nan")
    return tuple(np.quantile(rng.choice(d, (count, len(d))).mean(axis=1), [.025, .975]))


def choose_segments(train, counts, widths, max_segments=N_SEGMENTS):
    """Choose the fewest segments within one paired SE of the best inner score."""
    dates = np.sort(train.release_date.unique())
    fold_scores = np.full((len(train), max_segments), np.nan)
    for dates_in_fold in np.array_split(dates, 5):
        held = train.release_date.isin(dates_in_fold).to_numpy()
        fit = counts[~held].sum(axis=0)
        paths = optimal_partitions(fit, widths, max_segments)
        for k, breaks in paths.items():
            predicted = fit_mass(fit, widths, breaks)
            fold_scores[held, k - 1] = ratio(event_scores(counts[held], widths, predicted), counts[held].sum(axis=1))
    means = np.nanmean(fold_scores, axis=0)
    best = int(np.argmax(means))
    diffs = fold_scores - fold_scores[:, [best]]
    paired_se = np.nanstd(diffs, axis=0, ddof=1) / np.sqrt(np.isfinite(diffs).sum(axis=0))
    choice = int(np.flatnonzero(means - means[best] >= -paired_se)[0] + 1)
    return choice, best + 1, means, paired_se


def compare_segmentations(events, trades, rng):
    timing = events.loc[events.release.isin(PMI) & events.common_release.eq(True)]
    summaries, boundaries, profiles, cv, by_series = [], [], [], [], []
    transfer_rng = np.random.default_rng(20261202)
    for venue, data in timing.groupby("venue"):
        for scope in ("all", *BROAD_GROUPS):
            subset = trades.loc[trades.venue.eq(venue)]
            if scope != "all":
                subset = subset.loc[subset.product_group.eq(scope)]
            for nominal_bins in (84, 132):
                edges = timing_edges(nominal_bins)
                widths = np.diff(edges) / 1000
                original = np.array([0, *ORIGINAL_BOUNDARIES[venue], CAPTURE_US]) * 1000
                score_edges = np.union1d(edges, original).astype("int64")
                score_widths = np.diff(score_edges) / 1000
                split = data.release_date.lt(CUTOFF_DATE)
                train, test = data.loc[split], data.loc[~split]
                train_counts = event_histograms(train, subset, edges)
                test_counts = event_histograms(test, subset, score_edges)
                train_totals = train_counts.sum(axis=0)
                total_test = test_counts.sum(axis=1)
                choice, best, means, errors = choose_segments(train, train_counts, widths)
                candidates = optimal_partitions(train_totals, widths)
                fixed = np.searchsorted(score_edges, original)
                hist = (train_totals + .5) / (train_totals.sum() + .5 * len(widths))
                fixed_mass = fit_mass(event_histograms(train, subset, score_edges).sum(axis=0),
                                      score_widths, fixed)
                candidates_prob = {"original four intervals": fixed_mass,
                                   "training histogram (0.5/bin)": split_mass(hist, edges, score_edges)}
                candidates_prob.update({
                    f"optimized {k} segments": split_mass(fit_mass(train_totals, widths, br), edges, score_edges)
                    for k, br in candidates.items()
                })
                fixed_scores = ratio(event_scores(test_counts, score_widths, fixed_mass), total_test)
                for k, mean, se in zip(candidates, means, errors):
                    cv.append(dict(venue=venue, scope=scope, grid=nominal_bins, segments=k,
                                   train_dates=train.release_date.nunique(), cv_mean_bits=mean,
                                   paired_se_to_best=se, cv_best_segments=best, one_se_segments=choice))
                for name, q in candidates_prob.items():
                    scores = event_scores(test_counts, score_widths, q)
                    event_mean = ratio(scores, total_test)
                    low, high = paired_ci(event_mean - fixed_scores, rng)
                    observed = test_counts.sum(axis=0) / total_test.sum()
                    summaries.append(dict(
                        venue=venue, scope=scope, grid=nominal_bins, model=name,
                        train_events=len(train), test_events=len(test), scored_test_events=int((total_test > 0).sum()),
                        test_trades=total_test.sum(), selected_on_train=name == f"optimized {choice} segments",
                        test_event_mean_bits=np.nanmean(event_mean), test_pooled_bits=scores.sum() / total_test.sum(),
                        pooled_density_tv=.5 * np.abs(observed - q).sum(),
                        event_mean_gain_over_original=np.nanmean(event_mean - fixed_scores),
                        ci_low=low, ci_high=high,
                    ))
                if nominal_bins != 132:
                    continue
                boot = []
                for picks in rng.integers(len(train), size=(249, len(train))):
                    breaks = optimal_partitions(train_counts[picks].sum(axis=0), widths)[choice]
                    boot.append(edges[breaks[1:-1]] / 1000)
                boot = np.array(boot)
                for i, j in enumerate(candidates[choice][1:-1]):
                    boundaries.append(dict(venue=venue, scope=scope, grid=nominal_bins, segments=choice,
                                           boundary_order=i + 1, estimate_us=edges[j] / 1000,
                                           bootstrap_p025_us=np.quantile(boot[:, i], .025),
                                           bootstrap_p975_us=np.quantile(boot[:, i], .975), draws=len(boot)))
                for low, high, empirical, candidate, original in zip(
                    score_edges[:-1] / 1000, score_edges[1:] / 1000, observed / score_widths,
                    candidates_prob[f"optimized {choice} segments"] / score_widths, fixed_mass / score_widths
                ):
                    profiles.append(dict(venue=venue, scope=scope, lo_us=low, hi_us=high,
                                         observed_test_density=empirical, optimized_train_density=candidate,
                                         original_cutoff_train_density=original))

                if scope == "all":
                    for domain, target in (PMI, PMI[::-1]):
                        tr = train.loc[train.release.eq(domain)]
                        te = test.loc[test.release.eq(target)]
                        a = event_histograms(tr, subset, edges)
                        b = event_histograms(te, subset, score_edges)
                        k, _, _, _ = choose_segments(tr, a, widths)
                        beta = a.sum(axis=0)
                        paths = optimal_partitions(beta, widths)
                        totals = b.sum(axis=1)
                        predictions = {
                            "optimized training cutoffs": split_mass(fit_mass(beta, widths, paths[k]),
                                                                     edges, score_edges),
                            "original cutoffs": fit_mass(event_histograms(tr, subset, score_edges).sum(axis=0),
                                                         score_widths, fixed),
                        }
                        original_scores = ratio(event_scores(b, score_widths, predictions["original cutoffs"]), totals)
                        for label, predicted in predictions.items():
                            score = event_scores(b, score_widths, predicted)
                            mean_scores = ratio(score, totals)
                            difference = mean_scores - original_scores
                            low, high = paired_ci(difference, transfer_rng)
                            by_series.append(dict(venue=venue, train_series=domain, test_series=target,
                                                  train_events=len(tr), test_events=len(te),
                                                  test_events_with_trades=int((totals > 0).sum()), model=label,
                                                  selected_training_segments=k, test_pooled_bits=score.sum()/totals.sum(),
                                                  test_event_mean_bits=np.nanmean(mean_scores),
                                                  event_mean_gain=np.nanmean(difference), ci_low=low, ci_high=high))
    return {"break_model_scores": pd.DataFrame(summaries), "break_boundaries": pd.DataFrame(boundaries),
            "break_training_cv": pd.DataFrame(cv), "break_timing_profiles": pd.DataFrame(profiles),
            "cross_series_timing_validation": pd.DataFrame(by_series)}


def evaluate_late_hump(events, trades, rng):
    """Contrast the 37–47 ms region with equally long adjacent windows."""
    data = events.loc[events.release.isin(PMI) & events.common_release.eq(True)].copy()
    alignment = data.pivot(index="event", columns="venue", values="release_timestamp_ns")
    alignment["CME_minus_Eurex_release_ns"] = alignment.CME - alignment.EUREX
    # Use identical recorded origins for the paired comparison.
    data = data.loc[data.event.isin(alignment.index[alignment.CME_minus_Eurex_release_ns.eq(0)])]
    echo_rows, profiles, summary = [], [], []
    edges = np.arange(101, dtype=np.int64) * 1_000_000
    for scope in ("all", *BROAD_GROUPS):
        for venue, sample in data.groupby("venue"):
            sample = sample.sort_values("event")
            pool = trades if scope == "all" else trades.loc[trades.product_group.eq(scope)]
            counts = event_histograms(sample, pool, edges)
            local = counts[:, 27:57]
            # Bins are (lo, hi], so these sums use (27,37], (37,47] and (47,57].
            left, center, right = (a.sum(axis=1) for a in np.split(local, 3, axis=1))
            contrast = center - (left + right) / 2
            event = sample[["event", "release_date", "release"]].assign(
                venue=venue, scope=scope, pre_flank_count=left,
                center_count=center, post_flank_count=right, center_excess_count=contrast)
            echo_rows.append(event)
            low, high = paired_ci(contrast, rng)
            late_mean = counts.mean(axis=0)
            idx = int(np.argmax(late_mean[30:60]) + 30)
            summary.append(dict(scope=scope, comparison=venue, events=len(contrast), excess_trades=contrast.mean(),
                                ci_low=low, ci_high=high, peak_bin_lo_ms=idx, peak_bin_hi_ms=idx+1))
            for bin_idx, mean in enumerate(late_mean):
                low, high = paired_ci(counts[:, bin_idx], rng, count=1500)
                profiles.append(dict(scope=scope, venue=venue, bin_low_ms=bin_idx, bin_high_ms=bin_idx+1,
                                     mean_trades=mean, ci_low=low, ci_high=high))
    event_table = pd.concat(echo_rows, ignore_index=True)
    for scope, sample in event_table.groupby("scope"):
        wide = sample.pivot(index="event", columns="venue", values="center_excess_count")
        diff = wide.EUREX - wide.CME
        lo, hi = paired_ci(diff, rng)
        summary.append(dict(scope=scope, comparison="EUREX minus CME", events=len(diff),
                            excess_trades=diff.mean(), ci_low=lo, ci_high=hi))
    return {"release_clock_alignment": alignment.reset_index(), "late_hump_event_contrasts": event_table,
            "late_hump_profiles": pd.DataFrame(profiles), "late_hump_summary": pd.DataFrame(summary)}


def audit_final_models(workflow):
    root = Path(workflow) / "hpt_timeframes_regularized"
    pointer = json.loads((root / "analysis" / "latest.json").read_text())["report_directory"]
    report = root / "analysis" / Path(pointer).name / "tables"
    cv = pd.read_csv(report / "cross_validation.csv")
    headline = pd.read_csv(report / "headline_results.csv")
    choices = headline.set_index("timeframe").selected_K
    cv["final_choice"] = cv.K.eq(cv.timeframe.map(choices))
    cv["timing_within_one_paired_se"] = cv.reliable & cv.timing_diff_vs_ref.ge(-cv.paired_se)
    alternative = cv.loc[cv.timing_within_one_paired_se].groupby("timeframe").K.min()
    data = cv.merge(headline[["timeframe", "selected_K"]], on="timeframe", validate="many_to_one")
    data["train_only_timing_one_se_K"] = data.timeframe.map(alternative)
    phase = pd.read_csv(report / "conditional_phase_contributions.csv")
    comparison = pd.read_csv(report / "native_paired_comparisons.csv")
    return {"final_model_k_audit": data, "final_model_heldout_summary": headline,
            "final_model_phase_locations": phase, "final_model_paired_benchmarks": comparison}
