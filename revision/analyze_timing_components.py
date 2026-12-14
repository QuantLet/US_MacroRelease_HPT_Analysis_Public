"""Describe frozen timing components and test their resolution in four timeframes."""

from itertools import combinations
import json
import logging
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment, minimize
from scipy.signal import find_peaks
from scipy.special import ndtr, xlogy

from frozen_model_review import read_json, selected_directory, source_shape
from run_revision_analysis import format_axis, save
import matplotlib.pyplot as plt
from timing_review import (
    ORIGINAL_BOUNDARIES, UNIFORM_MIX, choose_segments, event_histograms, event_scores,
    fit_mass, optimal_partitions, split_mass, timing_edges,
)

HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parent / "workflow"
MODEL = WORKFLOW / "hpt_timeframes_regularized"
OUT = HERE / "timing_components"
MAX_SEGMENTS = 20
MODE_RATIO = 1.25
PROMINENCE_PCT = (0, 10, 20, 25, 30, 50, 75, 100)
SMOOTHING = (.12, .20, .32)
MIN_ESS = 50
sys.path.insert(0, str(WORKFLOW))


def load_context(period, title, venue_data, shape):
    from hpt_train_validation import execute, sha256_file

    directory = selected_directory(MODEL / "runs" / period.name)
    frozen = read_json(directory / "frozen_training.json")
    manifest = read_json(directory / "manifest.json")
    source_ns, sources, provenance = venue_data
    if manifest["input_sha256"] != provenance["input_sha256"]:
        raise ValueError(f"Input fingerprint differs for {period.name}")
    ns = dict(source_ns, RUN_DIR=directory, WORKERS=1, R_SHAPE_MC=4096,
              logger=logging.getLogger(f"timing_components.{period.name}"))
    for prefix in ("Engine 1", "Engine 2"):
        if manifest["source_cells_sha256"][prefix] != provenance["source_cells_sha256"][prefix]:
            raise ValueError(f"Engine fingerprint differs for {period.name}")
        execute(sources[prefix], ns, f"<{period.name}: {prefix}>")
    execute(shape, ns, "<frozen predictive phase shares>")
    fit_file = directory / "final_fits.pkl"
    if sha256_file(fit_file) != frozen["fit_sha256"]:
        raise ValueError(f"Frozen fit changed for {period.name}")
    with fit_file.open("rb") as stream:
        fit = pickle.load(stream)["all"]
    split = pd.read_csv(directory / "split_events.csv", parse_dates=["date"])
    train = split.loc[split.partition.eq("train")]
    test = split.loc[split.partition.eq("test")]
    name_index = pd.Index(ns["EVENT_NAMES"])
    if set(fit["names"]) != set(train.event) or set(train.event) & set(test.event):
        raise ValueError(f"Model membership differs for {period.name}")
    for part in (train, test):
        ix = name_index.get_indexer(part.event)
        if (ix < 0).any() or not np.array_equal(ns["Y_ALL"][ix].sum(axis=1), part.trades):
            raise ValueError(f"Model counts differ for {period.name}")
    cv_dir, = [path for path in directory.glob("cv_*") if path.is_dir()]
    return dict(title=title, period=period, directory=directory, cv_dir=cv_dir, fit=fit, ns=ns,
                train=train, test=test, name_index=name_index, frozen=frozen, manifest=manifest)


def phase_geometry(ns, fit):
    decoded = ns["decode"](fit["x"], ns["spec_of"](fit))
    ell, shape, power = (decoded[c] for c in ("ell", "shape", "power"))
    lo, hi = ns["EDGES"][[0, -1]]
    delta = shape - 1 / power
    with np.errstate(divide="ignore"):
        linear_mode = np.exp(ell + np.log(np.maximum(delta, 0) / shape) / power)
    return decoded, linear_mode, np.clip(linear_mode, lo, hi)


def empirical_hist(c, trades, edges, part):
    data = c[part].rename(columns={"date": "release_date"}).merge(
        trades[["event", "event_id"]].drop_duplicates(), on="event", validate="one_to_one"
    )
    if len(data) != len(c[part]):
        raise ValueError(f"Missing trading records for {c['period'].name}/{part}")
    counts = event_histograms(data, trades, edges)
    if not np.array_equal(counts.sum(axis=1), data.trades):
        raise ValueError(f"Raw count mismatch for {c['period'].name}/{part}")
    return data, counts


def bootstrap_dates(values, dates, rng, draws):
    """Keep same-date announcements together while retaining event weights."""
    array = np.asarray(values)
    groups, unique = pd.factorize(dates)
    sums = np.zeros((len(unique), *array.shape[1:]))
    np.add.at(sums, groups, array)
    sizes = np.bincount(groups)
    picks = rng.integers(len(unique), size=(draws, len(unique)))
    numerator = sums[picks].sum(axis=1)
    denominator = sizes[picks].sum(axis=1).reshape((draws,) + (1,)*(array.ndim-1))
    return np.quantile(numerator/denominator, [.025, .975], axis=0)


def allocation_table(c, q, shares, ledger, rng):
    ns, venue = c["ns"], c["period"].venue
    test = c["test"]
    raw = ledger.loc[ledger.venue.eq(venue) & ledger.event.isin(test.event) & ledger.delay_ns.gt(0)].copy()
    edges = ns["EDGES"]
    delays = raw.delay_ns.to_numpy() / 1000
    b = np.searchsorted(edges, delays, side="right") - 1
    b[delays == edges[-1]] = len(edges) - 2
    eligible = (b >= 0) & (b < len(edges) - 1)
    raw, b = raw.loc[eligible], b[eligible]
    ix = pd.Index(test.event).get_indexer(raw.event)
    expected = ns["Y_ALL"][c["name_index"].get_indexer(test.event)]
    observed = np.zeros_like(expected)
    np.add.at(observed, (ix, b), 1)
    if not np.array_equal(observed, expected):
        raise ValueError(f"Ledger/model bin mismatch for {c['period'].name}")
    weighted = shares[:, None] * q
    responsibilities = np.divide(weighted, weighted.sum(axis=0), out=np.zeros_like(weighted),
                                 where=weighted.sum(axis=0) > 0)
    # Probability floor for a bin in which every phase numerically underflows.
    responsibilities[:, weighted.sum(axis=0) == 0] = shares[:, None]
    by_event = observed @ responsibilities.T / observed.sum(axis=1, keepdims=True)
    intervals = bootstrap_dates(by_event, test.date, rng, 5000)
    local = raw.currency.eq({"EUREX": "EUR", "CME": "USD"}[venue]).to_numpy()
    local_rows = raw.loc[local]
    a = responsibilities[:, b[local]]
    value = a @ local_rows.notional.fillna(0).to_numpy()
    marks = a @ local_rows.mark_notional.fillna(0).to_numpy()
    gross = a @ local_rows.gross_pnl.fillna(0).to_numpy()
    assigned = responsibilities[:, b].sum(axis=1)
    if not np.isclose(assigned.sum(), len(raw)) or not np.isclose(value.sum(), local_rows.notional.sum()):
        raise ValueError("Phase allocations do not sum to the held-out totals.")
    return pd.DataFrame(dict(
        phase=np.arange(1, len(shares) + 1), test_events=len(test),
        test_pooled_share_pct=100 * assigned / len(raw),
        test_event_mean_share_pct=100 * by_event.mean(axis=0),
        test_share_ci_low_pct=100 * intervals[0], test_share_ci_high_pct=100 * intervals[1],
        test_assigned_trades=assigned, test_assigned_native_notional=value,
        test_assigned_mark_notional=marks, test_assigned_gross_pnl=gross,
        test_assigned_markout_bp=np.divide(1e4 * gross, marks, out=np.full(len(shares), np.nan), where=marks > 0),
        native_currency={"EUREX": "EUR", "CME": "USD"}[venue],
    ))


def modes(x, density, cumulative):
    """Describe interior maxima using adjacent valley contrast and basin probability."""
    log_density = np.log(np.maximum(density, 1e-300))
    peaks = find_peaks(log_density)[0]
    peaks = peaks[density[peaks] > 0]
    valleys = [0, *(a + np.argmin(log_density[a:b+1]) for a, b in zip(peaks[:-1], peaks[1:])), len(x)-1]
    return pd.DataFrame([
        dict(peak_us=x[p], basin_left_us=x[a], basin_right_us=x[b],
             basin_mass=cumulative[b]-cumulative[a],
             valley_ratio=np.exp(min(700, log_density[p] - max(
                 log_density[a:p+1].min(), log_density[p:b+1].min()))))
        for p, a, b in zip(peaks, valleys[:-1], valleys[1:])
    ], columns=["peak_us", "basin_left_us", "basin_right_us", "basin_mass", "valley_ratio"])


def mode_screen(peaks, contrast=MODE_RATIO):
    return peaks.valley_ratio.ge(contrast)


def capped_mean_amplitudes(d, cap):
    expected = np.exp(d["alpha"] + d["tau"]**2 / 2)
    tau = np.where(d["tau"] > 0, d["tau"], 1)
    capped = expected * ndtr((cap - d["alpha"] - d["tau"]**2) / tau)
    capped += np.exp(cap) * ndtr((d["alpha"] - cap) / tau)
    expected = np.where(d["tau"] > 0, capped, np.exp(np.minimum(d["alpha"], cap)))
    return expected


def phase_results(c, ledger, rng, forecast_shares=None):
    ns, fit = c["ns"], c["fit"]
    d, unclipped, peaks = phase_geometry(ns, fit)
    edges = ns["EDGES"]
    q = ns["phase_q"](d["ell"], d["shape"], d["power"], ns["LN_EDGES"])[0]
    shares = ns["gamma_predictive_shape"](fit["x"], fit["spec"], phase_shares=True)
    if forecast_shares is not None:
        shares = forecast_shares
    if not np.allclose(q.sum(axis=1), 1) or not np.isclose(shares.sum(), 1):
        raise ValueError("Invalid window-normalized phase probabilities.")
    x = np.geomspace(edges[0], edges[-1], 12_001)
    logx = np.log(x)
    density = ns["phase_logdens"](d["ell"], d["shape"], d["power"], logx) / x
    q_dense = ns["phase_q"](d["ell"], d["shape"], d["power"], logx)[0]
    cdf = np.c_[np.zeros(len(peaks)), q_dense.cumsum(axis=1)]
    quantiles = np.array([np.exp(np.interp([.10, .5, .90], p, logx)) for p in cdf])
    expected = capped_mean_amplitudes(d, ns["LOG_A_MAX"])
    keep = np.ones(len(shares), dtype=bool) if forecast_shares is None else forecast_shares > 0
    source_phases = np.flatnonzero(keep) + 1
    shares, q, peaks, unclipped = shares[keep], q[keep], peaks[keep], unclipped[keep]
    density, cdf, quantiles, expected = density[keep], cdf[keep], quantiles[keep], expected[keep]
    d = {key: d[key][keep] for key in ("ell", "shape", "power", "alpha", "tau")}
    overlap = np.minimum(q[:, None, :], q[None, :, :]).sum(axis=2)
    np.fill_diagonal(overlap, -np.inf)
    phase = pd.DataFrame(dict(
        phase=np.arange(1, len(shares)+1), training_phase=source_phases, peak_linear_us=peaks, peak_log_density_us=np.exp(d["ell"]),
        peak_at_window_boundary=(unclipped <= edges[0]) | (unclipped >= edges[-1]),
        p10_us=quantiles[:, 0], median_us=quantiles[:, 1], p90_us=quantiles[:, 2],
        fitted_share_pct=100*shares, expected_trades_per_event=expected,
        amplitude_log_median=d["alpha"], amplitude_log_sd=d["tau"],
        gamma_shape=d["shape"], gamma_power=d["power"],
        closest_shape_phase=overlap.argmax(axis=1)+1, max_shape_overlap=overlap.max(axis=1),
    ))
    phase["share_below_0_1_pct"] = phase.fitted_share_pct.lt(.1)
    phase = phase.merge(allocation_table(c, q, shares, ledger, rng), on="phase", validate="one_to_one")
    overlap_rows = pd.DataFrame(
        [(i+1, j+1, overlap[i, j]) for i, j in combinations(range(len(shares)), 2)],
        columns=["phase_1", "phase_2", "shape_overlap"],
    )
    weighted = shares[:, None] * density
    total = weighted.sum(axis=0)
    fitted_cdf = shares @ cdf
    fitted_modes = []
    for coordinates, values in (("linear time", total), ("log time", total*x)):
        found = modes(x, values, fitted_cdf)
        fitted_modes.append(found.assign(source="fitted", coordinates=coordinates, smoothing_log_sd=np.nan))
    return phase, overlap_rows, pd.concat(fitted_modes, ignore_index=True), q, shares, (x, weighted)


def observed_modes(c, ledger):
    # Equal-width log grid above the 1 ns source timestamp resolution.
    log_edges = np.linspace(np.log(1), np.log(100_000_000), 513)
    centers = np.exp((log_edges[:-1] + log_edges[1:])/2) / 1000
    dx = log_edges[1] - log_edges[0]
    out = []
    raw = ledger.loc[ledger.delay_ns.gt(0) & ledger.delay_ns.le(100_000_000)]
    for partition in ("train", "test"):
        data = c[partition].merge(raw[["event", "event_id"]].drop_duplicates(), on="event", validate="one_to_one")
        counts = np.zeros((len(data), len(centers)))
        t = raw.loc[raw.event_id.isin(data.event_id)]
        row = pd.Index(data.event_id).get_indexer(t.event_id)
        col = np.minimum(np.searchsorted(log_edges, np.log(t.delay_ns), side="right")-1, len(centers)-1)
        np.add.at(counts, (row, col), 1)
        if not np.array_equal(counts.sum(axis=1), c[partition].trades):
            raise ValueError("Empirical modal counts differ from the model sample.")
        pmf = (counts / counts.sum(axis=1, keepdims=True)).mean(axis=0)
        for sigma in SMOOTHING:
            smoothed = gaussian_filter1d(pmf, sigma/dx, mode="constant")
            smoothed /= smoothed.sum()
            # The CDF at the bin centers approximates the mass of the modal basin.
            cdf = smoothed.cumsum() - smoothed / 2
            cdf[[0, -1]] = (0, 1)
            for coords, levels in (("linear time", smoothed/centers), ("log time", smoothed)):
                out.append(modes(centers, levels, cdf).assign(
                    source=partition, coordinates=coords, smoothing_log_sd=sigma
                ))
    return pd.concat(out, ignore_index=True)


def fold_inputs(c):
    k = c["fit"]["spec"]["K"]
    folds = pd.read_csv(c["cv_dir"] / f"fits_all_K{k}.csv").set_index("fold")
    scores = pd.read_csv(c["cv_dir"] / f"scores_all_K{k}.csv")
    train = set(c["train"].event)
    if set(scores.event) != train or scores.event.duplicated().any():
        raise ValueError("Saved inner validation membership differs.")
    for fold, valid in scores.groupby("fold"):
        member = train - set(valid.event)
        paths = sorted((c["directory"] / "cache").glob(f"*_cvfold{fold}_all_K{k}_*.pkl"))
        fits = []
        for path in paths:
            with path.open("rb") as stream:
                fit = pickle.load(stream)
            if set(fit["names"]) == member and np.isclose(fit["objective"], folds.loc[fold, "objective"],
                                                          rtol=1e-12, atol=1e-10):
                fits.append(fit)
        if not fits or any(not np.array_equal(fits[0]["x"], f["x"]) for f in fits):
            raise ValueError(f"Ambiguous saved selected-K fold model for {c['period'].name}/{fold}")
        yield fold, valid.event.tolist(), fits[0]


def fit_subset_shapes(shapes, distribution):
    """Find the best nonnegative reweighting for each allowed subset size."""
    k = len(shapes)
    winners = {}
    for n in range(1, k+1):
        best = np.inf
        for members in combinations(range(k), n):
            q = shapes[list(members)]
            if n == 1:
                w = np.ones(1)
                obj = -distribution @ np.log(q[0])
            else:
                def loss(w):
                    p = w @ q
                    return -distribution @ np.log(p), -(q @ (distribution/p))

                result = minimize(loss, np.full(n, 1/n), jac=True, method="SLSQP",
                                  bounds=[(0, 1)]*n,
                                  constraints=[dict(type="eq", fun=lambda w: w.sum()-1, jac=lambda w: np.ones(n))],
                                  options=dict(ftol=1e-11, maxiter=300))
                if not result.success or not np.isfinite(result.fun):
                    raise RuntimeError(f"Subset optimization failed for {members}: {result.message}")
                w = result.x / result.x.sum()
                obj = result.fun
            if obj < best:
                best = obj
                winners[n] = members, w, w @ q
    return winners


def component_support(c, final_q, final_shares):
    ns = c["ns"]
    widths = np.diff(ns["EDGES"])
    uniform = widths/widths.sum()
    geometry, predictions = [], []
    for fold, valid, fit in fold_inputs(c):
        d, _, fold_peaks = phase_geometry(ns, fit)
        q = ns["phase_q"](d["ell"], d["shape"], d["power"], ns["LN_EDGES"])[0]
        share = ns["gamma_predictive_shape"](fit["x"], fit["spec"], phase_shares=True)
        overlap = np.minimum(final_q[:, None, :], q[None, :, :]).sum(axis=2)
        _, matches = linear_sum_assignment(-overlap)
        grad_pass = fit["grad_norm"] <= c["manifest"]["settings"]["FIT"]["grad_tol"]
        for phase, match in enumerate(matches):
            geometry.append(dict(fold=fold, phase=phase+1, fold_phase=match+1,
                                 matched_shape_overlap=overlap[phase, match], fold_peak_us=fold_peaks[match],
                                 fold_share_pct=100*share[match], projected_gradient=fit["grad_norm"],
                                 min_ess=fit["min_ess"], gradient_pass=grad_pass))
        train = ns["Y_ALL"][c["name_index"].get_indexer(fit["names"])]
        held = ns["Y_ALL"][c["name_index"].get_indexer(valid)]
        dist = (train/train.sum(axis=1, keepdims=True)).mean(axis=0)
        best = fit_subset_shapes((1-UNIFORM_MIX)*q + UNIFORM_MIX*uniform, dist)
        for n, (members, weights, profile) in best.items():
            bits = event_scores(held, widths, profile) / held.sum(axis=1)
            for event, value in zip(valid, bits, strict=True):
                predictions.append(dict(event=event, fold=fold, components=n, bits=value,
                                        gradient_pass=grad_pass, ess_pass=fit["min_ess"] >= MIN_ESS,
                                        active_weights_at_0_1_pct=int(np.sum(weights >= .001)),
                                        selected_fold_phases=",".join(str(i+1) for i in members)))
    predictions = pd.DataFrame(predictions)
    summaries = []
    for label, mask in (("all saved folds", np.ones(len(predictions), dtype=bool)),
                        ("gradient-passing folds", predictions.gradient_pass),
                        ("gradient and ESS-passing folds", predictions.gradient_pass & predictions.ess_pass)):
        table = predictions.loc[mask]
        if table.fold.nunique() < 2:
            continue
        wide = table.pivot(index="event", columns="components", values="bits")
        means = wide.mean()
        ref = int(means.idxmax())
        paired = wide.sub(wide[ref], axis=0)
        chosen = int(paired.columns[paired.mean().ge(-paired.sem())].min())
        for n in wide:
            summaries.append(dict(sample=label, folds=table.fold.nunique(), events=len(wide), components=n,
                                  cv_event_mean_bits=means[n], cv_difference_vs_best=paired[n].mean(),
                                  paired_se=paired[n].sem(), best_components=ref, one_se_components=chosen))
    summaries = pd.DataFrame(summaries)
    chosen = int(summaries.loc[summaries["sample"].eq("all saved folds"), "one_se_components"].iloc[0])
    train = ns["Y_ALL"][c["name_index"].get_indexer(c["train"].event)]
    test = ns["Y_ALL"][c["name_index"].get_indexer(c["test"].event)]
    distribution = (train/train.sum(axis=1, keepdims=True)).mean(axis=0)
    final_shapes = (1-UNIFORM_MIX)*final_q + UNIFORM_MIX*uniform
    subsets = fit_subset_shapes(final_shapes, distribution)
    total = test.sum(axis=1)
    model = final_shares @ final_shapes
    raw = [("CV-selected subset", *subsets[chosen]), ("all phases reweighted", *subsets[len(final_q)]),
           ("frozen production weights", range(len(final_q)), final_shares, model)]
    reference = event_scores(test, widths, model)/total
    full_reweighted = event_scores(test, widths, subsets[len(final_q)][2])/total
    results = []
    rng = np.random.default_rng(20261128)
    for tag, members, weights, p in raw:
        values = event_scores(test, widths, p)
        diff = values/total-reference
        low, high = bootstrap_dates(diff, c["test"].date, rng, 5000)
        gain = values/total - full_reweighted
        subset_low, subset_high = bootstrap_dates(gain, c["test"].date, rng, 5000)
        results.append(dict(model=tag, allowed_components=len(members), test_events=len(test),
                            phases=",".join(str(i+1) for i in members),
                            weights=",".join(f"{w:.6f}" for w in weights),
                            test_pooled_bits=values.sum()/total.sum(), test_mean_bits=(values/total).mean(),
                            paired_gain_over_frozen=diff.mean(), ci_low=low, ci_high=high,
                            paired_gain_over_all_reweighted=gain.mean(), subset_ci_low=subset_low,
                            subset_ci_high=subset_high))
    return pd.DataFrame(geometry), predictions, summaries, pd.DataFrame(results)


def fold_stability_summary(geometry):
    rows = []
    for phase, group in geometry.groupby("phase"):
        matched = group.loc[group.gradient_pass & group.matched_shape_overlap.ge(.5)]
        rows.append(dict(phase=phase, gradient_passing_folds=int(group.gradient_pass.sum()),
                         matched_folds=len(matched), matched_folds_ess50=int(matched.min_ess.ge(MIN_ESS).sum()),
                         median_matched_overlap=matched.matched_shape_overlap.median(),
                         matched_peak_p10_us=matched.fold_peak_us.quantile(.10),
                         matched_peak_median_us=matched.fold_peak_us.median(),
                         matched_peak_p90_us=matched.fold_peak_us.quantile(.90)))
    return pd.DataFrame(rows)


def breakpoint_results(c, ledger, rng):
    summaries, paths, cv_rows, reports = [], [], [], []
    for grid in (84, 132, 208):
        edges = timing_edges(grid)
        train, y = empirical_hist(c, ledger, edges, "train")
        train_counts = y.sum(axis=0)
        widths = np.diff(edges)/1000
        choice, best, means, errors = choose_segments(train, y, widths, MAX_SEGMENTS)
        training_paths = optimal_partitions(train_counts, widths, MAX_SEGMENTS)
        breaks = training_paths[choice]
        shape = fit_mass(train_counts, widths, breaks)
        paper = np.r_[0, np.array(ORIGINAL_BOUNDARIES[c["period"].venue])*1000, edges[-1]].astype("int64")
        score_edges = np.unique(np.r_[edges, paper])
        test, held = empirical_hist(c, ledger, score_edges, "test")
        _, train_on_score_grid = empirical_hist(c, ledger, score_edges, "train")
        score_widths = np.diff(score_edges)/1000
        candidates = {
            "CV-selected breaks": split_mass(shape, edges, score_edges),
            "draft cutoffs": fit_mass(train_on_score_grid.sum(axis=0), score_widths,
                                      np.searchsorted(score_edges, paper)),
        }
        per_event = {}
        for name, probabilities in candidates.items():
            val = event_scores(held, score_widths, probabilities)
            per_event[name] = val/held.sum(axis=1)
            reports.append(dict(grid=grid, model=name, test_events=len(held),
                                test_event_mean_bits=per_event[name].mean(), test_pooled_bits=val.sum()/held.sum()))
        delta = per_event["CV-selected breaks"] - per_event["draft cutoffs"]
        low, high = bootstrap_dates(delta, test.release_date, rng, 5000)
        summaries.append(dict(grid=grid, train_events=len(train), test_events=len(held),
                              one_se_segments=choice, best_cv_segments=best, breaks=choice-1,
                              test_gain_bits_per_trade=delta.mean(), ci_low=low, ci_high=high))
        for n, (mean, error) in enumerate(zip(means, errors, strict=True), 1):
            cv_rows.append(dict(grid=grid, segments=n, mean_bits=mean, paired_se_vs_best=error,
                                gain_vs_best=mean-means[best-1]))
        if grid == 132:
            ix, unique = pd.factorize(train.release_date)
            by_date = np.zeros((len(unique), y.shape[1]), dtype=y.dtype)
            np.add.at(by_date, ix, y)
            boot = np.array([edges[optimal_partitions(by_date[picks].sum(axis=0), widths, choice)[choice][1:-1]]/1000
                             for picks in rng.integers(len(unique), size=(500, len(unique)))])
            for idx, pos in enumerate(breaks[1:-1]):
                paths.append(dict(boundary=idx+1, time_us=edges[pos]/1000,
                                  bootstrap_p025_us=np.quantile(boot[:, idx], .025),
                                  bootstrap_p975_us=np.quantile(boot[:, idx], .975)))
            profile = edges/1000, shape/widths
    return pd.DataFrame(summaries), pd.DataFrame(paths), pd.DataFrame(cv_rows), pd.DataFrame(reports), profile


def plots(contexts, phase_curves, densities, fitted, break_cv, break_summary, subset_cv):
    phase_fig, phase_axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    break_fig, break_axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    for c, ax, bx, (x, components), (edges, levels) in zip(
            contexts, phase_axes.flat, break_axes.flat, phase_curves, densities, strict=True):
        title = c["title"]
        colors = plt.get_cmap("tab10").colors
        density = components.sum(axis=0)
        y_floor = max(1e-8, density.max()*1e-7)
        lo = 1e-1
        for phase, profile in enumerate(components, 1):
            ax.plot(x, np.where(profile >= y_floor, profile, np.nan), linewidth=1.0,
                    color=colors[phase-1], label=f"Phase {phase}")
        ax.plot(x, density, color="#1c292e", linewidth=1.8, label="Total fitted")
        peak_data = fitted.query("timeframe == @title and coordinates == 'linear time' and primary_mode")
        ax.scatter(peak_data.peak_us, np.exp(np.interp(np.log(peak_data.peak_us), np.log(x),
                                                     np.log(np.maximum(density, 1e-300)))),
                   color="#a64129", s=24, zorder=4, label="Peak ≥25% above troughs")
        ax.set(xscale="log", yscale="log", xlim=(lo, 100_000), ylim=(y_floor, None),
               title=title, xlabel="Recorded delay (µs)", ylabel="Density per µs")
        ax.legend(frameon=False, fontsize=7, ncol=3)
        bx.stairs(np.where(levels > 0, levels, np.nan), edges, color="#235e7c", lw=1.8, label="Selected segments")
        bx.plot(x, density, color="#a64129", lw=1.25, label="Final continuous fit")
        bx.set(xscale="log", yscale="log", xlim=(lo, 100_000), ylim=(y_floor, None),
               title=title, xlabel="Recorded delay (µs)", ylabel="Density per µs")
        bx.legend(frameon=False, fontsize=8)
        for panel in (ax, bx):
            format_axis(panel)
    phase_fig.suptitle("Fitted phase contributions and modes of the total timing density")
    break_fig.suptitle("Piecewise timing models selected on training dates")
    save(phase_fig, OUT, "timing_phase_modes")
    save(break_fig, OUT, "timing_selected_breaks")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4), layout="constrained")
    for c, ax in zip(contexts, axes.flat, strict=True):
        title = c["title"]
        group = break_cv.query("timeframe == @title and grid == 132")
        choice = break_summary.query("timeframe == @title and grid == 132").one_se_segments.iloc[0]
        ax.errorbar(group.segments, group.gain_vs_best, yerr=group.paired_se_vs_best,
                    lw=1.25, marker="o", ms=3, capsize=2, color="#235e7c")
        ax.axhline(0, color="#7d8a90", linewidth=.8)
        ax.axvline(choice, color="#a64129", linestyle="--", label=f"One-SE choice: {choice}")
        ax.set(title=title, xlabel="Number of segments", ylabel="Gain vs best (bits per trade)",
               xticks=np.r_[1, np.arange(2, MAX_SEGMENTS+1, 2)])
        ax.legend(frameon=False, fontsize=8)
        format_axis(ax)
    fig.suptitle("Timing-break cross-validation on the primary grid")
    save(fig, OUT, "timing_break_cv")

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4), layout="constrained")
    for c, ax in zip(contexts, axes.flat, strict=True):
        title = c["title"]
        group = subset_cv.loc[subset_cv.timeframe.eq(title) & subset_cv["sample"].eq("all saved folds")]
        choice = group.one_se_components.iloc[0]
        ax.errorbar(group.components, group.cv_difference_vs_best, yerr=group.paired_se,
                    lw=1.25, marker="o", ms=4, capsize=3, color="#235e7c")
        ax.axhline(0, color="#7d8a90", linewidth=.8)
        ax.axvline(choice, color="#a64129", linestyle="--", label=f"One-SE choice: {choice}")
        ax.set(title=title, xlabel="Number of allowed components", ylabel="Gain vs best (bits per trade)",
               xticks=group.components)
        ax.legend(frameon=False, fontsize=8)
        format_axis(ax)
    fig.suptitle("Cross-validation of reweighted subsets of the fitted phase shapes")
    save(fig, OUT, "timing_component_subset_cv")


def plot_prominence_sensitivity(peaks, sensitivity, titles):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.985, bottom=.12, top=.84, wspace=.095, hspace=.32)
    settings = (("fitted", "Fitted density", "#24343c", "-", "o"),
                ("train", "Smoothed training", "#246c8a", "--", "s"),
                ("test", "Smoothed test", "#ae4d2b", ":", "^"))
    for ax, title in zip(axes.flat, titles, strict=True):
        group = peaks.loc[peaks.timeframe.eq(title) & peaks.coordinates.eq("linear time")]
        table = sensitivity.loc[sensitivity.timeframe.eq(title) & sensitivity.coordinates.eq("linear time")]
        for source, label, color, linestyle, marker in settings:
            raw = group.loc[group.source.eq(source) & (group.smoothing_log_sd.fillna(.20).eq(.20))]
            sample = table.loc[table.source.eq(source) & (table.smoothing_log_sd.fillna(.20).eq(.20))]
            cutoff = 100 * (raw.valley_ratio - 1)
            edges = np.unique(np.r_[0, cutoff.loc[cutoff.between(0, 100, inclusive="neither")], 100])
            midpoints = (edges[:-1] + edges[1:]) / 2
            counts = np.sum(cutoff.to_numpy()[:, None] >= midpoints, axis=0)
            ax.stairs(counts, edges, baseline=None, color=color, linestyle=linestyle, linewidth=1.65, label=label)
            ax.scatter(sample.minimum_prominence_pct, sample.resolved_modes, color=color,
                       marker=marker, s=12, zorder=4)
        ax.axvline(100*(MODE_RATIO-1), color="#77808a", linestyle="--", linewidth=1, label="25% threshold")
        ax.set(title=title, xlim=(-2, 102), xticks=(0, 10, 25, 50, 75, 100))
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        format_axis(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.53, .942), ncols=4, frameon=False, fontsize=9)
    fig.supxlabel("Minimum height above the higher neighboring trough (%)", y=.035)
    fig.supylabel("Number of qualifying peaks", x=.023)
    fig.suptitle("Peak-count sensitivity to the prominence threshold", y=.982)
    save(fig, OUT, "timing_peak_prominence_sensitivity")


def main():
    from hpt_timeframes import run
    from hpt_train_validation import read_cells, sha256_file, source_cell

    OUT.mkdir(exist_ok=True)
    report_key = Path(read_json(MODEL / "analysis/latest.json")["report_directory"]).name
    report = MODEL / "analysis" / report_key / "tables"
    headlines = pd.read_csv(report / "headline_results.csv")
    shape = source_shape(WORKFLOW, read_cells, source_cell)
    venue_data = {venue: run.load_venue(venue) for venue in ("EUREX", "CME")}
    ledger = pd.read_csv(HERE / "results/trade_ledger.csv.gz", low_memory=False)
    rng = np.random.default_rng(20261128)
    contexts, phase_curves, densities = [], [], []
    tables = {}
    summary = []
    for period, title in zip(run.PERIODS, headlines.timeframe, strict=True):
        c = load_context(period, title, venue_data[period.venue], shape)
        contexts.append(c)
        trades = ledger.loc[ledger.venue.eq(period.venue)]
        phase, overlap, fitted, q, shares, phase_curve = phase_results(c, trades, rng)
        reference = pd.read_csv(report / "conditional_phase_contributions.csv").query("timeframe == @title")
        if not (np.allclose(phase.peak_linear_us, reference.linear_peak_in_window_us, rtol=1e-7)
                and np.allclose(phase.fitted_share_pct/100, reference.expected_trade_share)):
            raise ValueError(f"Phase peak or share differs from the canonical report for {period.name}")
        phase_curves.append(phase_curve)
        observed = observed_modes(c, trades)
        peak_records = pd.concat([fitted, observed], ignore_index=True)
        peak_records["primary_mode"] = mode_screen(peak_records)
        geometry, subset_event, subset_cv, subset_held = component_support(c, q, shares)
        phase = phase.merge(fold_stability_summary(geometry), on="phase", validate="one_to_one")
        breaks, boundaries, break_cv, break_test, density = breakpoint_results(c, trades, rng)
        densities.append(density)
        break_primary = breaks.query("grid == 132").iloc[0]
        subset_primary = subset_cv.query("sample == 'all saved folds'").iloc[0]
        counts = peak_records.query("primary_mode and coordinates == 'linear time'").groupby(
            ["source", "smoothing_log_sd"], dropna=False
        ).size()
        summary.append(dict(
            timeframe=title, training_announcements=len(c["train"]), testing_announcements=len(c["test"]),
            fitted_K=len(shares), phases_above_0_1_pct=np.sum(shares >= .001),
            entropy_effective_weight_count=np.exp(-xlogy(shares, shares).sum()),
            fitted_linear_modes=int(mode_screen(fitted.query("coordinates == 'linear time'")).sum()),
            fitted_log_modes=int(mode_screen(fitted.query("coordinates == 'log time'")).sum()),
            empirical_train_linear_modes=int(counts.get(("train", .20), 0)),
            empirical_test_linear_modes=int(counts.get(("test", .20), 0)),
            cv_subset_count=int(subset_primary.one_se_components),
            primary_segments=int(break_primary.one_se_segments), primary_breaks=int(break_primary.breaks),
            min_segments_across_grids=breaks.one_se_segments.min(), max_segments_across_grids=breaks.one_se_segments.max(),
            segment_test_gain_bits=break_primary.test_gain_bits_per_trade,
            segment_test_gain_ci_low=break_primary.ci_low, segment_test_gain_ci_high=break_primary.ci_high,
        ))
        for name, table in (
            ("phase_properties", phase), ("phase_pair_overlap", overlap), ("timing_modes", peak_records),
            ("phase_fold_stability", geometry), ("component_subset_cv_events", subset_event),
            ("component_subset_cv", subset_cv), ("component_subset_heldout", subset_held),
            ("breakpoint_grid_summary", breaks), ("breakpoint_locations", boundaries),
            ("breakpoint_cv", break_cv), ("breakpoint_heldout_scores", break_test),
        ):
            tables.setdefault(name, []).append(table.assign(timeframe=title))
        print(title, "complete", flush=True)
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    tables["timing_feature_summary"] = pd.DataFrame(summary)
    thresholds = []
    for labels, group in tables["timing_modes"].groupby(
            ["timeframe", "source", "coordinates", "smoothing_log_sd"], dropna=False):
        for pct in PROMINENCE_PCT:
            ratio = 1 + pct/100
            thresholds.append((*labels, pct, ratio, mode_screen(group, ratio).sum()))
    tables["mode_count_sensitivity"] = pd.DataFrame(
        thresholds, columns=["timeframe", "source", "coordinates", "smoothing_log_sd",
                             "minimum_prominence_pct", "minimum_valley_ratio", "resolved_modes"]
    )
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    plots(contexts, phase_curves, densities, tables["timing_modes"].query("source == 'fitted'"),
          tables["breakpoint_cv"], tables["breakpoint_grid_summary"], tables["component_subset_cv"])
    plot_prominence_sensitivity(tables["timing_modes"], tables["mode_count_sensitivity"], headlines.timeframe)
    provenance = {
        "analysis_sha256": sha256_file(Path(__file__)), "model_report_key": report_key,
        "run_keys": {c["period"].name: c["frozen"]["run_key"] for c in contexts},
        "fit_sha256": {c["period"].name: c["frozen"]["fit_sha256"] for c in contexts},
        "ledger_sha256": sha256_file(HERE / "results/trade_ledger.csv.gz"),
        "mode_thresholds": {"valley_ratio": MODE_RATIO, "prominence_sensitivity_pct": PROMINENCE_PCT,
                            "log_smoothers": SMOOTHING},
        "breakpoint_grids": [84, 132, 208], "breakpoint_candidates": list(range(1, MAX_SEGMENTS+1)),
        "bootstrap_draws": {"heldout_intervals": 5000, "breakpoint_locations": 500},
    }
    (OUT / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
