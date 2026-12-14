"""Recompute timing-model tables on verified partitions and make frozen density plots."""
import argparse
import ast
import json
import logging
from pathlib import Path
import pickle
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from samples import OUTPUT, ROOT
from fit_timing import cme, eurex, timeframe, install_shape
from hpt_train_validation import BENCH_SOURCE, execute, read_cells, sha256_file, source_cell
from hpt_timeframes_regularized.timing_metrics import timing_scores
from analyze_timing_components import (breakpoint_results, component_support, observed_modes,
                                       phase_results, capped_mean_amplitudes, PROMINENCE_PCT)
from timing_review import compare_segmentations
from release_surprise_settings import PMI

sys.path.insert(0, str(ROOT / "CME_Pooled_80_20/benchmark_review"))
from run_benchmarks import restricted_fitters

FIGURES = ROOT / "Final_Submission/figures/draft3"
OLD_EARLY = ROOT / "workflow/hpt_timeframes_regularized/runs/eurex_before_2021/1c760e98061ab8e1"
NAMES = {
    "eurex_before_2021": "Eurex before 2021",
    "eurex_from_2021": "Eurex from 2021",
    "cme_full_80_20": "CME pooled",
}
BENCHMARKS = ("poisson_homogeneous", "powerlaw_omori", "hawkes", "acd_weibull")
LABELS = dict(zip(("mixture", *BENCHMARKS),
                  ("Mixture", "Homogeneous Poisson", "Omori", "Hawkes", "Weibull ACD")))
RNG = np.random.default_rng(20261203)


def get_runs(root):
    later = eurex(root)
    pooled = cme()
    early_ns, code, provenance = timeframe.load_venue("EUREX")
    period = next(p for p in timeframe.PERIODS if p.name == "eurex_before_2021")
    early = timeframe.prepare(period, (early_ns, code, provenance), .2, root, fixed_test_start="2020-03-04")
    return early, later, pooled


def fit_benchmarks(run):
    model = run["ns"]
    notebook = ROOT / "workflow" / BENCH_SOURCE
    cells = read_cells(notebook)
    config = ast.parse(source_cell(cells, "Configuration"))
    end = next(i for i, node in enumerate(config.body) if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "RUN_DIR" for target in node.targets))
    ns = {"__name__": "__main__", "print": lambda *args, **kwargs: None}
    execute(ast.Module(body=config.body[:end], type_ignores=[]), ns, "<benchmark configuration>")
    ns.update({key: model[key] for key in ("Y_ALL", "EVENT_NAMES", "EDGES", "LN_EDGES", "delays_by_event")})
    ns["BIN_WIDTHS"] = np.diff(ns["EDGES"])
    for title, code in cells:
        if title.startswith(("Evaluation framework", "Benchmark")):
            execute(code, ns, title)
    fitters = {key: ns["BENCHMARKS"][key]["fit_fn"] for key in BENCHMARKS}
    fitters.update(restricted_fitters(ns["EDGES"], ns["fit_phi"]))
    names = ns["EVENT_NAMES"]
    delays = [model["delays_by_event"][key] for key in names]
    return np.stack([fitters[key](ns["Y_ALL"], delays, names)["q"] for key in BENCHMARKS])


def breaks(runs, ledger):
    dates = pd.read_csv(OUTPUT / "event_index.csv", parse_dates=["release_date"])
    dates = dates.assign(common_release=dates.common)
    for name, result in compare_segmentations(dates, ledger, RNG).items():
        result.to_csv(OUTPUT / f"common_{name}.csv", index=False)
    results = []
    for run in runs:
        records = run["records"]
        period = timeframe.Period(run["info"]["period"], run["info"]["venue"])
        context = dict(period=period, train=records.loc[records.partition.eq("train")],
                       test=records.loc[records.partition.eq("test")])
        one = breakpoint_results(context, ledger.loc[ledger.venue.eq(period.venue)], RNG)[:4]
        results.append([result.assign(sample=NAMES[period.name]) for result in one])
    for name, frames in zip(("model_scores", "model_locations", "model_cv", "model_baselines"), zip(*results)):
        pd.concat(frames).to_csv(OUTPUT / f"break_{name}.csv", index=False)


def checked_model(run, folder):
    name = run["info"]["period"]
    info = json.loads((folder / "frozen_training.json").read_text())
    path = folder / "final_fits.pkl"
    if sha256_file(path) != info["fit_sha256"]:
        raise ValueError(f"Fit fingerprint mismatch for {name}")
    split = pd.read_csv(folder / "split_events.csv", parse_dates=["date"])
    columns = ["event", "date", "trades", "partition"]
    pd.testing.assert_frame_equal(split[columns].sort_values("event", ignore_index=True),
                                  run["records"][columns].sort_values("event", ignore_index=True))
    with path.open("rb") as stream:
        fit = pickle.load(stream)["all"]
    if fit["names"] != run["ns"]["EVENT_NAMES"] or set(run["test"].event).intersection(fit["names"]):
        raise ValueError(f"Fit membership mismatch for {name}")
    if "selected_k" in info and fit["spec"]["K"] != info["selected_k"]:
        raise ValueError(f"Frozen component count mismatch for {name}")
    return fit, info


def plot_density_panel(ax, profile, label, k, benchmark, sensitivity_k=None):
    edges = np.r_[profile.lower_us.iloc[0], profile.upper_us.to_numpy()]
    widths = np.diff(edges)
    train_mass, pool, candidate = profile.training_mass, profile.heldout_mass, profile.mixture
    centers = (edges[:-1] + edges[1:]) / 2
    for kind, q, marker, color in (("Training", train_mass, "o", "#496e96"),
                                   ("Held out", pool, "+", "#16796d")):
        keep = q > 0
        ax.plot(centers[keep], (q/widths)[keep], label=kind, color=color,
                linestyle="none", marker=marker, markersize=3.0, alpha=.77)
    ax.stairs(candidate/widths, edges, baseline=None, color="#a13e2d", lw=1.45, label="Mixture")
    ax.stairs(profile[benchmark]/widths, edges, baseline=None, color="#393c42", lw=1.0,
              linestyle=":", label="Best benchmark")
    if "fixed_K7_sensitivity" in profile:
        q = profile.fixed_K7_sensitivity
        ax.stairs(q/widths, edges, baseline=None, color="#765186", linestyle="--",
                  lw=1, label=rf"Sensitivity ($K={sensitivity_k}$ retained)")
    ax.set_xscale("symlog", linthresh=1, linscale=.65)
    ax.set(yscale="log", xlim=(0, 100000), ylim=(2e-8, .13),
           title=rf"{label} ($K={k}$)", xlabel=f"Scheduled-time delay\nDotted: {LABELS[benchmark]}")
    ax.set_xticks([0, 1, 10, 100, 1000, 10000, 100000],
                  ["0", "1 µs", "10 µs", "0.1 ms", "1 ms", "10 ms", "100 ms"],
                  rotation=30, ha="right", fontsize=8)
    ax.grid(which="major", alpha=.20)


def forecast_after_amplitude_filter(ns, fit):
    """Prune training-fitted phases and renormalize their frozen forecast shares."""
    d = ns["decode"](fit["x"], ns["spec_of"](fit))
    means = capped_mean_amplitudes(d, ns["LOG_A_MAX"])
    shares = ns["gamma_predictive_shape"](fit["x"], fit["spec"], phase_shares=True)
    shapes = ns["phase_q"](d["ell"], d["shape"], d["power"], ns["LN_EDGES"])[0]
    full = ns["gamma_predictive_shape"](fit["x"], fit["spec"])
    np.testing.assert_allclose(shares @ shapes, full, atol=1e-12)
    keep = means >= 1
    if not keep.any():
        raise ValueError("No component reaches one expected execution per announcement")
    weights = np.where(keep, shares, 0)
    weights /= weights.sum()
    return weights @ shapes, weights, shapes, shares, means


def analyze(run, folder, profiles, ledger, ax, detail_dir, sensitivity_folder=None):
    name = run["info"]["period"]
    label = NAMES[name]
    fit, info = checked_model(run, folder)
    ns = dict(run["ns"], RUN_DIR=detail_dir, WORKERS=1, logger=logging.getLogger(name))
    for prefix in ("Engine 1", "Engine 2"):
        execute(run["code"][prefix], ns, prefix)
    install_shape(ns)
    edges = ns["EDGES"]
    widths = np.diff(edges)
    test = run["test"]
    held = run["test_counts"]
    # Calendar corrections and the frozen model must agree at the event/bin level.
    selected = ledger.loc[(ledger.venue == run["info"]["venue"]) & (ledger.delay_ns > 0)]
    by_release = selected.groupby("event").delay_ns
    for names, counts in ((ns["EVENT_NAMES"], ns["Y_ALL"]), (test.event, held)):
        for event, expected in zip(names, counts, strict=True):
            observed = np.histogram(by_release.get_group(event).to_numpy() / 1000, bins=edges)[0]
            np.testing.assert_array_equal(observed, expected, err_msg=event)
    test_n = held.sum(axis=1)
    pool = held.sum(axis=0)/held.sum()
    train_mass = ns["Y_ALL"].sum(axis=0)/ns["Y_ALL"].sum()
    candidate, weights, full_shapes, full_shares, means = forecast_after_amplitude_filter(ns, fit)
    retained = int((means >= 1).sum())
    pd.DataFrame(dict(training_phase=np.arange(1, len(means)+1), mean_amplitude=means, retained=means >= 1,
                      training_share=full_shares, forecast_share=weights)).to_csv(OUTPUT / f"{name}_amplitude_filter.csv", index=False)
    assert np.isclose(candidate.sum(), 1)
    all_profiles = np.vstack((candidate, profiles))
    np.testing.assert_array_less(-1e-14, all_profiles)
    np.testing.assert_allclose(all_profiles.sum(axis=1), 1, atol=1e-12)
    profile = pd.DataFrame({"lower_us": edges[:-1], "upper_us": edges[1:],
                            "training_mass": train_mass, "heldout_mass": pool})
    for key, q in zip(LABELS, all_profiles, strict=True):
        profile[key] = q

    event_scores = np.stack([timing_scores(held, q, widths).timing_bits.to_numpy() for q in all_profiles])
    saved_profile = folder / "conditional_profile.csv"
    if saved_profile.is_file():
        archived = pd.read_csv(saved_profile)
        np.testing.assert_allclose(archived.to_numpy(), np.column_stack(
            (edges[:-1], edges[1:], full_shares @ full_shapes, train_mass, pool)), rtol=1e-12, atol=1e-14)
    saved_scores = folder / "conditional_scores.json"
    if saved_scores.is_file():
        archived = json.loads(saved_scores.read_text())
        raw_bits = timing_scores(held, full_shares @ full_shapes, widths).timing_bits.to_numpy()
        np.testing.assert_allclose(
            [archived["pooled_bits"], archived["announcement_bits"]],
            [raw_bits.sum()/test_n.sum(), np.mean(raw_bits/test_n)],
            atol=1e-12,
        )
    if name == "eurex_before_2021":
        previous_key = json.loads((folder / "manifest.json").read_text())["selection"]["cv_source_run_key"]
        previous, _ = checked_model(run, folder.parent / previous_key)
        previous_mass, previous_weights, _, _, _ = forecast_after_amplitude_filter(ns, previous)
        previous_score = timing_scores(held, previous_mass, widths).timing_bits.sum() / test_n.sum()
        pd.DataFrame([{
            "previous_k": previous["spec"]["K"], "selected_k": fit["spec"]["K"],
            "test_dates": test.date.nunique(), "test_executions": test_n.sum(),
            "previous_retained_K": int(np.count_nonzero(previous_weights)), "previous_pooled_bits": previous_score,
            "selected_pooled_bits": event_scores[0].sum() / test_n.sum(),
        }]).to_csv(OUTPUT / "early_eurex_component_sensitivity.csv", index=False)
    if name == "cme_full_80_20":
        archive = ROOT / "CME_Pooled_80_20"
        previous_key = json.loads((archive / "summary.json").read_text())["run_key"]
        previous, _ = checked_model(run, archive / "runs" / name / previous_key)
        previous_mass, previous_weights, _, _, _ = forecast_after_amplitude_filter(ns, previous)
        previous_score = timing_scores(held, previous_mass, widths).timing_bits.sum() / test_n.sum()
        # Nominal integer-microsecond edges pass through exp(log(edge)).
        first = np.rint(edges[1:] * 1000).astype(np.int64) <= 10_000
        acd = profiles[BENCHMARKS.index("acd_weibull")]
        early_gain = (held[:, first] @ np.log2(candidate[first] / acd[first])).sum() / test_n.sum()
        pd.DataFrame([{
            "previous_retained_K": int(np.count_nonzero(previous_weights)), "previous_pooled_bits": previous_score,
            "observed_early_pct": 100 * pool[first].sum(),
            "mixture_early_pct": 100 * candidate[first].sum(),
            "acd_early_pct": 100 * acd[first].sum(),
            "early_log_score_gain": early_gain,
        }]).to_csv(OUTPUT / "cme_early_score_diagnostic.csv", index=False)
    dates, unique = pd.factorize(test.date, sort=False)
    boot = RNG.integers(len(unique), size=(9999, len(unique)))
    total = np.bincount(dates, weights=test_n)[boot].sum(axis=1)
    results = []
    for key, q, bits in zip(LABELS, all_profiles, event_scores, strict=True):
        delta = np.bincount(dates, weights=event_scores[0]-bits)[boot].sum(axis=1)/total
        results.append(dict(sample=label, model=LABELS[key], key=key, pooled=bits.sum()/test_n.sum(),
                            event_mean=np.mean(bits/test_n), tv=.5*np.abs(pool-q).sum(),
                            mixture_gain=(event_scores[0]-bits).sum()/test_n.sum(),
                            ci_low=np.quantile(delta,.025), ci_high=np.quantile(delta,.975),
                            test_dates=len(unique), test_releases=len(test), test_executions=test_n.sum(),
                            zero_bins_occupied=int(np.any(held[:, q == 0] > 0, axis=0).sum())))
    sensitivity = None
    if sensitivity_folder is not None:
        alternate, archive = checked_model(run, sensitivity_folder)
        if not archive.get("fixed_candidate") or alternate["spec"]["K"] != 7:
            raise ValueError("Expected the frozen fixed-size seven-component sensitivity")
        q, alternate_weights, _, _, _ = forecast_after_amplitude_filter(ns, alternate)
        np.testing.assert_allclose(q.sum(), 1, atol=1e-12)
        bits = timing_scores(held, q, widths).timing_bits.to_numpy()
        delta = bits - event_scores[0]
        paired = np.bincount(dates, weights=delta)[boot].sum(axis=1)/total
        low, high = np.quantile(paired, [.025, .975])
        sensitivity = dict(sample=label, K=int(np.count_nonzero(alternate_weights)), fitted_K=7, pooled=bits.sum()/test_n.sum(),
                           event_mean=np.mean(bits/test_n), tv=.5*np.abs(pool-q).sum(),
                           gain_vs_selected=delta.sum()/test_n.sum(), ci_low=low, ci_high=high,
                           test_dates=len(unique), test_executions=test_n.sum(),
                           training_grad_norm=archive["training_grad_norm"],
                           training_min_ess=archive["training_min_ess"],
                           training_warnings=archive["training_warnings"],
                           engine_converged=archive["engine_converged"],
                           refresh_converged=archive["refresh_converged"])
        profile["fixed_K7_sensitivity"] = q
    profile.to_csv(OUTPUT / f"{name}_profiles.csv", index=False)
    best = BENCHMARKS[int(np.argmax(event_scores[1:].sum(axis=1)))]
    plot_density_panel(ax, profile, label, retained, best, sensitivity["K"] if sensitivity else None)
    model = timeframe.Period(name, run["info"]["venue"])
    split = run["records"]
    whole = [
        *run["ns"]["EVENT_NAMES"], *test.event.tolist()
    ]
    ctx = dict(title=label, period=model, ns=dict(ns, Y_ALL=np.vstack((ns["Y_ALL"], held))),
               fit=fit, name_index=pd.Index(whole), directory=folder,
               manifest=json.loads((folder / "manifest.json").read_text()),
               train=split.loc[split.partition.eq("train")], test=test)
    cv = sorted(path for path in folder.glob("cv_*") if path.is_dir())
    phases, overlap, mode, q, shares, _ = phase_results(ctx, ledger, RNG, forecast_shares=weights)
    all_modes = pd.concat([mode, observed_modes(ctx, ledger.loc[ledger.venue.eq(model.venue)])])
    phases.assign(sample=label).to_csv(OUTPUT / f"{name}_phases.csv", index=False)
    overlap.assign(sample=label).to_csv(OUTPUT / f"{name}_overlap.csv", index=False)
    all_modes.assign(sample=label).to_csv(OUTPUT / f"{name}_modes.csv", index=False)
    if len(cv) == 1:
        ctx["cv_dir"] = cv[0]
        try:
            support = component_support(ctx, full_shapes, full_shares)
        except (RuntimeError, ValueError, FileNotFoundError) as error:
            print(f"{label} deletion diagnostic: {error}", flush=True)
        else:
            for index, frame in enumerate(support):
                if isinstance(frame, pd.DataFrame):
                    frame.to_csv(OUTPUT / f"{name}_component_support_{index}.csv", index=False)
    dispersion = ns["decode"](fit["x"], ns["spec_of"](fit))["phi"]
    return results, dict(sample=label, K=fit["spec"]["K"], retained_K=retained, **run["info"], **{
        k: info[k] for k in ("training_converged", "training_grad_norm", "training_warnings",
                             "training_min_ess", "passes_cv_reliability_gate")
    }, fixed_candidate=info.get("fixed_candidate", False), rapid=info.get("rapid", False),
       refresh_converged=fit.get("refresh_converged"), min_hessian_eigenvalue=fit.get("hess_min_eig"),
       phi=dispersion, engine_converged=fit.get("engine_converged", fit.get("converged"))), sensitivity


def finish_density_figure(fig, axes):
    entries = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        entries.update(zip(labels, handles))
    fig.legend(entries.values(), entries.keys(), loc="outside lower center",
               ncols=len(entries), frameon=False, fontsize=8)
    fig.savefig(FIGURES / "timing_densities.pdf", bbox_inches="tight", transparent=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_directory", type=Path)
    parser.add_argument("--stage", choices=("breaks", "benchmarks", "models"), required=True)
    parser.add_argument("--fixed-fits", type=Path)
    args = parser.parse_args()
    timeframe.configure_runtime()
    runs = get_runs(args.fit_directory)
    ledger = pd.read_csv(OUTPUT / "trade_ledger.csv.gz", low_memory=False)
    if args.stage == "breaks":
        breaks(runs, ledger)
        return
    if args.stage == "benchmarks":
        for run in runs:
            key = run["info"]["period"]
            np.save(OUTPUT / f"{key}_benchmarks.npy", fit_benchmarks(run))
            print(f"{key} benchmark profiles ready.", flush=True)
        return
    rows, diagnostics, sensitivities = [], [], []
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained", sharey=True)
    for ax, run in zip(axes, runs, strict=True):
        key = run["info"]["period"]
        if key == "eurex_before_2021":
            folder = OLD_EARLY
        else:
            run_key = json.loads((args.fit_directory / key / "latest.json").read_text())["run_key"]
            folder = args.fit_directory / key / run_key
            if args.fixed_fits and not (folder / "result.json").exists():
                folder = args.fixed_fits / key
        if not (folder / "frozen_training.json").exists():
            continue
        profiles = np.load(OUTPUT / f"{key}_benchmarks.npy")
        alternate = args.fixed_fits / key if args.fixed_fits and key == "eurex_from_2021" else None
        if alternate == folder or (alternate is not None and not (alternate / "frozen_training.json").is_file()):
            alternate = None
        with tempfile.TemporaryDirectory(prefix="draft3-timing-") as directory:
            result, info, sensitivity = analyze(run, folder, profiles, ledger, ax, Path(directory), alternate)
        rows.extend(result)
        diagnostics.append(info)
        if sensitivity is not None:
            sensitivities.append(sensitivity)
        selection = folder / "cv_timing_by_announcement.csv"
        if selection.is_file():
            table = pd.read_csv(folder / "cv_selection.csv")
            table.to_csv(OUTPUT / f"{key}_selection.csv", index=False)
    axes[0].set_ylabel("Density per µs")
    for ax in axes:
        if not ax.has_data():
            ax.set_visible(False)
    finish_density_figure(fig, axes)
    pd.DataFrame(rows).to_csv(OUTPUT / "timing_scores.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUTPUT / "fit_diagnostics.csv", index=False)
    if sensitivities:
        pd.DataFrame(sensitivities).to_csv(OUTPUT / "timing_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
