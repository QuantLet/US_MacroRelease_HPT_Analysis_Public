"""Rebuild the release-surprise and reviewer evidence from the bundled inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hpt-revision-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reaction_data import (
    FLOOR_NS, NATIVE, SHIFTS_US, WINDOWS, aggregate_windows, audit_reactions,
    load_reactions, timestamp_stress,
)
from frozen_model_review import run_frozen_checks
from release_surprise_settings import PMI, SERIES, VENUE_FILES
from surprise_estimates import (
    analyze_surprise, currency_and_release_comparisons, early_window_review, make_event_panel,
)
from timing_review import audit_final_models, compare_segmentations, evaluate_late_hump


HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parent / "workflow"
BREAK_INPUT = HERE.parent / "inputs" / "structural_break_inputs"
COLORS = {"EUREX": "#11636d", "CME": "#803922"}
VENUES = ("EUREX", "CME")
PLOT_BINS = [0, .25, .5, .75, 1, 1.5, np.inf]


def summarize_bins(panel, rng):
    sample = panel.loc[panel.scope.eq("all") & panel.release.isin(PMI) & panel.merge_status.eq("matched")].copy()
    sample["bin"] = pd.cut(sample.abs_surprise_sd, PLOT_BINS, right=False, labels=False)
    summaries = []
    measures = ("notional_200us_m", "markout_200us_bps", "arrival_10us_pct", "log_first_capped_100ms")
    for (venue, number), group in sample.groupby(["venue", "bin"]):
        for measure in measures:
            usable = group.dropna(subset=[measure])
            clusters = usable.groupby("release_date")[measure].agg(["sum", "size"])
            if clusters.empty:
                continue
            draws = rng.integers(len(clusters), size=(5000, len(clusters)))
            boot = clusters["sum"].to_numpy()[draws].sum(axis=1) / clusters["size"].to_numpy()[draws].sum(axis=1)
            mean, lo, hi = [usable[measure].mean(), *np.quantile(boot, [.025, .975])]
            if measure.startswith("log_"):
                mean, lo, hi = np.exp([mean, lo, hi])
            summaries.append(dict(venue=venue, outcome=measure, bin_order=int(number),
                                  bin_lo=PLOT_BINS[number], bin_hi=PLOT_BINS[number+1],
                                  mean_surprise=usable.abs_surprise_sd.mean(), events=len(usable),
                                  dates=len(clusters), mean=mean, ci_low=lo, ci_high=hi))
    return pd.DataFrame(summaries)


def format_axis(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=180, facecolor="white")
    fig.savefig(output / f"{name}.svg", facecolor="white")
    plt.close(fig)


def plot_surprises(bins, output):
    outcomes = [
        ("notional_200us_m", "200 µs entry notional", "Native currency, millions"),
        ("markout_200us_bps", "10-second markout for 200 µs entries", "Gross markout, bp"),
        ("arrival_10us_pct", "Arrival within 10 µs", "Announcements, %"),
        ("log_first_capped_100ms", "First recorded arrival", "Geometric delay, µs"),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(10, 10.5), layout="constrained", sharex=True, sharey="row")
    for row, (outcome, title, units) in enumerate(outcomes):
        for col, venue in enumerate(VENUES):
            ax = axes[row, col]
            x = bins.loc[bins.venue.eq(venue) & bins.outcome.eq(outcome)].sort_values("bin_order")
            ax.vlines(x.mean_surprise, x.ci_low, x.ci_high, color=COLORS[venue], lw=1.5)
            ax.scatter(x.mean_surprise, x["mean"], color=COLORS[venue], s=30, zorder=3)
            suffix = f" ({NATIVE[venue]})" if row == 0 else ""
            ax.set_title(f"{venue} · {title}{suffix}", fontsize=10, loc="left")
            if col == 0:
                ax.set_ylabel(units)
            if row == 3:
                ax.set_yscale("log")
            if outcome == "markout_200us_bps":
                ax.axhline(0, color="#3e494d", lw=.7)
            format_axis(ax)
    fig.supxlabel("Absolute surprise in within-series standard deviations")
    fig.suptitle("Trade reactions to ISM surprises", fontsize=15)
    save(fig, output, "ism_surprise_outcomes")


def plot_clock_stress(results, output):
    outcomes = [
        ("arrival_10us_pct", "Arrival by 10 µs", "pp"),
        ("notional_200us_m", "200 µs entry notional", "%"),
        ("markout_bps", "200 µs entry markout", "bp"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(10.3, 7.2), layout="constrained", sharex=True)
    for row, (outcome, title, unit) in enumerate(outcomes):
        for col, venue in enumerate(VENUES):
            ax = axes[row, col]
            data = results.loc[results.venue.eq(venue) & results.outcome.eq(outcome) & results.status.eq("ok")]
            pos = data.shift_us.map(dict(zip(SHIFTS_US, range(len(SHIFTS_US)))))
            ax.vlines(pos, data.ci_low, data.ci_high, color=COLORS[venue], lw=1.5)
            ax.scatter(pos, data.effect, color=COLORS[venue], s=26, zorder=3)
            ax.axhline(0, color="#717777", lw=.7)
            ax.axvline(SHIFTS_US.index(0), color="#b6bbba", lw=.7, ls="--")
            ax.set_title(f"{venue} · {title} ({unit})", fontsize=10, loc="left")
            ax.set_xticks(range(len(SHIFTS_US)), [str(s) for s in SHIFTS_US])
            format_axis(ax)
    fig.supxlabel("Shift of the release origin, µs")
    fig.supylabel("Estimated change per SD of absolute surprise")
    fig.suptitle("Sensitivity to release timestamp shifts", fontsize=15)
    save(fig, output, "release_clock_sensitivity")


def plot_timing(profiles, late, output):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), layout="constrained")
    for col, venue in enumerate(VENUES):
        ax = axes[0, col]
        data = profiles.loc[profiles.scope.eq("all") & profiles.venue.eq(venue)]
        edges = np.r_[data.lo_us.iloc[0], data.hi_us]
        lo = np.searchsorted(edges, .1)
        for field, label, color in (
            ("observed_test_density", "Observed 2023–2025", "#303337"),
            ("optimized_train_density", "Training-selected breaks", COLORS[venue]),
            ("original_cutoff_train_density", "Original cutoffs", "#989072"),
        ):
            values = data[field].to_numpy()[lo:]
            ax.stairs(np.where(values > 0, values, np.nan), edges[lo:], label=label, color=color, lw=1.3)
        ax.set(xscale="log", yscale="log", xlabel="Recorded delay, µs", ylabel="Trade density per µs")
        ax.set_title(f"{venue} · chronological test", loc="left", fontsize=10)
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        format_axis(ax)
        ax = axes[1, col]
        data = late.loc[late.scope.eq("all") & late.venue.eq(venue) & late.bin_low_ms.between(25, 60)]
        mid = data.bin_low_ms + .5
        ax.axvspan(37, 47, color="#e6e0d0", alpha=.7, lw=0)
        ax.fill_between(mid, data.ci_low, data.ci_high, color=COLORS[venue], alpha=.17)
        ax.plot(mid, data.mean_trades, color=COLORS[venue], lw=1.6)
        ax.set(xlabel="Recorded delay, ms", ylabel="Mean trades per event per ms")
        ax.set_title(f"{venue} · common ISM dates", loc="left", fontsize=10)
        format_axis(ax)
    fig.suptitle("Timing break validation and the reported late hump", fontsize=15)
    save(fig, output, "timing_breaks_and_late_hump")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_tables(tables, output):
    for name, data in tables.items():
        data.to_csv(output / f"{name}.csv", index=False)


def model_audits(events, trades, output):
    tables = audit_final_models(WORKFLOW)
    tables.update(run_frozen_checks(WORKFLOW, events, trades, np.random.default_rng(20261126)))
    runs = WORKFLOW / "hpt_timeframes_regularized" / "runs"
    diagnostics = []
    for period in ("eurex_before_2021", "eurex_from_2021"):
        pointer = runs / period / "latest.json"
        run = pointer.parent / json.loads(pointer.read_text())["run_key"]
        selection = pd.read_csv(run / "cv_selection.csv")
        for cv_dir in run.glob("cv_*"):
            if not cv_dir.is_dir():
                continue
            for entry in selection.itertuples():
                folds = pd.read_csv(cv_dir / f"fits_all_K{entry.K}.csv")
                if not folds.grad_norm.le(1e-6).sum() == entry.folds_converged:
                    raise ValueError(f"CV gradient records disagree for {period}/K={entry.K}")
                diagnostics.append({"period": period, "K": entry.K,
                                    "whole_training_gradient": entry.whole_set_grad_norm,
                                    "folds_passing_gradient": entry.folds_converged,
                                    "folds_passing_gradient_and_ess50": (
                                        folds.grad_norm.le(1e-6) & folds.min_ess.ge(50)
                                    ).sum(), "minimum_fold_ess": entry.fold_min_ess,
                                    "mean_fold_minimum_ess": entry.fold_avg_ess})
    tables["eurex_cv_numerical_diagnostics"] = pd.DataFrame(diagnostics)
    save_tables(tables, output)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["code_sha256"] = {p.name: sha256(p) for p in HERE.glob("*.py")}
    manifest["model_audits_completed"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def run(event_dir, release_dir, output, mode):
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261125)
    events, trades, release_values, scales, limits, field_coverage = load_reactions(event_dir, release_dir)
    print(f"Loaded {len(events):,} venue-announcements and {len(trades):,} trade records", flush=True)
    if mode == "models":
        model_audits(events, trades, output)
        return
    audits = audit_reactions(events, trades)
    windows = aggregate_windows(events, trades)
    panel = make_event_panel(windows)
    stress = timestamp_stress(events, trades)
    tables = analyze_surprise(panel, stress)
    tables.update(currency_and_release_comparisons(windows, panel))
    tables.update(early_window_review(events, trades))
    bins = summarize_bins(panel, rng)
    break_events, break_trades, *_ = load_reactions(BREAK_INPUT, release_dir)
    breaks = compare_segmentations(break_events, break_trades, rng)
    late = evaluate_late_hump(events, trades, rng)
    print("Exporting source coverage, estimates and figures.", flush=True)
    save_tables({**audits, **tables, **breaks, **late,
                       "event_index": events, "release_source_values": release_values,
                       "surprise_scales": scales, "field_coverage": field_coverage,
                       "surprise_plot_bins": bins}, output)
    for name, data in (("trade_ledger", trades), ("event_window_panel", windows),
                       ("event_surprise_panel", panel), ("shifted_event_windows", stress)):
        data.to_csv(output / f"{name}.csv.gz", index=False,
                    compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
    plot_surprises(bins, output)
    plot_clock_stress(tables["timestamp_stress"], output)
    plot_timing(breaks["break_timing_profiles"], late["late_hump_profiles"], output)

    paths = [*(Path(event_dir) / f for f, _ in VENUE_FILES.values()),
             *(Path(release_dir) / f for f, _, _ in SERIES.values())]
    manifest = {
        "inputs_sha256": {p.name: sha256(p) for p in paths},
        "break_inputs_sha256": {name: sha256(BREAK_INPUT / name) for name, _ in VENUE_FILES.values()},
        "code_sha256": {p.name: sha256(p) for p in HERE.glob("*.py")},
        "venue_events": len(events), "trade_records": len(trades),
        "matched_surprise_events": int(events.merge_status.eq("matched").sum()),
        "model_audits_completed": False,
        "main_local_currency": NATIVE, "capture_windows_us": WINDOWS, "clock_shifts_us": SHIFTS_US,
        "floor_reference_ns": FLOOR_NS, "ism_magnitude_tertile_edges_points": limits,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(tables["primary_surprise_estimates"][[
        "venue", "outcome", "events_used", "effect", "ci_low", "ci_high", "holm_p", "status",
    ]].to_string(index=False), flush=True)
    if mode == "all":
        model_audits(events, trades, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-dir", type=Path, default=WORKFLOW / "Event_data")
    parser.add_argument("--release-dir", type=Path, default=HERE / "Release_surprise_data")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--mode", choices=("all", "observational", "models"), default="all")
    args = parser.parse_args()
    run(args.event_dir, args.release_dir, args.output, args.mode)
