"""Generate manuscript graphics and evaluate the later Eurex concentration."""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from samples import ROOT
from executions import FIGURES, RNG, euro_convert, save, subset
from reaction_data import select_window
from release_surprise_settings import PMI
from old_analysis_extensions import analyze as ext

sys.path.insert(0, str(ROOT / "revision/old_analysis_extensions"))
from plot_late_group_comparison import BONDS, EDGES_MS, EQUITY, event_profiles
from test_late_single_peak import POOLED, scan_designs
from test_late_modes import scan_setup

VENUES = ("CME", "EUREX")
COLORS = ("#305b80", "#9d3e2f", "#13766e", "#865488")
LABELS = (*PMI, "NFP", "FOMC")
NAMES = ("ISM Manufacturing", "ISM Services", "Nonfarm Payrolls", "FOMC rate decision")


def finish(fig, name, *, legend_size=8, marker_scale=1):
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels),
               frameon=False, fontsize=legend_size, markerscale=marker_scale)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", transparent=True)
    plt.close(fig)


def signed_date_plot(events, trades):
    """Show pre- and post-release executions on one signed time axis per venue."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 10.4), layout="constrained")
    marker_size = 2.6
    colors = ("#000099", "#0099ff", "#a5e600", "#ff7300")
    ticks = np.power(10., np.arange(-3, 6))
    labels = ["1 ns", "10 ns", "100 ns", "1 µs", "10 µs", "100 µs",
              "1 ms", "10 ms", "100 ms"]
    for ax, venue in zip(axes, VENUES):
        dates = pd.DatetimeIndex(events.loc[events.venue.eq(venue), "release_date"].unique()).sort_values()
        local = trades.loc[trades.venue.eq(venue)]
        for release, color, marker in zip(LABELS, colors, ("o", "s", "v", "d")):
            points = local.loc[local.release.eq(release)]
            ax.plot(dates.get_indexer(points.release_date), points.delay_ns / 1000,
                    linestyle="none", marker=marker, markersize=marker_size, markerfacecolor=color,
                    markeredgecolor="none", label=release, rasterized=True)
        first = 3 if venue == "CME" else 0
        ax.set_yscale("symlog", linthresh=ticks[first], linscale=.12)
        magnitudes = ticks[first+1:]
        names = labels[first+1:]
        ax.set_yticks([*-magnitudes[::-1], 0, *magnitudes], [*names[::-1], "0", *names])
        ax.set_ylim(-100000, 100000)
        ax.axhspan(0, 3.7 if venue == "CME" else .907, color="#6e6e6e", alpha=.22, linewidth=0)
        ax.axhline(0, color="black", linewidth=.8)
        ax.set_xlim(-.5, len(dates)-.5)
        years = range(2020, 2026)
        ax.set_xticks([dates.searchsorted(pd.Timestamp(y, 1, 1)) for y in years], years)
        ax.tick_params(labelsize=13)
        ax.grid(True, which="major", alpha=.45)
        ax.spines[["top", "right"]].set_visible(True)
        ax.set_title("CME" if venue == "CME" else "Eurex", loc="left", fontsize=17)
        for y, direction in ((.75, "After release"), (.25, "Before release")):
            ax.text(-.115, y, direction, transform=ax.transAxes, rotation=90,
                    ha="center", va="center", fontsize=15)
        ax.set_xlabel("Event date", fontsize=16)
    finish(fig, "release_date_delays", legend_size=15, marker_scale=6.6 / marker_size)


def rank_plot(events, trades):
    ism = events.loc[events.release.isin(PMI)]
    data = select_window(subset(trades, ism), 0, 100_000).sort_values(
        ["event_id", "delay_ns", "position"], kind="stable"
    ).copy()
    data["rank"] = data.groupby("event_id").cumcount() + 1
    data = data.loc[data["rank"].le(50)]
    stats = []
    blocks = []
    for venue in VENUES:
        local = data.loc[data.venue.eq(venue) & data.currency.eq(ext.NATIVE[venue])].copy()
        code = ext.NATIVE[venue]
        local["markout_bp"] = 10000 * local.gross_pnl / local.mark_notional.where(local.mark_notional.gt(0))
        local["rank_start"] = 1 + 10 * ((local["rank"] - 1) // 10)
        block = local.groupby("rank_start").agg(
            mean_gross_markout=("gross_pnl", "mean"),
            mean_markout_bp=("markout_bp", "mean"), marked_fills=("markout_bp", "count"),
            mean_notional=("notional", "mean"), notional_fills=("notional", "count"),
        ).reset_index()
        blocks.append(block.assign(venue=venue, currency=code, rank_end=block.rank_start + 9))
        for metric in ("gross_pnl", "markout_bp", "notional"):
            by_rank = local.groupby("rank")[metric]
            stat = by_rank.agg(mean="mean", n="count", low=lambda x: x.quantile(.05),
                               high=lambda x: x.quantile(.95), median="median")
            stats.append(stat.assign(venue=venue, metric=metric).reset_index())
    profile = pd.concat(stats)
    save(pd.concat(blocks, ignore_index=True), "rank_blocks")
    save(profile, "rank_profile")
    render_ranks(profile)


def render_ranks(profile):
    fig, axes = plt.subplots(2, 3, sharex=True, figsize=(12, 6.2), layout="constrained")
    for row, venue in enumerate(VENUES):
        name = "CME" if venue == "CME" else "Eurex"
        code = ext.NATIVE[venue]
        for col, (metric, denom, label) in enumerate((
            ("gross_pnl", 1e3, f"Gross markout ({code} K)"),
            ("markout_bp", 1, "Gross markout (bp)"),
            ("notional", 1e6, f"Notional ({code} M)"),
        )):
            stat = profile.loc[profile.venue.eq(venue) & profile.metric.eq(metric)].set_index("rank")
            ax = axes[row, col]
            ax.plot(stat.index, stat["mean"]/denom, color="tab:blue", marker="o",
                    markerfacecolor="blue", markeredgecolor="blue", markersize=3,
                    linewidth=1 if col else 1.5, label="Mean")
            ax.fill_between(stat.index, stat.low/denom, stat.high/denom,
                            color="grey", alpha=.5, label="5th–95th percentiles")
            ax.axhline(0, color="black", linestyle="--", linewidth=1)
            ax.set_ylabel(f"{label} {name}")
            ax.set_xlim(-2, 52)
            ax.spines[["top", "right"]].set_visible(True)
            if row == 1:
                ax.set_xlabel("Trade position after release")
    axes[1, 1].sharey(axes[0, 1])
    finish(fig, "execution_rank")


def surprise_plot(panel):
    sample = panel.loc[panel.scope.eq("all") & panel.money.eq("native") & panel.release.isin(PMI)].copy()
    sample["bin"] = pd.cut(sample.abs_surprise_sd, [0, .25, .5, .75, 1, 1.5, np.inf],
                           include_lowest=True, right=False,
                           labels=["0–.25", ".25–.5", ".5–.75", ".75–1", "1–1.5", "≥1.5"])
    measures = ("arrival_10us", "notional_m_100us", "markout_bps_100us")
    rows = []
    for venue in VENUES:
        group = sample.loc[sample.venue.eq(venue)]
        for measure in measures:
            stats = group.groupby("bin", observed=False)[measure].agg(mean="mean", n="count")
            rows.append(stats.assign(venue=venue, measure=measure).reset_index())
    profile = pd.concat(rows)
    save(profile, "surprise_bins")
    render_surprise(profile)


def render_surprise(profile):
    measures = ("arrival_10us", "notional_m_100us", "markout_bps_100us")
    titles = ("Arrival by 10 µs (%)", "Notional by 100 µs (millions)", "10-second markout (bp)")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.25), layout="constrained")
    for i, venue in enumerate(VENUES):
        for ax, measure, title in zip(axes, measures, titles):
            stats = profile.loc[profile.venue.eq(venue) & profile.measure.eq(measure)].set_index("bin")
            x = np.arange(len(stats)) + (-.12 if i == 0 else .12)
            ax.plot(x, stats["mean"], marker="o", ms=4, color=COLORS[i], lw=1.4,
                    label="CME (USD)" if i == 0 else "Eurex (EUR)")
            ax.set_title(title, fontsize=10, loc="left")
            ax.set_xticks(np.arange(len(stats)), stats.index, rotation=35, ha="right", fontsize=8)
            ax.set_xlabel("Absolute surprise (series SD)")
            ax.grid(axis="y", alpha=.2)
    finish(fig, "surprise_bins")


def late_profiles(common, trades, rates, controls):
    eurex = common.loc[common.venue.eq("EUREX")]
    selected = select_window(subset(trades, eurex), 27_000, 57_000)
    groups = {EQUITY: "equity", BONDS: "government_bond", POOLED: "all"}
    profiles = {(label, metric): matrix for label, scope in groups.items()
                for metric, matrix in event_profiles(subset(selected, eurex, scope), eurex.index).items()}
    finish_late_counts(profiles)
    scan = scan_designs(profiles, *scan_setup(len(eurex)))
    save(scan, "late_search")
    rows = []
    panels = {}
    for venue, dates in common.groupby("venue"):
        for scope in ("all", "equity", "government_bond"):
            actual = subset(trades, dates, scope)
            money = actual.loc[actual.currency.eq(ext.NATIVE[venue])]
            for unit, ledger in (("native", money),
                                 ("EUR equivalent", euro_convert(actual, rates, dates.release_date)),
                                 ("counts", actual)):
                panel = ext.late_panel(ledger, dates)
                panels[venue, scope, unit] = panel
                metric = "count_excess" if unit == "counts" else "notional_excess_m"
                rows.append(ext.compare(panel[metric], dates.release_date, "central minus flanks", unit,
                                        venue=venue, scope=scope, metric=metric))
                if unit != "counts":
                    full = panel.left_mark_notional.gt(0) & panel.right_mark_notional.gt(0)
                    for tag, outcome in (("marked", panel.center_minus_flanks_bps),
                                         ("all windows marked", panel.center_minus_flanks_bps.where(full))):
                        rows.append(ext.compare(outcome, dates.release_date, tag, unit,
                                                venue=venue, scope=scope, metric="markout_bps"))
    for scope in ("all", "equity", "government_bond"):
        for unit, outcome in (("counts", "count_excess"), ("EUR equivalent", "notional_excess_m"),
                              ("native", "center_markout_bps"), ("native", "center_minus_flanks_bps")):
            a = panels["CME", scope, unit].set_index("event")
            b = panels["EUREX", scope, unit].set_index("event")
            rows.append(ext.compare(a[outcome]-b[outcome], a.release_date, "CME minus Eurex", unit,
                                    venue="paired", scope=scope, metric=outcome))
        shared_ids = set.intersection(*(set(dates.index) for dates, _ in controls.values()))
        for offset, (dates, tape) in controls.items():
            dates = eurex.loc[eurex.index.intersection(dates.index)]
            shifted_days = round(ext.OFFSET_FILES[offset][1] / 86400)
            for cohort, frame in (("offset-specific", dates),
                                  ("five-way common", dates.loc[dates.index.intersection(shared_ids)])):
                data = subset(tape, frame, scope)
                for unit, ledger in (("counts", data), ("native", data.loc[data.currency.eq("EUR")]),
                                     ("EUR equivalent", euro_convert(data, rates,
                                      frame.release_date + pd.Timedelta(days=shifted_days)))):
                    actual = panels["EUREX", scope, unit].loc[frame.index]
                    neutral = ext.late_panel(ledger, frame)
                    metrics = ("count_excess",) if unit == "counts" else ("notional_excess_m", "center_markout_bps")
                    for metric in metrics:
                        rows.append(ext.compare(actual[metric]-neutral[metric], frame.release_date,
                                                cohort, unit, venue="EUREX", scope=scope, metric=metric,
                                                offset=offset, actual_level=actual[metric].mean(),
                                                control_level=neutral[metric].mean()))
    save(pd.DataFrame(rows), "late_contrasts")


def finish_late_counts(profiles):
    count = next(iter(profiles.values())).shape[0]
    draws = RNG.integers(count, size=(2400, count))
    weights = np.zeros_like(draws, dtype=float)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1/count)
    plotted = []
    for metric in ("executions", "eur_millions"):
        for group in (EQUITY, BONDS, POOLED):
            values = profiles[group, metric]
            low, high = np.quantile(weights @ values, [.025, .975], axis=0)
            mean = values.mean(axis=0)
            plotted.append(pd.DataFrame({
                "group": group, "outcome": metric, "release_dates": count,
                "lower_ms": EDGES_MS[:-1], "upper_ms": EDGES_MS[1:],
                "mean_per_release": mean, "ci_low": low, "ci_high": high,
            }))
    frame = pd.concat(plotted, ignore_index=True)
    save(frame, "late_eurex_profiles")
    plot_late_counts(frame)


def plot_late_counts(frame):
    fig, axes = plt.subplots(1, 2, figsize=(9.25, 3.6), layout="constrained")
    centers = (EDGES_MS[1:] + EDGES_MS[:-1])/2
    for ax, metric, ylabel in zip(axes, ("executions", "eur_millions"),
                                  ("Executions per release", "EUR millions per release")):
        ax.axvspan(37, 47, color="#eee6d4", lw=0)
        ax.axvline(37.79, color="#777777", linestyle=":", lw=1)
        for group, color in zip((EQUITY, BONDS, POOLED), COLORS):
            rows = frame.loc[frame.group.eq(group) & frame.outcome.eq(metric)].sort_values("lower_ms")
            low, high, mean = rows.ci_low, rows.ci_high, rows.mean_per_release
            ax.fill_between(centers, low, high, alpha=.10, color=color)
            ax.plot(centers, mean, lw=1.35, label=group, color=color)
        ax.set(xlabel="Delay from scheduled release (ms)", ylabel=ylabel, xlim=(27, 57))
        ax.grid(axis="y", alpha=.22)
    finish(fig, "late_eurex")


def price_continuation_plot(predictions):
    """Plot observed CME returns and forecasts from the frozen pooled fit."""
    data = predictions.loc[predictions.venue.eq("CME") & predictions.scope.eq("both groups")
                           & predictions.early_end_us.eq(100)]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2), sharex=True, sharey=True,
                            layout="constrained")
    anchors = (("last pre-release", "Last pre-release anchor"),
               ("first early", "First post-release anchor"))
    groups = (("equity", "Equity-index futures"), ("government_bond", "Treasury futures"))
    for row, (anchor, anchor_label) in enumerate(anchors):
        for col, (group, group_label) in enumerate(groups):
            ax = axes[row, col]
            sample = data.loc[data.initial_price_anchor.eq(anchor) & data.product_group.eq(group)]
            train = sample.loc[sample.partition.eq("train")]
            test = sample.loc[sample.partition.eq("test")]
            ax.scatter(train.early_bps, train.later_bps, s=22, facecolors="none",
                       edgecolors="#545d67", linewidths=.7, alpha=.72, label="Training observations")
            ax.scatter(test.early_bps, test.later_bps, s=14, color=COLORS[0],
                       linewidths=0, alpha=.56, label="Held-out observations")
            support = sample.sort_values("early_bps").iloc[[0, -1]]
            ax.plot(support.early_bps, support.fitted_later_bps, color=COLORS[1], lw=1.8,
                    label="Frozen linear forecast")
            ax.plot(support.early_bps, support.benchmark_later_bps, color="#30353a", lw=1.25,
                    linestyle="--", label="Training group mean")
            ax.set_title(f"{group_label} · {anchor_label}", loc="left", fontsize=9.5)
            ax.grid(alpha=.22)
            ax.set_axisbelow(True)
    for ax in axes[-1]:
        ax.set_xlabel("Early signed log price change (bp)")
    fig.supylabel("Later signed log price change (bp)")
    finish(fig, "price_continuation")


def illustrate(events, trades, panel, rates, controls, common, price_predictions):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    signed_date_plot(events, trades)
    rank_plot(events, trades)
    surprise_plot(panel)
    price_continuation_plot(price_predictions)
    late_profiles(common, trades, rates, controls)

if __name__ == "__main__":
    # Redraw the release-date and rank figures from the manuscript analysis.
    results = ROOT / "revision/draft3/results"
    dates = pd.read_csv(results / "event_index.csv", parse_dates=["release_date"]).set_index("event_id")
    tape = pd.read_csv(results / "trade_ledger.csv.gz", parse_dates=["release_date"], low_memory=False)
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}):
        signed_date_plot(dates, tape)
        rank_plot(dates, tape)
