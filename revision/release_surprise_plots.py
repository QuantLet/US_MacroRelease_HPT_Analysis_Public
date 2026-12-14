"""Publication figures from the release-surprise result tables.

Edit titles, shapes, colors, and axis formatting here. The plot-only command
reads the saved tables and can draw all figures with these presentation options.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from release_surprise_settings import (
    FAST_THRESHOLDS_US,
    GROUPS,
    TIMESTAMP_STRESS_US,
    TIMING_BANDS_US,
    VENUE_FILES,
    WINDOWS,
)

# Change these defaults to restyle the figures without rerunning the regressions.
FORMATS = ("png", "pdf")
DPI = 180
GROUP_COLORS = {"Small": "#276678", "Middle": "#757575", "Large": "#B54A32"}
VENUE_COLORS = {"EUREX": "#276678", "CME": "#B54A32"}
FIT_COLOR = "#25666C"
BIN_MEAN_COLOR = "#A34B28"
SURPRISE_AXIS_X_LABEL = "Absolute ISM surprise (within-series SDs)"
SURPRISE_AXIS_X_LIMITS = None  # Example: (0, 1.5). None uses the saved bin means.
GRID_ALPHA = .2
TITLE_SIZE = 15

# Each row holds the output stem, displayed title, and (width, height) in inches.
FIGURES = {
    "surprise_groups": (
        "ism_surprise_groups", "Trading around ISM announcements by surprise magnitude", (10, 7),
    ),
    "pre_post_profiles": (
        "ism_pre_post_profiles", "Cumulative trade activity around ISM releases", (10, 7),
    ),
    "adjusted_associations": (
        "ism_adjusted_associations", "Association with a one-SD increase in absolute ISM surprise", (10, 3.6),
    ),
    "fast_slow_arrivals": (
        "ism_fast_slow_arrivals", "First-trade timing by ISM surprise magnitude", (10.4, 6.8),
    ),
    "entry_window": (
        "ism_surprise_by_entry_window", "Surprise associations across nonoverlapping entry windows", (10.4, 4.5),
    ),
    "timestamp_stress": (
        "ism_surprise_timestamp_stress", "Sensitivity to shifting the release timestamp", (13, 3.8),
    ),
    "count_markout_vs_surprise": (
        "ism_trade_count_and_markout_vs_surprise", "Early trades and gross markouts by ISM surprise", (10, 6.6),
    ),
    "speed_gap_vs_surprise": (
        "ism_speed_and_markout_gap_vs_surprise", "Fast reactions and the early markout advantage by ISM surprise", (10, 6.8),
    ),
}


def new_figure(key, rows, columns, **subplot_options):
    _, title, size = FIGURES[key]
    fig, axes = plt.subplots(rows, columns, figsize=size, layout="constrained", **subplot_options)
    fig.suptitle(title, fontsize=TITLE_SIZE, fontweight="bold")
    return fig, axes


def save_figure(fig, output, key):
    stem, _, _ = FIGURES[key]
    for suffix in FORMATS:
        fig.savefig(output / f"{stem}.{suffix}", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_surprise_groups(output, groups):
    fig, axes = new_figure("surprise_groups", 2, 2)
    panels = [("post_count_10us", "Trades in first 10 µs"),
              ("post_count_200us", "Trades in first 200 µs"),
              ("markout_bps_200us", "Gross markout in first 200 µs (bp)"),
              ("pre_count_100000us", "Trades in preceding 100 ms")]
    for (outcome, title), ax in zip(panels, axes.flat):
        ax.set_title(title, loc="left", fontweight="bold")
        sub = groups.loc[groups.outcome.eq(outcome)].set_index(["venue", "surprise_group"])
        for ix, venue in enumerate(VENUE_FILES):
            for jx, label in enumerate(GROUPS):
                row = sub.loc[venue, label]
                x = ix + (jx - 1) * .22
                ax.vlines(x, row.ci_low, row.ci_high, color=GROUP_COLORS[label], linewidth=2)
                ax.scatter(x, row["mean"], color=GROUP_COLORS[label], s=40, label=label if ix == 0 else None)
        ax.axhline(0, color="#888888", linewidth=.6, zorder=0)
        ax.set(xlim=(-.4, 1.4), xticks=[0, 1], xticklabels=list(VENUE_FILES), ylabel="Mean per event")
        ax.grid(axis="y", alpha=GRID_ALPHA)
    axes[0, 0].legend(title="Absolute surprise", frameon=False, fontsize=9)
    save_figure(fig, output, "surprise_groups")


def plot_pre_post_profiles(output, profiles):
    fig, axes = new_figure("pre_post_profiles", 2, 2, sharex=True)
    for j, venue in enumerate(VENUE_FILES):
        for i, (period, title) in enumerate([("pre", "Before release"), ("post", "After release")]):
            ax = axes[i, j]
            for label in GROUPS:
                sub = profiles.loc[profiles.venue.eq(venue) & profiles.surprise_group.eq(label)].set_index("outcome")
                values = [sub.loc[f"{period}_count_{w}us", "mean"] for w in WINDOWS]
                ax.plot(WINDOWS, values, marker="o", ms=3.5, label=label, color=GROUP_COLORS[label])
            ax.set(xscale="log", title=f"{venue} · {title}", ylabel="Mean cumulative trade count")
            ax.grid(alpha=GRID_ALPHA)
            if i == 1:
                ax.set_xlabel("Distance from recorded release (µs)")
    axes[0, 0].legend(title="Absolute surprise", frameon=False)
    save_figure(fig, output, "pre_post_profiles")


def plot_adjusted_associations(output, regressions):
    main = regressions.loc[regressions.primary & regressions.status.eq("ok")]
    if not main.empty:
        fig, axes = new_figure("adjusted_associations", 1, 2)
        for ax, (outcome, title, xlabel) in zip(axes, [
            ("post_count_10us", "Trades in first 10 µs", "Change in expected count (%)"),
            ("markout_bps_200us", "Gross markout in first 200 µs", "Change in markout (bp)")
        ]):
            selected = main.loc[main.outcome.eq(outcome)].set_index("venue").reindex(list(VENUE_FILES))
            ax.errorbar(selected.effect, np.arange(len(selected)), fmt="o", color=FIT_COLOR,
                        xerr=np.vstack([selected.effect - selected.ci_low, selected.ci_high - selected.effect]),
                        capsize=4)
            ax.axvline(0, color="#888888", linewidth=.8)
            ax.set(title=title, xlabel=xlabel, yticks=range(len(selected)), yticklabels=selected.index,
                   ylim=(-.5, len(selected) - .5))
            ax.grid(axis="x", alpha=GRID_ALPHA)
        save_figure(fig, output, "adjusted_associations")


def plot_fast_slow_arrivals(output, groups, timing_stats):
    fig, axes = new_figure("fast_slow_arrivals", 2, 2)
    for j, venue in enumerate(VENUE_FILES):
        current = groups.loc[groups.venue.eq(venue)].set_index("surprise_group").loc[list(GROUPS)]
        ax = axes[0, j]
        bottom = np.zeros(len(current))
        for column, label, color in [
            ("fast_pct", "Arrival ≤10 µs", "#276678"), ("later_only_pct", "Arrival after 10 µs", "#C67D54"),
            ("no_trade_pct", "No arrival by 100 ms", "#D0D0D0")
        ]:
            ax.bar(GROUPS, current[column], bottom=bottom, color=color, label=label, width=.62)
            bottom += current[column].to_numpy()
        ax.set(title=f"{venue} · First-arrival group", ylim=(0, 100), ylabel="Announcements (%)")
        ax.grid(axis="y", alpha=GRID_ALPHA)
        ax = axes[1, j]
        for label in GROUPS:
            sub = timing_stats.loc[timing_stats.venue.eq(venue) & timing_stats.surprise_group.eq(label)]
            sub = sub.set_index("outcome").loc[[f"arrival_by_{cutoff}us_pct" for cutoff in FAST_THRESHOLDS_US]]
            ax.plot(FAST_THRESHOLDS_US, sub["mean"], color=GROUP_COLORS[label], marker="o", label=label)
        ax.set(xscale="log", xlabel="Time from recorded release (µs)", title=f"{venue} · Cumulative first arrivals",
               ylabel="Announcements with a trade (%)", ylim=(-2, 103))
        # The 9-µs sensitivity is retained in the tables; the two ticks would overlap here.
        ticks = [w for w in FAST_THRESHOLDS_US if w != 9]
        ax.set_xticks(ticks, labels=[str(w) for w in ticks])
        ax.grid(alpha=GRID_ALPHA)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    axes[1, 0].legend(loc="lower right", fontsize=8)
    save_figure(fig, output, "fast_slow_arrivals")


def plot_entry_windows(output, estimates):
    bands = TIMING_BANDS_US[:-1]
    labels = ["0–10 µs", "10–200 µs", "0.2–1 ms", "1–10 ms", "10–30 ms", "30–100 ms"]
    fig, axes = new_figure("entry_window", 1, 2, sharey=True)
    for ax, (prefix, title, unit) in zip(axes, [
        ("count", "Trade count", "Change in expected count (%)"),
        ("markout_bps", "Gross markout", "Change in gross markout (bp)"),
    ]):
        for offset, (venue, color) in zip((-.13, .13), VENUE_COLORS.items()):
            sub = estimates.loc[estimates.venue.eq(venue) & estimates["sample"].str.startswith("Disjoint")]
            sub = sub.set_index("outcome").loc[[f"{prefix}_{lo}_{hi}us" for lo, hi in bands]]
            ax.errorbar(sub.effect, np.arange(len(bands)) + offset, fmt="o", capsize=3, color=color,
                        xerr=np.vstack([sub.effect - sub.ci_low, sub.ci_high - sub.effect]), label=venue)
        ax.axvline(0, color="#999999", linewidth=.8)
        ax.set(title=title, xlabel=unit, yticks=range(len(labels)), yticklabels=labels)
        ax.grid(axis="x", alpha=GRID_ALPHA)
    axes[0].invert_yaxis()
    axes[0].legend(loc="best", fontsize=8)
    save_figure(fig, output, "entry_window")


def plot_timestamp_stress(output, estimates):
    fig, axes = new_figure("timestamp_stress", 1, 3)
    for ax, (field, title, unit) in zip(axes, [
        ("arrival_10us_pct", "Trade in first 10 µs", "Arrival probability change (pp)"),
        ("arrival_200us_pct", "Trade in first 200 µs", "Arrival probability change (pp)"),
        ("markout_bps_200us", "Gross markout in first 200 µs", "Change in gross markout (bp)"),
    ]):
        for venue, color in VENUE_COLORS.items():
            sub = estimates.loc[estimates.venue.eq(venue) & estimates["sample"].eq("Timestamp stress")]
            sub = sub.set_index("outcome").loc[[f"shift_{shift:+d}us_{field}"
                                               for shift in TIMESTAMP_STRESS_US]]
            ax.errorbar(np.arange(len(sub)), sub.effect, fmt="o-", color=color, label=venue,
                        yerr=np.vstack([sub.effect - sub.ci_low, sub.ci_high - sub.effect]), capsize=2.5)
        ax.axhline(0, color="#999999", linewidth=.8)
        ax.set(title=title, xticks=range(len(TIMESTAMP_STRESS_US)),
               xticklabels=[f"{v:+d}" if v else "0" for v in TIMESTAMP_STRESS_US],
               xlabel="Shift to recorded release time (µs)", ylabel=unit)
        ax.tick_params(axis="x", labelrotation=40)
        ax.grid(axis="y", alpha=GRID_ALPHA)
    axes[0].legend(frameon=False)
    save_figure(fig, output, "timestamp_stress")


def make_surprise_axis_figures(output, curves, bins):
    """Keep execution windows fixed and put standardized surprise on the x-axis."""
    fit_color = FIT_COLOR
    observed_color = BIN_MEAN_COLOR
    x_max = bins.mean_surprise_sd.max() + .12

    def setup(axes):
        for ax in axes[-1]:
            ax.set_xlabel(SURPRISE_AXIS_X_LABEL, fontsize=10)
        for ax in axes.flat:
            ax.set_xlim(SURPRISE_AXIS_X_LIMITS or (0, x_max))
            ax.grid(alpha=GRID_ALPHA)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)

    def plot_adjusted(ax, venue, outcome):
        model = curves.loc[curves.venue.eq(venue) & curves.outcome.eq(outcome)]
        observed = bins.loc[bins.venue.eq(venue) & bins.outcome.eq(outcome)]
        ax.fill_between(model.abs_surprise_sd, model.ci_low, model.ci_high,
                        color=fit_color, alpha=.16, linewidth=0, label="Pointwise 95% interval")
        ax.plot(model.abs_surprise_sd, model.adjusted_mean, color=fit_color,
                linewidth=2.2, label="Adjusted fitted mean")
        ax.scatter(observed.mean_surprise_sd, observed.observed_mean, facecolor="white",
                   edgecolor=observed_color, linewidth=1.5, s=40, zorder=3, label="Observed bin mean")
        ax.axhline(0, color="#777777", linewidth=.65, zorder=0)
        ax.text(.97, .07, f"n = {observed.n_events.sum()}", transform=ax.transAxes,
                ha="right", color="#555555", fontsize=9)

    fig, axes = new_figure("count_markout_vs_surprise", 2, 2, sharex=True, sharey="row")
    setup(axes)
    for col, venue in enumerate(VENUE_FILES):
        axes[0, col].set_title(venue, fontweight="bold")
        plot_adjusted(axes[0, col], venue, "post_count_10us")
        plot_adjusted(axes[1, col], venue, "markout_bps_200us")
    axes[0, 0].set_ylabel("Trades in first 10 µs per event")
    axes[1, 0].set_ylabel("Gross markout (bp)\nEntries in first 200 µs")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = (1, 0, 2)
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    save_figure(fig, output, "count_markout_vs_surprise")

    fig, axes = new_figure("speed_gap_vs_surprise", 2, 2, sharex=True, sharey="row")
    setup(axes)
    for col, venue in enumerate(VENUE_FILES):
        ax = axes[0, col]
        ax.set_title(venue, fontweight="bold")
        for outcome, label, color, marker in [
            ("arrival_by_10us_pct", "First trade within 10 µs", fit_color, "o"),
            ("later_only_pct", "First trade after 10 µs, by 100 ms", observed_color, "s"),
            ("no_trade_by_100ms_pct", "No trade by 100 ms", "#777777", "^"),
        ]:
            rows = bins.loc[bins.venue.eq(venue) & bins.outcome.eq(outcome)].sort_values("bin_start_sd")
            ax.plot(rows.mean_surprise_sd, rows.observed_mean, marker=marker, ms=4,
                    linewidth=1.3, color=color, label=label)
        ax.set(ylim=(-3, 104), yticks=[0, 25, 50, 75, 100])
        if col == 1:
            ax.legend(loc="center right", fontsize=8, framealpha=.92)
        plot_adjusted(axes[1, col], venue, "early_minus_later_bps_200us")
    axes[0, 0].set_ylabel("Share of announcements (%)")
    axes[1, 0].set_ylabel("Early minus later markout (bp)\nWithin the same announcement")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    save_figure(fig, output, "speed_gap_vs_surprise")



# Figure input table names match the CSV stems written by analyze_release_surprise.
FIGURE_INPUTS = (
    (plot_surprise_groups, ("surprise_group_summary",)),
    (plot_pre_post_profiles, ("timing_profiles",)),
    (plot_adjusted_associations, ("regressions",)),
    (plot_fast_slow_arrivals, ("fast_slow_by_surprise", "timing_group_summary")),
    (plot_entry_windows, ("timing_regressions",)),
    (plot_timestamp_stress, ("timing_regressions",)),
    (make_surprise_axis_figures, ("surprise_response_curves", "surprise_response_bins")),
)


def draw_figures(output, tables):
    """Draw all figures from the tables produced by the full analysis."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for plot, names in FIGURE_INPUTS:
        plot(output, *(tables[name] for name in names))


def redraw_saved_figures(results_dir, output):
    """Read saved summary CSVs only. Leave the input directory untouched."""
    names = {name for _, inputs in FIGURE_INPUTS for name in inputs}
    tables = {name: pd.read_csv(Path(results_dir) / f"{name}.csv") for name in sorted(names)}
    draw_figures(output, tables)
