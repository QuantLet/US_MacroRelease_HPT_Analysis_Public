"""Audit the 10-microsecond ISM execution concentration on the recorded clock."""

from collections import Counter
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_placebo_windows import OFFSET_FILES, align_windows, read_extract
from release_surprise_settings import CAPTURE_NS, EUREX_PERIOD_START, PMI
from run_revision_analysis import format_axis

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "recorded_ism_arrivals"
INPUTS = ROOT.parent / "inputs"
START = pd.Timestamp(EUREX_PERIOD_START)
BEFORE = f"Before {START.year}"
FROM = f"From {START.year}"
WIDTH = 10_000
LOCAL = 100_000
VENUES = ("EUREX", "CME")


def load_actual():
    results = ROOT / "results"
    events = pd.read_csv(results / "event_index.csv", parse_dates=["release_date"])
    sample = events.loc[events.release.isin(PMI) & events.common_release.eq(True)].copy()
    if sample.duplicated(["venue", "release_date"]).any():
        raise ValueError("Expected one common ISM release per venue and date.")
    origins = sample.pivot(index="event", columns="venue", values="release_timestamp_ns")
    if origins.isna().any().any() or not origins.CME.eq(origins.EUREX).all():
        raise ValueError("Common ISM origins do not match.")
    ledger = pd.read_csv(results / "trade_ledger.csv.gz", usecols=["event_id", "delay_ns", "side", "product"])
    trades = ledger.loc[ledger.event_id.isin(sample.event_id)]
    if (not trades.side.isin([1, 2]).all() or trades.delay_ns.eq(0).any()
            or trades.delay_ns.abs().gt(CAPTURE_NS).any()):
        raise ValueError("Unexpected sides or delays in common-date ISM sample.")
    return events, sample, trades[["event_id", "delay_ns", "product"]]


def load_controls(events, sample, products):
    eurex = events.loc[events.venue.eq("EUREX")]
    anchors = eurex.set_index(["release", "release_timestamp_ns"]).event_id.to_dict()
    known = events.groupby("release_timestamp_ns", sort=True).release.agg(lambda values: tuple(set(values)))
    offsets = {}
    common = set(sample.loc[sample.venue.eq("EUREX") & sample.release_date.ge(START), "event_id"])
    for name, (suffix, seconds) in OFFSET_FILES.items():
        if not seconds:
            continue
        path = INPUTS / "placebo_eurex" / f"economic_event_reactions_{suffix}.pickle"
        windows, trades = read_extract(path, seconds, anchors, products)
        windows["origin_ns"] = windows.origin_ns.astype("Int64")
        coverage = align_windows(eurex, windows, known, seconds)
        common.intersection_update(coverage.loc[coverage.calendar_clean, "event_id"])
        selected = trades.loc[trades.selected, ["event_id", "delay_ns", "side"]].copy()
        selected.loc[selected.side.eq("Before"), "delay_ns"] *= -1
        offsets[name] = selected[["event_id", "delay_ns"]]
    if not common:
        raise ValueError(f"No common placebo dates from {START.date()} onward.")
    return common, {name: trades.loc[trades.event_id.isin(common)] for name, trades in offsets.items()}


def window(trades, left, right):
    return trades.loc[trades.delay_ns.gt(left) & trades.delay_ns.le(right)]


def rolling_maxima(trades, left, right):
    """Find exact maxima among 10-us windows fully contained in (left, right]."""
    data = window(trades, left, right).sort_values("delay_ns")
    delays = data.delay_ns.to_numpy(dtype="int64")
    ids = data.event_id.to_numpy()
    # Each occupied optimum can start 1 ns before its earliest execution or at the last legal start.
    starts = np.unique(np.clip(delays - 1, left, right - WIDTH))
    counts = Counter()
    lower = upper = 0
    maxima = {"trades": (left, 0, 0), "dates": (left, 0, 0)}
    for start in starts:
        while upper < len(delays) and delays[upper] <= start + WIDTH:
            counts[ids[upper]] += 1
            upper += 1
        while lower < upper and delays[lower] <= start:
            key = ids[lower]
            counts[key] -= 1
            if not counts[key]:
                del counts[key]
            lower += 1
        n_trades, n_dates = upper - lower, len(counts)
        for key, value, index in (("trades", n_trades, 1), ("dates", n_dates, 2)):
            if value > maxima[key][index]:
                maxima[key] = (start, n_trades, n_dates)
    return maxima


def audit(label, trades, n_dates, regions):
    rows = []
    for region, left, right, scan in regions:
        if scan:
            maxima = rolling_maxima(trades, left, right)
        else:
            selected = window(trades, left, right)
            maxima = {"fixed": (left, len(selected), selected.event_id.nunique())}
        for metric, (start, trades_count, dates_count) in maxima.items():
            rows.append(dict(sample=label, region=region, maximizing=metric, eligible_dates=n_dates,
                             start_us=start / 1000, end_us=(start + WIDTH) / 1000,
                             executions=trades_count, dates_with_execution=dates_count))
    return rows


def recurrence(sample, trades):
    front = window(trades, 0, WIDTH).groupby("event_id").size()
    before = window(trades, -WIDTH, 0).groupby("event_id").size()
    dates = sample[["event_id", "venue", "release_date", "release"]].assign(
        year=sample.release_date.dt.year,
        period=np.where(sample.release_date.ge(START), FROM, BEFORE),
        post_trades=sample.event_id.map(front).fillna(0).astype(int),
        pre_trades=sample.event_id.map(before).fillna(0).astype(int),
    )
    rows = []
    for group in ("period", "year", "release"):
        cohort = dates if group != "release" else dates.loc[dates.release_date.ge(START)]
        for (venue, label), data in cohort.groupby(["venue", group]):
            rows.append(dict(venue=venue, grouping=group, group=label, releases=len(data),
                             post_releases=data.post_trades.gt(0).sum(), pre_releases=data.pre_trades.gt(0).sum(),
                             post_trades=data.post_trades.sum(), pre_trades=data.pre_trades.sum()))
    return pd.DataFrame(rows)


def bin_profile(frame, n_dates, left=-LOCAL, right=LOCAL):
    frame = window(frame, left, right).copy()
    frame["bin_ns"] = (frame.delay_ns - 1) // WIDTH * WIDTH
    sizes = frame.groupby("bin_ns").event_id.nunique()
    return sizes.reindex(np.arange(left, right, WIDTH), fill_value=0) * 100 / n_dates


def draw(years, actual, common_actual, pooled, shared_count):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), layout="constrained")
    x = np.arange(-LOCAL, LOCAL, WIDTH) / 1000
    colors = {"EUREX": "#156c69", "CME": "#984b30"}
    ax = axes[0, 0]
    for venue in VENUES:
        series = years.loc[years.venue.eq(venue)]
        ax.plot(series.group.astype(int), 100 * series.post_releases / series.releases, marker="o",
                color=colors[venue], label="Eurex" if venue == "EUREX" else venue)
    ax.axvline(START.year - .5, color="#777777", linestyle="--", linewidth=.8)
    ax.set(title="A. First 10 µs by release year", ylabel="Dates with an execution (%)",
           xlabel="Release year", ylim=(0, 108), xticks=np.arange(2019, 2026))
    ax.legend(frameon=False, ncols=2, loc="lower right")
    for venue, ax, letter in zip(VENUES, (axes[0, 1], axes[1, 0]), ("B", "C"), strict=True):
        trades, n = actual[venue]
        y = bin_profile(trades, n)
        ax.bar(x, y, width=9, align="edge", color=[colors[venue] if t == 0 else "#a7b8c1" for t in x])
        ax.set(title=f"{letter}. {'Eurex' if venue == 'EUREX' else venue}, {n} releases from {START.year}",
               ylabel="Dates with an execution (%)", xlabel="10 µs bin start (µs)")
    ax = axes[1, 1]
    ax.bar(x + .6, bin_profile(common_actual, shared_count), width=4.4, align="edge",
           color=colors["EUREX"], label="Release")
    ax.bar(x + 5, bin_profile(pooled, shared_count), width=4.4, align="edge",
           color="#879ea9", label="Any of the five controls")
    ax.set(title=f"D. Matched Eurex placebo comparison, {shared_count} releases",
           ylabel="Dates with an execution (%)", xlabel="10 µs bin start (µs)")
    ax.legend(frameon=False, loc="upper right")
    for ax in axes.flat:
        format_axis(ax)
    for ax in (axes[0, 1], axes[1, 0], axes[1, 1]):
        ax.axvline(0, color="#555555", linewidth=.7)
        ax.set(xlim=(-100, 100), ylim=(0, 105), xticks=np.arange(-100, 101, 25))
    fig.savefig(OUT / "early_arrival_concentration.pdf")
    plt.close(fig)


def main():
    events, sample, ledger = load_actual()
    definitions = json.loads((INPUTS / "top15_definitions.json").read_text())
    products = [set(definitions[period]["products"]) for period in ("eurex_before_2021", "eurex_from_2021")]
    table = recurrence(sample, ledger)
    stable = recurrence(sample.loc[sample.venue.eq("EUREX")],
                        ledger.loc[ledger["product"].isin(set.intersection(*products))])
    stable = stable.loc[stable.grouping.eq("period")].assign(grouping="fixed_product_period")
    table = pd.concat([table, stable], ignore_index=True)
    common, controls = load_controls(events, sample, products)
    primary = sample.loc[sample.release_date.ge(START)]
    pooled = pd.concat(controls.values(), ignore_index=True)
    common_actual = ledger.loc[ledger.event_id.isin(common)]
    focal = ("first 10 us", 0, WIDTH, False)
    actual_regions = (
        focal,
        ("previous 10 us", -WIDTH, 0, False),
        ("next 10 us", WIDTH, 2 * WIDTH, False),
        ("earlier local", -LOCAL, 0, True),
        ("later local", WIDTH, LOCAL, True),
        ("earlier full capture", -CAPTURE_NS, 0, True),
        ("later full capture", WIDTH, CAPTURE_NS, True),
        ("full capture including focal", -CAPTURE_NS, CAPTURE_NS, True),
    )
    control_regions = (
        focal, ("local control", -LOCAL, LOCAL, True),
        ("full control capture", -CAPTURE_NS, CAPTURE_NS, True),
    )
    actual = {venue: (ledger.loc[ledger.event_id.isin(data.event_id)], len(data))
              for venue, data in primary.groupby("venue")}
    earlier = sample.loc[sample.release_date.lt(START)]
    rows = [dict(row, period=BEFORE) for venue, data in earlier.groupby("venue")
            for row in audit(venue, ledger.loc[ledger.event_id.isin(data.event_id)], len(data), actual_regions)]
    rows += [dict(row, period=FROM) for venue, (trades, dates) in actual.items()
             for row in audit(venue, trades, dates, actual_regions)]
    rows += [dict(row, period=FROM) for row in audit("EUREX matched release", common_actual, len(common), actual_regions)]
    for label, trades in [*controls.items(), ("all five Eurex controls", pooled)]:
        rows += [dict(row, period=FROM) for row in audit(label, trades, len(common), control_regions)]
    table.to_csv(OUT / "early_arrival_recurrence.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "early_arrival_scan.csv", index=False)
    draw(table.loc[table.grouping.eq("year")], actual, common_actual, pooled, len(common))


if __name__ == "__main__":
    main()
