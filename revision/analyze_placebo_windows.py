"""Compare Eurex release and shifted 100 ms windows on matched announcements."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_release_surprise import TradeUnpickler, instrument_group
from reaction_data import BROAD_GROUPS, group_metrics
from release_surprise_settings import CAPTURE_NS, PMI
from run_revision_analysis import format_axis, save
from surprise_estimates import estimate, holm

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "inputs"
OUT = HERE / "placebo_windows"
NS = 1_000_000_000
OFFSET_FILES = {
    "-1 day": ("prev_1", -86400),
    "-1 minute": ("prev_0.0006944444444444445", -60),
    "Release": ("100ms", 0),
    "+1 minute": ("next_0.0006944444444444445", 60),
    "+1 day": ("next_1", 86400),
    "+7 days": ("next_7", 604800),
}
PAIR_METRICS = (
    "trade_count", "any_trade_pp", "eur_notional_m", "eur_notional_per_trade_m",
    "arrival_10us_pp", "arrival_200us_pp", "arrival_1_10ms_pp", "eur_notional_200us_m",
    "gross_markout_bps", "gross_markout_200us_bps", "gross_pnl_eur_k", "first_capped_us",
)
SURPRISE_METRICS = {
    "trade_count": "trades per announcement",
    "eur_notional_m": "EUR millions per announcement",
    "eur_notional_200us_m": "EUR millions per announcement",
    "arrival_10us_pp": "percentage points",
    "gross_markout_bps": "basis points",
    "gross_markout_200us_bps": "basis points",
}
COLORS = {
    "-1 day": "#6f93a6", "-1 minute": "#235c7a", "Release": "#ae4d2b",
    "+1 minute": "#416847", "+1 day": "#84783f", "+7 days": "#5f5682",
}


def read_extract(path, offset, anchors, product_sets, *, include_flow_fields=False, releases=None):
    with path.open("rb") as stream:
        records = TradeUnpickler(stream).load()
    windows, trades, seen = [], [], set()
    for record in records:
        if releases is not None and record.label not in releases:
            continue
        origin = int(record.timestamp)
        key = (record.label, origin - offset * NS)
        if key not in anchors or key in seen:
            raise ValueError(f"Unmatched or duplicate release in {path.name}: {key}")
        seen.add(key)
        event_id = anchors[key]
        product_pool = product_sets[key[1] >= pd.Timestamp("2021-01-01").value]
        expected_date = pd.Timestamp(origin, unit="ns").strftime("%Y%m%d")
        if str(record.ccyymmdd) != expected_date:
            raise ValueError(f"Date disagrees with origin in {path.name}: {key}")
        windows.append((event_id, origin, len(record.preactions), len(record.reactions),
                        isinstance(record.timestamp, float)))
        for side, subset in (("Before", record.preactions), ("After", record.reactions)):
            for trade in subset:
                # Subtract integers to preserve the native trade timestamp resolution.
                signed_delay = int(trade.t3a) - origin
                valid = (-CAPTURE_NS <= signed_delay < 0 if side == "Before"
                         else 0 < signed_delay <= CAPTURE_NS)
                if not valid:
                    raise ValueError(f"Unexpected delay in {path.name}/{key}/{side}: {signed_delay}")
                selected = trade.security_type == "FUT" and trade.product in product_pool
                exposure = trade.last_qty * trade.multiplier
                usable = np.isfinite(exposure) and exposure > 0 and (
                    trade.last_px is not None and np.isfinite(trade.last_px) and trade.last_px > 0
                )
                mark = (usable and trade.aggressor_side in (1, 2) and trade.markout_price is not None
                        and np.isfinite(trade.markout_price) and trade.markout_price > 0)
                notional = exposure * trade.last_px if usable else np.nan
                gross_pnl = ((trade.markout_price - trade.last_px) * exposure *
                             (1 if trade.aggressor_side == 1 else -1)) if mark else np.nan
                trades.append((event_id, side, abs(signed_delay), selected, trade.currency,
                               instrument_group(trade, "EUREX"), notional, notional if mark else np.nan, gross_pnl,
                               trade.aggressor_side, trade.product))
    windows = pd.DataFrame(windows, columns=["event_id", "origin_ns", "raw_before", "raw_after", "float_origin"])
    trades = pd.DataFrame(trades, columns=["event_id", "side", "delay_ns", "selected", "currency",
                                           "product_group", "notional", "mark_notional", "gross_pnl",
                                           "aggressor_side", "product"])
    if not include_flow_fields:
        trades = trades.drop(columns=["aggressor_side", "product"])
    return windows, trades


def align_windows(anchors, windows, known, offset):
    aligned = anchors.merge(windows, on="event_id", how="left", validate="one_to_one")
    origin = pd.to_datetime(aligned.origin_ns, utc=True)
    actual = pd.to_datetime(aligned.release_timestamp_ns, utc=True)
    zone = "Europe/Berlin"
    local = origin.dt.tz_convert(zone)
    local_actual = actual.dt.tz_convert(zone)
    # Check the scheduled wall-clock offset as well as the exact UTC alignment.
    aligned["available"] = origin.notna()
    aligned["weekday"] = local.dt.dayofweek.lt(5)
    aligned["local_clock_aligned"] = (
        local.dt.tz_localize(None) - local_actual.dt.tz_localize(None)
    ).eq(pd.Timedelta(seconds=offset))
    # The guard includes the 100 ms entry windows and the subsequent 10-second mark.
    times = known.index.to_numpy(dtype="int64")
    centers = aligned.origin_ns.fillna(0).astype("int64").to_numpy()
    guard = 10 * NS + CAPTURE_NS
    left = np.searchsorted(times, centers - guard)
    right = np.searchsorted(times, centers + guard, side="right")
    aligned["nearby_recorded_release"] = [
        " | ".join(sorted({label for labels in known.iloc[a:b] for label in labels}))
        for a, b in zip(left, right, strict=True)
    ]
    aligned["calendar_clean"] = (
        aligned.available & aligned.weekday & aligned.local_clock_aligned & aligned.nearby_recorded_release.eq("")
        if offset else aligned.available
    )
    aligned["raw_activity"] = aligned.raw_before.add(aligned.raw_after).gt(0)
    aligned["origin_berlin"] = local.astype("string")
    return aligned


def summarize_side(data, index):
    totals = group_metrics(data, index).set_index("event_id")
    local = data.loc[data.currency.eq("EUR")]
    eur = group_metrics(local, index).set_index("event_id")
    summary = pd.DataFrame({
        "trade_count": totals.trade_count,
        "eur_trades": eur.trade_count,
        "any_trade_pp": 100 * totals.trade_count.gt(0),
        "eur_notional_m": eur.notional / 1e6,
        "eur_notional_per_trade_m": eur.notional / 1e6 / eur.trade_count.where(eur.trade_count.gt(0)),
        "first_delay_us": totals.min_delay_us,
        "first_capped_us": totals.min_delay_us.fillna(100_000),
        "gross_markout_bps": eur.markout_bps,
        "gross_pnl_eur_k": eur.gross_pnl_complete / 1e3,
        "mark_rows": eur.mark_rows,
        "mark_notional_eur": eur.mark_notional,
    })
    for horizon in (10, 200):
        summary[f"arrival_{horizon}us_pp"] = 100 * totals.min_delay_us.le(horizon)
    outside_center = data.loc[data.delay_ns.gt(1_000_000) & data.delay_ns.le(10_000_000)]
    summary["arrival_1_10ms_pp"] = 100 * summary.index.isin(outside_center.event_id)
    late_bins = ((27, 37, -.5), (37, 47, 1.), (47, 57, -.5))
    summary["late_excess_trades"] = sum(
        weight * data.loc[data.delay_ns.gt(lo * 1_000_000) & data.delay_ns.le(hi * 1_000_000)]
        .groupby("event_id").size().reindex(index, fill_value=0)
        for lo, hi, weight in late_bins
    )
    early = group_metrics(local.loc[local.delay_ns.le(200_000)], index).set_index("event_id")
    summary["eur_notional_200us_m"] = early.notional / 1e6
    summary["gross_markout_200us_bps"] = early.markout_bps
    return summary.reset_index()


def window_panel(index, parsed):
    frames = []
    for label, (coverage, trades) in parsed.items():
        ids = pd.Index(coverage.loc[coverage.available & coverage.release.isin(PMI), "event_id"])
        selected = trades.loc[trades.selected & trades.event_id.isin(ids)]
        for scope in ("all", *BROAD_GROUPS):
            scope_data = selected if scope == "all" else selected.loc[selected.product_group.eq(scope)]
            for side in ("Before", "After"):
                frames.append(summarize_side(scope_data.loc[scope_data.side.eq(side)], ids)
                              .assign(offset=label, scope=scope, side=side))
    return pd.concat(frames, ignore_index=True).merge(index, on="event_id", validate="many_to_one")


def interval(values, dates, rng):
    clusters = pd.DataFrame({"date": dates, "value": values}).groupby("date").value.agg(["sum", "size"])
    if len(clusters) < 2:
        return np.nan, np.nan
    draws = rng.integers(len(clusters), size=(4000, len(clusters)))
    boot = clusters["sum"].to_numpy()[draws].sum(axis=1) / clusters["size"].to_numpy()[draws].sum(axis=1)
    return np.quantile(boot, [.025, .975])


def paired_results(panel, parsed, rng):
    paired, slopes = [], []
    contrasts = {
        "release post minus shifted post": ("After", "After"),
        "release pre minus shifted pre": ("Before", "Before"),
        "release pre minus shifted post": ("Before", "After"),
        "difference in pre/post change": ("Change", "Change"),
    }
    for scope, group in panel.groupby("scope", sort=False):
        indexed = group.set_index(["offset", "side", "event_id"]).sort_index()
        for offset, (coverage, _) in parsed.items():
            if offset == "Release":
                continue
            cohorts = {
                "calendar-clean weekdays": coverage.calendar_clean,
                "all aligned": coverage.available,
                "calendar-clean with raw activity": coverage.calendar_clean & coverage.raw_activity,
            }
            for cohort, criteria in cohorts.items():
                if scope != "all" and cohort != "calendar-clean weekdays":
                    continue
                ids = coverage.loc[criteria & coverage.release.isin(PMI), "event_id"]
                selections = {}
                for label in ("Release", offset):
                    for side in ("Before", "After"):
                        selections[label, side] = indexed.loc[(label, side), :].reindex(ids)
                    selections[label, "Change"] = (
                        selections[label, "After"][list(PAIR_METRICS)]
                        - selections[label, "Before"][list(PAIR_METRICS)]
                    )
                info = selections["Release", "After"][["venue", "release", "year", "release_date",
                                                        "merge_status", "abs_surprise_sd"]].assign(scope=scope)
                for contrast, (real_side, placebo_side) in contrasts.items():
                    actual, placebo = selections["Release", real_side], selections[offset, placebo_side]
                    for outcome in PAIR_METRICS:
                        pair = pd.concat([actual[outcome].rename("actual"), placebo[outcome].rename("placebo"),
                                          info.release_date], axis=1).dropna()
                        diff = pair.actual - pair.placebo
                        low, high = interval(diff.to_numpy(), pair.release_date.to_numpy(), rng)
                        paired.append(dict(scope=scope, cohort=cohort, offset=offset, contrast=contrast,
                                           outcome=outcome, eligible_events=len(ids), paired_events=len(pair),
                                           paired_dates=pair.release_date.nunique(), real_mean=pair.actual.mean(),
                                           placebo_mean=pair.placebo.mean(), mean_difference=diff.mean(),
                                           median_difference=diff.median(),
                                           share_positive_difference=diff.gt(0).mean(),
                                           ci_low=low, ci_high=high))
                        if (scope == "all" and cohort == "calendar-clean weekdays"
                                and outcome in SURPRISE_METRICS):
                            d = info.loc[info.merge_status.eq("matched")].copy()
                            d[outcome] = actual[outcome] - placebo[outcome]
                            slopes.append(dict(estimate(d, outcome, "OLS", "paired difference",
                                                        unit=SURPRISE_METRICS[outcome]),
                                               offset=offset, contrast=contrast, component="difference"))
                            if real_side != "Change" and contrast != "release pre minus shifted post":
                                # Level regressions share coverage with the paired difference.
                                d = d.loc[d[outcome].notna()].copy()
                                for level, frame in (("real", actual), ("shifted", placebo)):
                                    d[outcome] = frame[outcome]
                                    slopes.append(dict(estimate(d, outcome, "OLS", "matched levels",
                                                                unit=SURPRISE_METRICS[outcome]),
                                                       offset=offset, contrast=contrast, component=level))
    slopes = pd.DataFrame(slopes)
    slopes["holm_p"] = np.nan
    for _, family in slopes.loc[slopes.component.eq("difference")].groupby(["contrast", "outcome"]):
        slopes.loc[family.index, "holm_p"] = holm(family.copy()).holm_p
    return pd.DataFrame(paired), slopes


def shared_profiles(panel, parsed):
    cohorts = [set(coverage.loc[coverage.calendar_clean & coverage.release.isin(PMI), "event_id"])
               for offset, (coverage, _) in parsed.items() if offset != "Release"]
    common = panel.loc[panel.event_id.isin(set.intersection(*cohorts)) & panel.scope.eq("all")]
    outcomes = ["trade_count", "eur_notional_m", "gross_markout_bps"]
    levels = (common.groupby(["offset", "side"])[outcomes]
              .agg(["mean", "count"]).pipe(lambda d: d.set_axis(["_".join(c) for c in d], axis=1)).reset_index())
    curves = []
    for offset, group in common.loc[common.side.eq("After")].groupby("offset"):
        for horizon in np.unique(np.r_[np.geomspace(1, 100_000, 151), [10, 200, 1000, 10000]]):
            curves.append(dict(offset=offset, horizon_us=horizon, events=len(group),
                               arrival_pct=100 * group.first_delay_us.le(horizon).mean()))
    return levels, pd.DataFrame(curves)


def late_window_test(panel, parsed):
    rng = np.random.default_rng(20261127)
    rows = []
    after = panel.loc[panel.side.eq("After")]
    for offset, (coverage, _) in parsed.items():
        if offset == "Release":
            continue
        ids = coverage.loc[coverage.calendar_clean & coverage.release.isin(PMI), "event_id"]
        pair = after.loc[after.offset.isin(["Release", offset]) & after.event_id.isin(ids)]
        for scope, group in pair.groupby("scope"):
            wide = group.pivot(index=["event_id", "release_date"], columns="offset", values="late_excess_trades")
            diff = wide["Release"] - wide[offset]
            low, high = interval(diff.to_numpy(), diff.index.get_level_values("release_date"), rng)
            rows.append(dict(scope=scope, offset=offset, events=len(wide), release_excess=wide["Release"].mean(),
                             placebo_excess=wide[offset].mean(), mean_difference=diff.mean(), ci_low=low, ci_high=high))
    return pd.DataFrame(rows)


def pooled_trade_sizes(parsed):
    rows = []
    common_raw = set.intersection(*(set(c.loc[c.available, "event_id"]) for c, _ in parsed.values()))
    for label, (coverage, trades) in parsed.items():
        ism = set(coverage.loc[coverage.release.isin(PMI), "event_id"])
        for cohort, sample in (
            ("all releases, all available, all Eurex instruments", trades),
            ("all releases, matched anchors, all Eurex instruments", trades.loc[trades.event_id.isin(common_raw)]),
            ("ISM, matched anchors, top-15 futures", trades.loc[trades.selected & trades.event_id.isin(ism & common_raw)]),
        ):
            for side, group in sample.loc[sample.currency.eq("EUR")].groupby("side"):
                mark = group.loc[group.gross_pnl.notna()]
                rows.append(dict(offset=label, side=side, cohort=cohort, eur_trades=len(group),
                                 events_with_trade=group.event_id.nunique(), notional_rows=group.notional.count(),
                                 median_eur_notional_per_trade=group.notional.median(),
                                 mean_eur_notional_per_trade=group.notional.mean(), marked_trades=len(mark),
                                 mean_eur_gross_pnl_per_marked_trade=mark.gross_pnl.mean(),
                                 pooled_gross_markout_bps=1e4 * mark.gross_pnl.sum() / mark.mark_notional.sum()))
    return pd.DataFrame(rows)


def release_type_levels(parsed, index):
    """Describe each release type on the announcement cohort for each paired offset."""
    rows = []
    for offset, (coverage, _) in parsed.items():
        if offset == "Release":
            continue
        common = coverage.loc[coverage.calendar_clean, "event_id"]
        events = index.loc[index.event_id.isin(common), ["event_id", "release"]]
        for origin in ("Release", offset):
            trades = parsed[origin][1]
            filtered = trades.loc[trades.selected & trades.event_id.isin(common)]
            for side in ("Before", "After"):
                levels = summarize_side(filtered.loc[filtered.side.eq(side)], pd.Index(events.event_id)).merge(
                    events, on="event_id", validate="one_to_one"
                )
                for label, group in levels.groupby("release"):
                    rows.append(dict(comparison_offset=offset, origin=origin, side=side, release=label,
                                     events=len(group), mean_trades=group.trade_count.mean(),
                                     mean_eur_notional_m=group.eur_notional_m.mean(),
                                     events_with_markout=group.gross_markout_bps.count(),
                                     mean_gross_markout_bps=group.gross_markout_bps.mean()))
    return pd.DataFrame(rows)


def plot_comparisons(levels, curves):
    count = int(levels.trade_count_count.iloc[0])
    offsets = list(OFFSET_FILES)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.35), layout="constrained")
    for ax, (metric, ylabel) in zip(axes, (("trade_count_mean", "Trades per announcement"),
                                          ("eur_notional_m_mean", "EUR millions per announcement")), strict=True):
        for idx, side in enumerate(("Before", "After")):
            data = levels.loc[levels.side.eq(side)].set_index("offset").loc[offsets, metric]
            ax.scatter(np.arange(len(offsets)) + (idx - .5) * .28, data, s=45, zorder=3,
                       color=("#758d98", "#a8492d")[idx], label=side)
        ax.set_xticks(np.arange(len(offsets)), offsets, rotation=25, ha="right")
        ax.set(ylabel=ylabel, yscale="log")
        ax.legend(frameon=False)
        format_axis(ax)
    fig.suptitle(f"Trading around release and matched placebo times · {count} ISM releases")
    save(fig, OUT, "eurex_placebo_activity")

    fig, ax = plt.subplots(figsize=(8.9, 4.5), layout="constrained")
    for offset in offsets:
        d = curves.loc[curves.offset.eq(offset)]
        ax.step(d.horizon_us, d.arrival_pct, where="post", color=COLORS[offset],
                linewidth=2.7 if offset == "Release" else 1.15, label=offset)
    for h in (10, 200):
        ax.axvline(h, color="#65757a", linewidth=.7, linestyle=":")
    ax.set(xscale="log", xlim=(1, 100_000), ylim=(0, 101), xlabel="Recorded time after the window origin (µs)",
           ylabel="Announcements with an execution (%)",
           title=f"Eurex execution arrival after the release and placebo clocks · {count} ISM releases")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    format_axis(ax)
    save(fig, OUT, "eurex_placebo_arrivals")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    source_index = HERE / "results" / "event_index.csv"
    calendar = pd.read_csv(source_index, dtype={"release_timestamp_ns": "int64"}, parse_dates=["release_date"])
    known = calendar.groupby("release_timestamp_ns", sort=True).release.agg(lambda s: tuple(sorted(set(s))))
    index = calendar.loc[calendar.venue.eq("EUREX")].copy()
    anchors = index.set_index(["release", "release_timestamp_ns"]).event_id.to_dict()
    if len(anchors) != len(index):
        raise ValueError("Eurex release keys are not unique.")
    definition_file = INPUTS / "top15_definitions.json"
    definitions = json.loads(definition_file.read_text())
    product_sets = [set(definitions[p]["products"]) for p in ("eurex_before_2021", "eurex_from_2021")]
    parsed, source_files = {}, [source_index, definition_file]
    fields = ["event_id", "venue", "event", "release", "release_date", "year", "merge_status",
              "release_timestamp_ns", "abs_surprise_sd", "common_release"]
    for label, (suffix, offset) in OFFSET_FILES.items():
        directory = INPUTS if not offset else INPUTS / "placebo_eurex"
        path = directory / f"economic_event_reactions_{suffix}.pickle"
        windows, trades = read_extract(path, offset, anchors, product_sets)
        # Nullable integers keep missing controls from coercing nanosecond clocks to float.
        windows["origin_ns"] = windows.origin_ns.astype("Int64")
        coverage = align_windows(index[fields], windows, known, offset).assign(offset=label)
        parsed[label] = coverage, trades
        source_files.append(path)
    actual = parsed["Release"][0]
    if not actual.available.all():
        raise ValueError("Some original releases could not be located.")
    coverage = pd.concat([data for data, _ in parsed.values()], ignore_index=True)
    ism = coverage.loc[coverage.release.isin(PMI)]
    coverage_summary = (ism.groupby("offset", sort=False).agg(
        original_ism_events=("event_id", "size"), available=("available", "sum"), weekdays=("weekday", "sum"),
        calendar_clean=("calendar_clean", "sum"), available_with_raw_activity=("raw_activity", "sum"),
        float_origins=("float_origin", "sum")).reset_index())
    panel = window_panel(index[fields], parsed)
    paired, slopes = paired_results(panel, parsed, np.random.default_rng(20261126))
    levels, curves = shared_profiles(panel, parsed)
    exports = {
        "placebo_coverage": coverage_summary, "placebo_anchor_audit": coverage,
        "placebo_event_panel": panel, "placebo_matched_effects": paired,
        "placebo_surprise_estimates": slopes, "placebo_shared_cohort_levels": levels,
        "placebo_arrival_curves": curves, "placebo_pooled_trade_sizes": pooled_trade_sizes(parsed),
        "placebo_release_type_levels": release_type_levels(parsed, index),
        "placebo_late_window_tests": late_window_test(panel, parsed),
    }
    for name, table in exports.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    plot_comparisons(levels, curves)
    manifest = {
        "source_sha256": {str(path.relative_to(HERE.parent)): sha(path) for path in source_files},
        "analysis_sha256": sha(Path(__file__)),
        "release_series": list(PMI),
        "offset_seconds": {label: seconds for label, (_, seconds) in OFFSET_FILES.items()},
        "calendar_guard_seconds": 10.1,
        "calendar_timezone": "Europe/Berlin",
        "surprise_model": "OLS of the paired difference with release-series and year fixed effects",
        "capture_window_ns_per_side": CAPTURE_NS,
        "bootstrap_draws": 4000,
        "shared_ism_events": int(levels.trade_count_count.iloc[0]),
        "venues_with_shifted_data": ["EUREX"],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(coverage_summary.to_string(index=False))
    print(f"Shared calendar-clean cohort: {manifest['shared_ism_events']} ISM events.")


if __name__ == "__main__":
    main()
