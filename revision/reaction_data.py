"""Read the original event objects and construct auditable trade and window panels."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_release_surprise import (
    TradeUnpickler, instrument_group, load_releases, match_surprises, nfp_calendar,
)
from release_surprise_settings import CAPTURE_NS, SERIES, TREASURIES, VENUE_FILES


NATIVE = {"EUREX": "EUR", "CME": "USD"}
FLOOR_NS = {"EUREX": 907, "CME": 3700}
BROAD_GROUPS = ("equity", "government_bond")
WINDOWS = {
    "post_10us": (0, 10),
    "post_200us": (0, 200),
    "post_1ms": (0, 1000),
    "post_10ms": (0, 10_000),
    "post_100ms": (0, 100_000),
    "post_10_200us": (10, 200),
    "post_200us_1ms": (200, 1000),
    "post_1_10ms": (1000, 10_000),
    "post_10_100ms": (10_000, 100_000),
    "pre_100ms": (-100_000, 0),
    "pre_10ms": (-10_000, 0),
    "pre_10_50ms": (-50_000, -10_000),
    "pre_50_100ms": (-100_000, -50_000),
}
SHIFTS_US = (-1000, -100, -5, -1, 0, 1, 5, 100, 1000)


def load_reactions(event_dir, release_dir):
    events, rows, coverage = [], [], []
    for venue, (file, timestamp_field) in VENUE_FILES.items():
        with (Path(event_dir) / file).open("rb") as stream:
            records = TradeUnpickler(stream).load()
        for record in records:
            date = pd.to_datetime(str(record.ccyymmdd), format="%Y%m%d")
            timestamp = int(record.timestamp)
            if timestamp // 86_400_000_000_000 != date.value // 86_400_000_000_000:
                raise ValueError(f"Release date disagrees with timestamp: {venue}/{date}")
            event = f"{record.label}_{record.ccyymmdd}"
            event_id = len(events)
            events.append({
                "event_id": event_id, "venue": venue, "event": event,
                "release": record.label, "release_date": date, "release_timestamp_ns": timestamp,
                "raw_preaction_records": len(record.preactions),
                "raw_reaction_records": len(record.reactions),
            })
            for collection in ("preactions", "reactions"):
                seen = set()
                for position, trade in enumerate(getattr(record, collection)):
                    fields = vars(trade)
                    fingerprint = tuple(sorted(fields.items()))
                    observed = int(getattr(trade, timestamp_field))
                    row = {
                        "event_id": event_id, "venue": venue, "collection": collection,
                        "position": position, "timestamp_ns": observed, "delay_ns": observed - timestamp,
                        "identical_fields_after_first": fingerprint in seen,
                        "product_group": instrument_group(trade, venue),
                    }
                    seen.add(fingerprint)
                    for field, value in fields.items():
                        coverage.append((venue, collection, field, value is not None))
                    if venue == "EUREX":
                        row.update(product=trade.product, currency=trade.currency,
                                   instrument_type=trade.security_type, contract_id=trade.security_id,
                                   side=trade.aggressor_side, entry_price=trade.last_px,
                                   mark_price=trade.markout_price, quantity=trade.last_qty,
                                   multiplier=trade.multiplier, quote_factor=1.,
                                   alternate_minus_selected_ns=int(trade.priority) - observed,
                                   participant_known=pd.NA,
                                   average_price=trade.average_price)
                    else:
                        row.update(product=trade.MarketSegmentID, currency="USD",
                                   instrument_type="FUT", contract_id=trade.SecurityID,
                                   side=trade.Side, entry_price=trade.AvgPrice,
                                   mark_price=trade.MarkoutPrice, quantity=trade.Qty,
                                   multiplier=trade.Multiplier,
                                   quote_factor=.01 if trade.MarketSegmentID in TREASURIES else 1.,
                                   alternate_minus_selected_ns=int(trade.t3a) - observed,
                                   participant_known=trade.Participant not in (None, "UNKNOWN"),
                                   average_price=trade.AvgPrice)
                    rows.append(row)

    events = pd.DataFrame(events)
    trades = pd.DataFrame(rows)
    if events.duplicated(["venue", "event"]).any():
        raise ValueError("Duplicate event key")
    exposure = trades.quantity * trades.multiplier * trades.quote_factor
    usable = (np.isfinite(exposure) & exposure.gt(0)
              & np.isfinite(trades.entry_price) & trades.entry_price.gt(0))
    marks = (usable & trades.side.isin([1, 2])
             & np.isfinite(trades.mark_price) & trades.mark_price.gt(0))
    trades["notional"] = (exposure * trades.entry_price).where(usable)
    trades["mark_notional"] = trades.notional.where(marks)
    trades["gross_pnl"] = (
        (trades.mark_price - trades.entry_price) * exposure * trades.side.map({1: 1, 2: -1})
    ).where(marks)

    releases, calendar = load_releases(release_dir), nfp_calendar()
    supported = events.release.isin(SERIES)
    matched, scales, limits = match_surprises(events.loc[supported], releases, calendar)
    events = pd.concat([matched, events.loc[~supported].assign(merge_status="no_consensus_series")],
                       ignore_index=True).sort_values("event_id")
    events["year"] = events.release_date.dt.year
    trades = trades.merge(events[["event_id", "event", "release_date", "release", "merge_status"]],
                          on="event_id", validate="many_to_one")
    field_coverage = (pd.DataFrame(coverage, columns=["venue", "collection", "field", "present"])
                      .groupby(["venue", "collection", "field"], as_index=False)
                      .agg(rows=("present", "size"), nonmissing=("present", "sum")))
    return events, trades, releases, scales.reset_index(), limits, field_coverage


def select_window(trades, lo_us, hi_us):
    delays = trades.delay_ns
    lo, hi = lo_us * 1000, hi_us * 1000
    if hi <= 0 and lo < 0:
        # The pre-release analysis defines pre as negative time and excludes time zero.
        return trades.loc[delays.ge(lo) & delays.lt(hi)]
    return trades.loc[delays.gt(lo) & delays.le(hi)]


def group_metrics(selected, index):
    grouped = selected.groupby("event_id")
    frame = grouped.agg(
        trade_count=("delay_ns", "size"),
        min_delay_us=("delay_ns", "min"),
        max_delay_us=("delay_ns", "max"),
        median_delay_us=("delay_ns", "median"),
        p90_delay_us=("delay_ns", lambda s: s.quantile(.90)),
        notional_rows=("notional", "count"), mark_rows=("gross_pnl", "count"),
        notional=("notional", "sum"), mark_notional=("mark_notional", "sum"),
        gross_pnl_observed=("gross_pnl", "sum"),
    ).reindex(index)
    for name in ("min_delay_us", "max_delay_us", "median_delay_us", "p90_delay_us"):
        frame[name] /= 1000
    for name in ("trade_count", "notional_rows", "mark_rows"):
        frame[name] = frame[name].fillna(0).astype(int)
    for name in ("notional", "mark_notional", "gross_pnl_observed"):
        frame[name] = frame[name].fillna(0)
    frame["notional"] = frame.notional.where(frame.notional_rows.eq(frame.trade_count))
    frame["gross_pnl_complete"] = frame.gross_pnl_observed.where(frame.mark_rows.eq(frame.trade_count))
    frame["markout_bps"] = 1e4 * frame.gross_pnl_observed / frame.mark_notional.where(frame.mark_notional.gt(0))
    frame["markout_bps_complete"] = frame.markout_bps.where(frame.mark_rows.eq(frame.trade_count))
    return frame.reset_index()


def aggregate_windows(events, trades):
    """All-instrument timing plus separately aggregated currency and product scopes."""
    frames = []
    for venue, venue_events in events.groupby("venue", sort=False):
        index = pd.Index(venue_events.event_id, name="event_id")
        subset = trades.loc[trades.venue.eq(venue)]
        for scope in ("all", *BROAD_GROUPS):
            records = subset if scope == "all" else subset.loc[subset.product_group.eq(scope)]
            currencies = sorted(set(records.currency) | {NATIVE[venue]})
            for name, (lo, hi) in WINDOWS.items():
                window = select_window(records, lo, hi)
                counts = group_metrics(window, index).drop(columns=[
                    "notional_rows", "mark_rows", "notional", "mark_notional",
                    "gross_pnl_observed", "gross_pnl_complete", "markout_bps", "markout_bps_complete",
                ])
                frames.append(counts.assign(scope=scope, window=name, currency="ALL"))
                for currency in currencies:
                    metrics = group_metrics(window.loc[window.currency.eq(currency)], index)
                    frames.append(metrics.assign(scope=scope, window=name, currency=currency))
    result = pd.concat(frames, ignore_index=True)
    return result.merge(events, on="event_id", validate="many_to_one")


def audit_reactions(events, trades):
    expected = events.raw_preaction_records.sum() + events.raw_reaction_records.sum()
    if len(trades) != expected:
        raise ValueError("Trade ledger and event totals disagree")
    data = trades.assign(
        below_floor=trades.delay_ns.gt(0) & trades.delay_ns.lt(trades.venue.map(FLOOR_NS)),
        zero_delay=trades.delay_ns.eq(0),
        outside_window=trades.delay_ns.abs().gt(CAPTURE_NS),
        wrong_side_of_release=np.where(trades.collection.eq("preactions"),
                                       trades.delay_ns.ge(0), trades.delay_ns.le(0)),
        alternate_timestamp_differs=trades.alternate_minus_selected_ns.ne(0),
        has_notional=trades.notional.notna(), has_mark=trades.gross_pnl.notna(),
    )
    clocks = (data.groupby(["venue", "release", "collection"], as_index=False)
              .agg(events_with_trades=("event_id", "nunique"), rows=("event_id", "size"),
                   min_delay_ns=("delay_ns", "min"), max_delay_ns=("delay_ns", "max"),
                   below_floor_rows=("below_floor", "sum"), zero_rows=("zero_delay", "sum"),
                   outside_rows=("outside_window", "sum"),
                   wrong_side_rows=("wrong_side_of_release", "sum"),
                   alternate_timestamp_differences=("alternate_timestamp_differs", "sum"),
                   min_alternate_delta_ns=("alternate_minus_selected_ns", "min"),
                   median_alternate_delta_ns=("alternate_minus_selected_ns", "median"),
                   max_alternate_delta_ns=("alternate_minus_selected_ns", "max"),
                   identical_field_rows=("identical_fields_after_first", "sum")))
    floor_events = (data.loc[data.below_floor]
                    .groupby(["venue", "event", "release_date", "product"], as_index=False)
                    .agg(rows=("delay_ns", "size"), min_delay_ns=("delay_ns", "min")))
    contracts = (data.groupby(["venue", "product_group", "product", "instrument_type", "currency",
                              "collection"], as_index=False)
                 .agg(rows=("event_id", "size"), events=("event_id", "nunique"),
                      contracts=("contract_id", "nunique"), notional_rows=("has_notional", "sum"),
                      valid_mark_rows=("has_mark", "sum"), min_multiplier=("multiplier", "min"),
                      max_multiplier=("multiplier", "max")))
    duplicates = trades.loc[trades.identical_fields_after_first, [
        "venue", "event", "collection", "position", "product", "contract_id", "delay_ns",
    ]]
    coverage = (events.groupby(["venue", "release", "merge_status"], as_index=False)
                .agg(events=("event_id", "size"), preactions=("raw_preaction_records", "sum"),
                     reactions=("raw_reaction_records", "sum")))
    currency = (data.groupby(["venue", "release", "collection", "currency"], as_index=False)
                .agg(rows=("event_id", "size"), notional_rows=("has_notional", "sum"),
                     valid_mark_rows=("has_mark", "sum"), notional=("notional", "sum")))
    return {"event_coverage": coverage, "timestamp_audit": clocks, "below_floor_events": floor_events,
            "contract_coverage": contracts, "currency_coverage": currency, "identical_field_rows": duplicates}


def timestamp_stress(events, trades, scope="all"):
    frames = []
    for venue, sample in events.groupby("venue"):
        index = pd.Index(sample.event_id, name="event_id")
        records = trades.loc[trades.venue.eq(venue)]
        if scope != "all":
            records = records.loc[records.product_group.eq(scope)]
        for shift in SHIFTS_US:
            low = shift * 1000
            horizon = records.loc[records.delay_ns.gt(low) & records.delay_ns.le(low + 200_000)]
            arrival = horizon.loc[horizon.delay_ns.le(low + 10_000)].groupby("event_id").size()
            metrics = group_metrics(horizon.loc[horizon.currency.eq(NATIVE[venue])], index)
            frames.append(metrics.assign(shift_us=shift, arrival_10us_pct=
                          100 * metrics.event_id.map(arrival).fillna(0).gt(0)))
    return pd.concat(frames, ignore_index=True).merge(events, on="event_id", validate="many_to_one")
