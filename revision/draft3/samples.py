"""Construct the fixed-universe four-release sample without changing archived inputs."""
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "revision"), str(ROOT / "workflow")]
from prepare_inputs import EventUnpickler, event_name, filter_event, rank_products
from reaction_data import load_reactions
from release_surprise_settings import CME_EQUITY, EUREX_EQUITY, EUREX_GOVT, SERIES, TREASURIES, VENUE_FILES

OUTPUT = Path(__file__).resolve().parent / "results"
RANKING_CUTOFF = 20200304
EXTRA_EUREX_EQUITY = {"FMWN", "FMWO"}
EQUITY = EUREX_EQUITY | EXTRA_EUREX_EQUITY


def raw_events(venue):
    from analyze_release_surprise import nfp_calendar

    filename = VENUE_FILES[venue][0]
    directory = ROOT / ("inputs" if venue == "EUREX" else "workflow/Event_data")
    payroll_days = set(nfp_calendar().official_release_date.dt.strftime("%Y%m%d").astype(int))
    # The 14:00 captures on the two emergency decision dates miss the statements
    # (10:00 on March 3, 17:00 on March 15). The other four anchors have no
    # scheduled rate decision. See the Federal Reserve calendar audit in the handoff.
    unmatched_policy_anchors = {20191004, 20200303, 20200315, 20200319, 20200323, 20200331}
    with (directory / filename).open("rb") as stream:
        return [
            event for event in EventUnpickler(stream).load()
            if event.label in SERIES
            and (event.label != "NFP" or event.ccyymmdd in payroll_days)
            and (event.label != "FOMC" or event.ccyymmdd not in unmatched_policy_anchors)
        ]


def rankings():
    source = raw_events("EUREX")
    rates = pd.read_csv(ROOT / "inputs/ecb_reference_rates_2019_2025.csv").set_index("Date")
    names = {event_name(event) for event in source if event.ccyymmdd < RANKING_CUTOFF}
    ranked = rank_products(source, rates, names)
    return ranked, rates, len(names)


def inputs():
    ranked, rates, n_rank = rankings()
    products = set(ranked.loc[ranked.selected, "product"])
    with TemporaryDirectory(prefix="draft3-input-") as directory:
        for venue in VENUE_FILES:
            records = raw_events(venue)
            if venue == "EUREX":
                for event in records:
                    filter_event(event, products)
            with (Path(directory) / VENUE_FILES[venue][0]).open("wb") as stream:
                pickle.dump(records, stream)
        events, trades, _, scales, _, _ = load_reactions(directory, ROOT / "revision/Release_surprise_data")

    trades.loc[trades.venue.eq("EUREX") & trades["product"].isin(EQUITY), "product_group"] = "equity"
    assert trades.loc[trades.venue.eq("CME"), "product"].isin(CME_EQUITY | TREASURIES).all()
    assert trades.delay_ns.abs().le(100_000_000).all()
    assert trades.side.isin([1, 2]).all()
    common = events.groupby("event", sort=False).venue.transform("nunique").eq(2)
    expected_times = {"ISM MANUFACTURING": "10:00:00", "ISM SERVICES": "10:00:00",
                      "NFP": "08:30:00", "FOMC": "14:00:00"}
    localized = pd.to_datetime(events.release_timestamp_ns, utc=True).dt.tz_convert("America/New_York")
    assert localized.dt.strftime("%H:%M:%S").eq(events.release.map(expected_times)).all()
    assert events.release_timestamp_ns.mod(1_000_000_000).eq(0).all()
    assert events.loc[common].groupby("event").release_timestamp_ns.nunique().eq(1).all()
    events = events.assign(common=common).set_index("event_id", drop=False)
    return events, trades, ranked, rates, n_rank
