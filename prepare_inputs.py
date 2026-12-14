"""Rank Eurex futures by training-window execution notional and filter both sides of each release."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import pickle
from shutil import copy2

import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUTPUT = ROOT / "workflow" / "Event_data"
FILE = "economic_event_reactions_100ms.pickle"
TOP_N = 15
PERIODS = ("eurex_before_2021", "eurex_from_2021")
HORIZON_NS = 100_000_000


class Trade:
    pass


class EventReactions:
    pass


class EventUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name in {"Trade", "EventReactions"}:
            return globals()[name]
        return super().find_class(module, name)


def event_name(event):
    return f"{event.label}_{event.ccyymmdd}"


def date_of(event):
    return datetime.strptime(str(event.ccyymmdd), "%Y%m%d").date().isoformat()


def period_of(event):
    return PERIODS[event.ccyymmdd >= 20210101]


def rank_products(events, rates, membership):
    ranking_data = []
    for event in events:
        if event_name(event) not in membership:
            continue
        date = date_of(event)
        for trade in event.reactions:
            delay = trade.t3a - event.timestamp
            if trade.security_type != "FUT" or not 0 < delay <= HORIZON_NS:
                continue
            rate = 1. if trade.currency == "EUR" else rates.at[date, trade.currency]
            notional = trade.last_px * trade.last_qty * trade.multiplier / rate
            if not pd.notna(notional) or notional <= 0:
                raise ValueError(f"Missing or invalid rate or notional at {date}/{trade.product}")
            ranking_data.append((trade.product, notional))
    values = pd.DataFrame(ranking_data, columns=["product", "notional_eur"])
    totals = (values.groupby("product", as_index=False)
              .agg(notional_eur=("notional_eur", "sum"), executions=("notional_eur", "size"))
              .sort_values(["notional_eur", "product"], ascending=[False, True]))
    totals.insert(0, "rank", range(1, len(totals) + 1))
    totals["selected"] = totals["rank"].le(TOP_N)
    if totals.selected.sum() != TOP_N:
        raise ValueError("The training period has fewer than 15 ranked futures")
    return totals


def filter_event(event, products):
    for name in ("preactions", "reactions"):
        current = getattr(event, name)
        setattr(event, name, [t for t in current if t.security_type == "FUT" and t.product in products])


def save_events(events, output):
    output.mkdir(parents=True, exist_ok=True)
    tmp = output / (FILE + ".tmp")
    with tmp.open("wb") as stream:
        pickle.dump(events, stream, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(output / FILE)


def source_events():
    with (INPUT / FILE).open("rb") as stream:
        return EventUnpickler(stream).load()


def prepare_break_input(rates):
    """Freeze a separate product universe before the structural-break holdout."""
    events = source_events()
    cutoff = 20230101
    members = {event_name(e) for e in events if e.ccyymmdd < cutoff
               and len(e.reactions) >= 100 and "ECB" not in e.label}
    ranks = rank_products(events, rates, members)
    ranks.to_csv(INPUT / "breaks_training_product_rankings.csv", index=False)
    products = set(ranks.loc[ranks.selected, "product"])
    for event in events:
        filter_event(event, products)
    directory = INPUT / "structural_break_inputs"
    save_events(events, directory)
    copy2(OUTPUT / "ism_reactions_CME.pickle", directory / "ism_reactions_CME.pickle")


def main(*, breaks_only=False):
    rates = pd.read_csv(INPUT / "ecb_reference_rates_2019_2025.csv").set_index("Date")
    source_hash = hashlib.sha256((INPUT / FILE).read_bytes()).hexdigest()
    for period in PERIODS:
        archive = json.loads((INPUT / "original_model" / period / "manifest.json").read_text())
        if source_hash != archive["input_sha256"]:
            raise ValueError(f"Source Eurex data differs from the archived {period} model")
    if breaks_only:
        prepare_break_input(rates)
        return
    events = source_events()
    definitions, ranks, previous = {}, [], {}
    for period in PERIODS:
        folder = INPUT / "original_model" / period
        manifest = json.loads((folder / "manifest.json").read_text())
        split = pd.read_csv(folder / "split_events.csv")
        dates = split.loc[split.partition.eq("train"), "date"]
        if dates.max() >= manifest["test_start"]:
            raise ValueError("Ranking dates overlap the model test period")
        train = set(split.loc[split.partition.eq("train"), "event"])
        table = rank_products(events, rates, train)
        definitions[period] = {"test_start": manifest["test_start"],
                               "products": table.loc[table.selected, "product"].tolist(),
                               "training_announcements_used_to_rank": len(train)}
        ranks.append(table.assign(period=period))
        previous.update(split.set_index("event").partition.to_dict())
    rows = []
    for event in events:
        period = period_of(event)
        want = set(definitions[period]["products"])
        originals = len(event.reactions)
        filter_event(event, want)
        name = event_name(event)
        rows.append({"event": name, "period": period, "original_model_partition": previous.get(name),
                     "original_reaction_records": originals, "retained_reactions": len(event.reactions),
                     "retained_preactions": len(event.preactions),
                     "meets_100_after_filter": len(event.reactions) >= 100})
    pd.concat(ranks, ignore_index=True).to_csv(INPUT / "eurex_notional_product_rankings.csv", index=False)
    audit = pd.DataFrame(rows)
    audit.to_csv(INPUT / "eurex_event_coverage.csv", index=False)
    (INPUT / "top15_definitions.json").write_text(json.dumps(definitions, indent=2) + "\n")
    save_events(events, OUTPUT)
    prepare_break_input(rates)
    print(json.dumps(definitions, indent=2))
    print(audit.dropna(subset=["original_model_partition"]).groupby(
        ["period", "original_model_partition", "meets_100_after_filter"]
    ).agg(events=("event", "size"), filtered_trades=("retained_reactions", "sum")).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--breaks-only", action="store_true")
    args = parser.parse_args()
    main(breaks_only=args.breaks_only)
