"""Rebuild three proposed manuscript extensions on the frozen final futures sample."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze_placebo_windows import OFFSET_FILES, align_windows, interval, read_extract
from analyze_release_surprise import TradeUnpickler, trade_value
from reaction_data import BROAD_GROUPS, NATIVE, SHIFTS_US, group_metrics, select_window
from release_surprise_settings import EUREX_EQUITY, EUREX_GOVT, EUREX_PERIOD_START, TREASURIES, VENUE_FILES
from surprise_estimates import estimate, holm

ROOT = HERE.parents[1]
INPUTS = ROOT / "inputs"
RESULTS = HERE.parent / "results"
START = pd.Timestamp(EUREX_PERIOD_START)
VENUES = ("EUREX", "CME")
EXTRA_EQUITY = {"FBK2", "FMWN", "FMWO"}
FLOW_WINDOWS = {
    "Pre 10 us": (-10, 0),
    "0–10 us": (0, 10),
    "10–200 us": (10, 200),
    "200 us–1 ms": (200, 1000),
    "1–10 ms": (1000, 10_000),
    "0–200 us": (0, 200),
}
LATE_WINDOWS = {"left": (27_000, 37_000), "center": (37_000, 47_000), "right": (47_000, 57_000)}
FLOW_CONTROLS = "abs_surprise_sd + C(release) + C(year)"
RNG = np.random.default_rng(20261129)


def load_inputs():
    full = pd.read_csv(RESULTS / "event_index.csv", parse_dates=["release_date"])
    events = full.loc[full.common_release & full.release.str.startswith("ISM")
                      & full.merge_status.eq("matched")].set_index("event_id", drop=False)
    if events.duplicated(["venue", "release_date"]).any() or not events.groupby("event").venue.nunique().eq(2).all():
        raise ValueError("Expected one correctly matched ISM record per date and venue.")
    raw = pd.read_csv(RESULTS / "trade_ledger.csv.gz", usecols=[
        "event_id", "delay_ns", "side", "product", "product_group", "contract_id", "instrument_type",
        "currency", "entry_price", "quantity", "notional", "mark_notional", "gross_pnl",
    ])
    trades = raw.loc[raw.event_id.isin(events.index)].copy()
    specs = json.loads((INPUTS / "top15_definitions.json").read_text())
    definitions = [specs[label]["products"] for label in ("eurex_before_2021", "eurex_from_2021")]
    eurex = trades.loc[trades.event_id.isin(events.index[events.venue.eq("EUREX")])]
    later = eurex.event_id.map(events.release_date).ge(START)
    if not (eurex.instrument_type.eq("FUT").all()
            and eurex.loc[~later, "product"].isin(definitions[0]).all()
            and eurex.loc[later, "product"].isin(definitions[1]).all()):
        raise ValueError("Active ledger diverges from the frozen top-15 futures universe.")
    return full, events, trades, definitions


def load_placebos(full, events, definitions):
    eurex = full.loc[full.venue.eq("EUREX")]
    anchors = eurex.set_index(["release", "release_timestamp_ns"]).event_id.to_dict()
    known = full.groupby("release_timestamp_ns", sort=True).release.agg(lambda x: tuple(set(x)))
    outputs = {}
    for label, (suffix, seconds) in OFFSET_FILES.items():
        if not seconds:
            continue
        path = INPUTS / "placebo_eurex" / f"economic_event_reactions_{suffix}.pickle"
        windows, trades = read_extract(path, seconds, anchors, list(map(set, definitions)), include_flow_fields=True)
        windows["origin_ns"] = windows.origin_ns.astype("Int64")
        coverage = align_windows(eurex, windows, known, seconds).set_index("event_id")
        selected = trades.loc[trades.selected & trades.event_id.isin(events.index)].copy()
        selected.loc[selected.side.eq("Before"), "delay_ns"] *= -1
        selected["side"] = selected.pop("aggressor_side")
        outputs[label] = events.loc[events.index.intersection(coverage.index[coverage.calendar_clean])], selected, seconds
    return outputs


def native(venue, data):
    return data.loc[data.currency.eq(NATIVE[venue])]


def split(trades, events, group):
    return trades.loc[trades.event_id.isin(events.index) & trades.product_group.eq(group)]


def flow_panel(data, events, limits, shift=0):
    chosen = select_window(data, limits[0]+shift, limits[1]+shift)
    sign = chosen.side.map({1: 1, 2: -1})
    if sign.isna().any() or chosen.notional.isna().any() or chosen.notional.le(0).any():
        raise ValueError("Missing side or positive notional in the signed-flow sample.")
    segments = chosen.assign(net=chosen.notional * sign, sign=sign).groupby("event_id").agg(
        total=("notional", "sum"), net=("net", "sum"), count=("side", "size"), signed_count=("sign","sum"),
    ).reindex(events.index, fill_value=0)
    return events.assign(
        active=segments["count"].gt(0),
        imbalance_pp=100 * segments.net.div(segments.total.where(segments.total.gt(0))).fillna(0),
        count_imbalance_pp=100 * segments.signed_count.div(segments["count"].where(segments["count"].gt(0))).fillna(0),
        net_m=segments.net/1e6,
    )


def flow_fit(data, group, band, family, outcome="imbalance_pp", control=None, shift=0):
    active = int(data.active.sum())
    data = data.assign(scope=group)
    row = estimate(data, outcome, "OLS", family, term="signed_surprise_sd", controls=FLOW_CONTROLS,
                   unit="percentage points" if outcome.endswith("_pp") else "millions of native currency")
    return dict(row, family=family, window=band, shift_us=shift, control=control, active_dates=active)


def signed_flow(events, trades, controls):
    recent = events.loc[events.release_date.ge(START)]
    rows = []
    for venue, cohort in recent.groupby("venue"):
        for group in BROAD_GROUPS:
            selected = native(venue, split(trades, cohort, group))
            for label, limits in FLOW_WINDOWS.items():
                panel = flow_panel(selected, cohort, limits)
                main = group == "government_bond" and label == "0–10 us"
                rows.append(flow_fit(panel, group, label, "primary" if main else "secondary windows"))
                if main:
                    for result in ("count_imbalance_pp", "net_m"):
                        rows.append(flow_fit(panel, group, label, "alternative outcome", result))
                    rows.append(flow_fit(panel.loc[panel.active], group, label, "active dates only"))
                    for shift in SHIFTS_US:
                        if shift:
                            perturbed = flow_panel(selected, cohort, limits, shift)
                            rows.append(flow_fit(perturbed, group, label, "clock sensitivity", shift=shift))

    group = "government_bond"
    for label, (anchored, shifted, _) in controls.items():
        cohort = anchored.loc[anchored.release_date.ge(START)]
        source = native("EUREX", split(trades, cohort, group))
        neutral = native("EUREX", split(shifted, cohort, group))
        for band in ("0–10 us", "0–200 us", "1–10 ms"):
            actual = flow_panel(source, cohort, FLOW_WINDOWS[band])
            placebo = flow_panel(neutral, cohort, FLOW_WINDOWS[band])
            paired = actual.assign(imbalance_pp=actual.imbalance_pp - placebo.imbalance_pp)
            statement = flow_fit(paired, group, band, "release minus matched placebo", control=label)
            rows.append(dict(statement, active_placebo_dates=int(placebo.active.sum())))
    result = pd.DataFrame(rows)
    return pd.concat([holm(group.copy()) for _, group in result.groupby("family", sort=False)],
                     ignore_index=True).assign(period_start=START.date().isoformat())


def verify_primary_flow(events, trades):
    """Independently reconstruct the focal side/notional cells from event objects."""
    for venue, cohort in events.groupby("venue"):
        file, timestamp_field = VENUE_FILES[venue]
        path = INPUTS / file if venue == "EUREX" else ROOT / "workflow" / "Event_data" / file
        with path.open("rb") as stream:
            records = TradeUnpickler(stream).load()
        event_ids = cohort.set_index("event").event_id.to_dict()
        source = []
        for record in records:
            event_id = event_ids.get(f"{record.label}_{record.ccyymmdd}")
            if event_id is None:
                continue
            for trade in record.preactions + record.reactions:
                delay = int(getattr(trade, timestamp_field)) - int(record.timestamp)
                if not 0 < delay <= 10_000:
                    continue
                if venue == "EUREX":
                    if trade.product not in EUREX_GOVT or trade.security_type != "FUT" or trade.currency != "EUR":
                        continue
                    side = trade.aggressor_side
                else:
                    if trade.MarketSegmentID not in TREASURIES:
                        continue
                    side = trade.Side
                _, notional = trade_value(trade, venue)
                source.append((event_id, side, delay, notional))
        keys = ["event_id", "side", "delay_ns"]
        raw = pd.DataFrame(source, columns=[*keys, "notional"])
        ledger = select_window(native(venue, split(trades, cohort, "government_bond")), 0, 10)
        raw_cells = raw.groupby(keys).notional.agg(["size", "sum"])
        ledger_cells = ledger.groupby(keys).notional.agg(["size", "sum"])
        pd.testing.assert_frame_equal(raw_cells, ledger_cells, check_dtype=False, rtol=1e-12)


def direction_summary(matches, flat, eligible_dates):
    agreement = int(matches.sum())
    active = len(matches)
    low, high = proportion_confint(agreement, active, method="wilson") if active else (np.nan, np.nan)
    return dict(eligible_dates=eligible_dates, active_dates=active, matching_direction=agreement,
                flat_imbalance_dates=int(flat.sum()), share=agreement/active if active else np.nan,
                ci_low=low, ci_high=high)


def direction_agreement(events, trades):
    panels = {}
    rows = []
    for venue, cohort in events.groupby("venue"):
        panel = flow_panel(native(venue, split(trades, cohort, "government_bond")), cohort, FLOW_WINDOWS["0–10 us"])
        panels[venue] = panel.set_index("event")
        for label, mask in {
            "all nonzero surprises": panel.signed_surprise_sd.ne(0),
            "above consensus": panel.signed_surprise_sd.gt(0),
            "below consensus": panel.signed_surprise_sd.lt(0),
        }.items():
            sample = panel.loc[mask & panel.active]
            matching = sample.imbalance_pp * sample.signed_surprise_sd < 0
            summary = direction_summary(matching, sample.imbalance_pp.eq(0), int(mask.sum()))
            rows.append(dict(venue=venue, surprise=label, **summary))
    cm, eu = panels["CME"].align(panels["EUREX"], join="inner", axis=0)
    pair = cm.signed_surprise_sd.ne(0) & cm.active & eu.active
    matching = (cm.imbalance_pp * cm.signed_surprise_sd < 0) & (eu.imbalance_pp * eu.signed_surprise_sd < 0)
    flat = cm.imbalance_pp.eq(0) | eu.imbalance_pp.eq(0)
    summary = direction_summary(matching.loc[pair], flat.loc[pair], int(cm.signed_surprise_sd.ne(0).sum()))
    rows.append(dict(venue="both venues", surprise="all nonzero surprises", **summary))
    return pd.DataFrame(rows)


def late_panel(data, events):
    out = events.copy()
    for key, limits in LATE_WINDOWS.items():
        metrics = group_metrics(select_window(data, *limits), events.index).set_index("event_id")
        for col in ("notional", "mark_notional", "gross_pnl_observed", "markout_bps", "trade_count"):
            out[f"{key}_{col}"] = metrics[col]
    out["notional_excess_m"] = (out.center_notional - (out.left_notional + out.right_notional)/2)/1e6
    out["count_excess"] = out.center_trade_count - (out.left_trade_count + out.right_trade_count)/2
    denominator = out.left_mark_notional + out.right_mark_notional
    out["flanks_markout_bps"] = (out.left_gross_pnl_observed + out.right_gross_pnl_observed)*1e4/denominator.where(denominator.gt(0))
    out["center_minus_flanks_bps"] = out.center_markout_bps - out.flanks_markout_bps
    return out


def compare(values, dates, label, unit, **fields):
    ok = values.notna()
    n = int(ok.sum())
    ci = interval(values.loc[ok].to_numpy(), dates.loc[ok], RNG) if n >= 10 else (np.nan, np.nan)
    return dict(comparison=label, unit=unit, total_dates=len(values), dates_used=n,
                estimate=values.loc[ok].mean(), ci_low=ci[0], ci_high=ci[1], **fields)


def broad_eurex_currency(data, dates, fx):
    data = data.loc[data.product_group.eq("equity") | data["product"].isin(EXTRA_EQUITY)].copy()
    data_dates = dates.reindex(data.event_id).to_numpy()
    matched_fx = fx.reindex(pd.DatetimeIndex(data_dates), method="ffill")
    base_per_eur = np.ones(len(data))
    for name in data.currency.unique():
        if name != "EUR":
            mask = data.currency.eq(name)
            base_per_eur[mask] = matched_fx[name].to_numpy()[mask]
    if not (np.isfinite(base_per_eur).all() and (base_per_eur > 0).all()):
        raise ValueError("Invalid currency conversion in the broad equity sensitivity.")
    for value in ("notional", "mark_notional", "gross_pnl"):
        data[value] = data[value]/base_per_eur
    return data


def late_economics(events, trades, controls):
    panels = {}
    rows = []
    for venue, subset in events.groupby("venue"):
        panels[venue] = panel = late_panel(native(venue, split(trades, subset, "equity")), subset)
        unit = f"{NATIVE[venue]} millions per release"
        rows.extend([
            compare(panel.notional_excess_m, panel.release_date, "center minus mean adjacent notional", unit,
                    venue=venue, case="main", actual_level=panel.center_notional.mean()/1e6,
                    comparison_level=(panel.left_notional+panel.right_notional).mean()/2e6),
            compare(panel.center_minus_flanks_bps, panel.release_date, "center minus pooled flanks markout", "bps",
                    venue=venue, case="main",
                    actual_level=panel.loc[panel.center_minus_flanks_bps.notna(),"center_markout_bps"].mean(),
                    comparison_level=panel.loc[panel.center_minus_flanks_bps.notna(),"flanks_markout_bps"].mean()),
        ])
        complete = panel.left_mark_notional.gt(0) & panel.right_mark_notional.gt(0)
        rows.append(compare(panel.center_minus_flanks_bps.where(complete), panel.release_date,
                            "center minus pooled flanks markout", "bps", venue=venue, case="all three windows marked"))
    eu = panels["EUREX"].set_index("event")
    cm = panels["CME"].set_index("event").reindex(eu.index)
    for outcome, label in (("center_markout_bps", "CME minus Eurex central markout"),
                           ("center_minus_flanks_bps", "CME minus Eurex local markout difference")):
        rows.append(compare(cm[outcome]-eu[outcome], eu.release_date, label, "bps",
                            venue="paired venues", case="same release dates",
                            actual_level=cm[outcome].where(eu[outcome].notna()).mean(),
                            comparison_level=eu[outcome].where(cm[outcome].notna()).mean()))

    fx = pd.read_csv(INPUTS / "ecb_reference_rates_2019_2025.csv", parse_dates=["Date"]).set_index("Date").sort_index()
    subset = events.loc[events.venue.eq("EUREX")]
    broad = late_panel(broad_eurex_currency(trades.loc[trades.event_id.isin(subset.index)],
                                          subset.release_date, fx), subset)
    rows.extend([
        compare(broad.notional_excess_m, broad.release_date, "center minus mean adjacent notional",
                "EUR millions per release", venue="EUREX", case="all 8 equity-index roots, EUR equivalent",
                actual_level=broad.center_notional.mean()/1e6,
                comparison_level=(broad.left_notional+broad.right_notional).mean()/2e6),
        compare(broad.center_minus_flanks_bps, broad.release_date, "center minus pooled flanks markout", "bps",
                venue="EUREX", case="all 8 equity-index roots, EUR equivalent"),
        compare(broad.count_excess, broad.release_date, "center minus mean adjacent trade count",
                "trades per release", venue="EUREX", case="all 8 equity-index roots, all currencies"),
    ])
    for label, (cohort, shifted, seconds) in controls.items():
        source = panels["EUREX"].loc[cohort.index]
        neutral = late_panel(native("EUREX", split(shifted, cohort, "equity")), cohort)
        rows.extend([
            compare(source.notional_excess_m - neutral.notional_excess_m, cohort.release_date,
                    "release minus placebo notional excess", "EUR millions per release", venue="EUREX",
                    case="main", control=label, actual_level=source.notional_excess_m.mean(),
                    comparison_level=neutral.notional_excess_m.mean()),
            compare(source.center_markout_bps - neutral.center_markout_bps, cohort.release_date,
                    "release minus placebo central markout", "bps", venue="EUREX",
                    case="coverage diagnostic", control=label),
        ])
        converted = broad_eurex_currency(shifted.loc[shifted.event_id.isin(cohort.index)],
                                          cohort.release_date + pd.Timedelta(days=int(seconds/86400)), fx)
        neutral_broad = late_panel(converted, cohort)
        rows.append(compare(broad.loc[cohort.index, "notional_excess_m"] - neutral_broad.notional_excess_m,
                            cohort.release_date, "release minus placebo notional excess",
                            "EUR millions per release", venue="EUREX",
                            case="all 8 equity-index roots, EUR equivalent", control=label))
    return pd.DataFrame(rows)


def trade_price_tape(events, trades):
    usable = trades.loc[trades.product_group.isin(BROAD_GROUPS) & trades.contract_id.notna()
                        & trades.entry_price.gt(0) & trades.quantity.gt(0)
                        & trades.entry_price.lt(np.inf) & trades.quantity.lt(np.inf)].copy()
    usable["weight_price"] = usable.entry_price * usable.quantity
    keys = ["event_id", "product_group", "product", "contract_id", "delay_ns"]
    tape = usable.groupby(keys, sort=True).agg(
        weight_price=("weight_price", "sum"), quantity=("quantity", "sum"),
    ).reset_index()
    tape["price"] = tape.weight_price/tape.quantity
    tape = tape.drop(columns=["weight_price", "quantity"])
    return tape.merge(events[["venue", "release_date", "year", "release", "signed_surprise_sd", "abs_surprise_sd"]],
                      left_on="event_id", right_index=True, validate="many_to_one")


def price_endpoints(tape, early_us):
    keys = ["event_id", "product_group", "product", "contract_id"]
    t = tape.sort_values("delay_ns")
    before = select_window(t, -100_000, 0).groupby(keys).price.last().rename("pre")
    early = select_window(t, 0, early_us).groupby(keys).price.agg(
        early_first="first", early_last="last", early_timestamps="size",
    )
    late = select_window(t, early_us, 100_000).groupby(keys).price.agg(
        late_first="first", late_last="last", late_timestamps="size",
    )
    return pd.concat([before, early, late], axis=1).reset_index()


def training_price_calibration(tape, events):
    result = []
    for horizon in (10_000, 100_000):
        end = price_endpoints(tape.loc[tape.product_group.eq("government_bond")], horizon)
        anchors = {
            "last pre-release execution": end.loc[end.pre.notna() & end.early_last.notna()].assign(first=lambda x: x.pre),
            "first post-release execution": end.loc[end.early_timestamps.ge(2)].assign(first=lambda x: x.early_first),
        }
        for name, panel in anchors.items():
            returns = 1e4 * np.log(panel.early_last/panel["first"])
            means = returns.groupby(panel.event_id).mean()
            for venue, subset in events.loc[events.release_date.lt(START)].groupby("venue"):
                data = subset.assign(price_bps=means.reindex(subset.index), scope="government_bond")
                row = estimate(data, "price_bps", "OLS", f"historical traded-price sign before {START.year}",
                               term="signed_surprise_sd", controls=FLOW_CONTROLS, unit="bps")
                result.append(dict(row, traded_price_start=name, horizon_us=horizon))
    return pd.DataFrame(result)


def date_weights(data):
    return 1/data.groupby("release_date").release_date.transform("size")


def price_prediction(data, venue, scope, anchor, early_us, *, predictions=None):
    train = data.loc[data.release_date.lt(START)].copy()
    test = data.loc[data.release_date.ge(START)].copy()
    train_dates, test_dates = train.release_date.nunique(), test.release_date.nunique()
    row = dict(venue=venue, scope=scope, early_end_us=early_us, initial_price_anchor=anchor,
               holdout_start=START.date().isoformat(),
               train_dates=train_dates, test_dates=test_dates, train_contract_rows=len(train),
               test_contract_rows=len(test), train_zero_initial=int(train.early_bps.eq(0).sum()),
               test_zero_initial=int(test.early_bps.eq(0).sum()))
    if train_dates < 15 or test_dates < 15 or min(train.early_bps.nunique(), test.early_bps.nunique()) < 2:
        return dict(row, status="insufficient distinct release dates or price variation")
    formula = "later_bps ~ early_bps + C(product_group)" if scope == "both groups" else "later_bps ~ early_bps"
    baseline_formula = "later_bps ~ C(product_group)" if scope == "both groups" else "later_bps ~ 1"
    if not set(test.product_group).issubset(train.product_group):
        return dict(row, status="holdout contains group not observed in training")
    fitted = smf.wls(formula, train, weights=date_weights(train)).fit()
    reference = smf.wls(baseline_formula, train, weights=date_weights(train)).fit()
    test_forecast = fitted.predict(test)
    test_reference = reference.predict(test)
    test["model_loss"] = (test.later_bps - test_forecast)**2
    test["base_loss"] = (test.later_bps - test_reference)**2
    date_losses = test.groupby("release_date")[["model_loss","base_loss"]].mean()
    mean_model = date_losses.model_loss.mean()
    mean_base = date_losses.base_loss.mean()
    draws = RNG.integers(test_dates, size=(4000, test_dates))
    b = date_losses.base_loss.to_numpy()[draws].mean(axis=1)
    m = date_losses.model_loss.to_numpy()[draws].mean(axis=1)
    bounds = np.quantile(1 - m[b>0]/b[b>0], [.025,.975])
    fit_test = smf.wls(formula, test, weights=date_weights(test)).fit(
        cov_type="cluster", cov_kwds={"groups": test.release_date}, use_t=True,
    )
    clustered_train = fitted.get_robustcov_results(
        cov_type="cluster", groups=train.release_date, use_t=True,
    )
    train_low, train_high = clustered_train.conf_int()[fitted.params.index.get_loc("early_bps")]
    if predictions is not None:
        for partition, data, forecast, benchmark in (
            ("train", train, fitted.fittedvalues, reference.fittedvalues),
            ("test", test, test_forecast, test_reference),
        ):
            columns = ["event_id", "release_date", "product_group", "product", "contract_id",
                       "early_bps", "later_bps"]
            predictions.append(data[columns].assign(
                venue=venue, scope=scope, initial_price_anchor=anchor, early_end_us=early_us,
                partition=partition, fitted_later_bps=forecast, benchmark_later_bps=benchmark,
                date_weight=date_weights(data),
            ))
    return dict(row, status="ok", train_slope=fitted.params.early_bps,
                train_slope_ci_low=train_low, train_slope_ci_high=train_high,
                holdout_association=fit_test.params.early_bps,
                holdout_slope_ci_low=fit_test.conf_int().loc["early_bps",0],
                holdout_slope_ci_high=fit_test.conf_int().loc["early_bps",1],
                model_rmse_bp=np.sqrt(mean_model), baseline_rmse_bp=np.sqrt(mean_base),
                oos_r2_pct=100*(1-mean_model/mean_base),
                oos_r2_ci_low_pct=100*bounds[0], oos_r2_ci_high_pct=100*bounds[1])


def price_continuation(events, trades):
    tape = trade_price_tape(events, trades)
    calibration = training_price_calibration(tape, events)
    rows = []
    for early_us in (200, 1000):
        end = price_endpoints(tape, early_us)
        usable = end.loc[end.late_timestamps.ge(2) & end.early_timestamps.ge(1)].copy()
        usable = usable.merge(events[["venue", "release_date"]], left_on="event_id",
                              right_index=True, validate="many_to_one")
        usable["later_bps"] = 1e4*np.log(usable.late_last/usable.late_first)
        anchors = {
            "last pre-release execution": usable.loc[usable.pre.notna()].assign(
                early_bps=lambda x: 1e4*np.log(x.early_last/x.pre)),
            "first execution in early window": usable.loc[usable.early_timestamps.ge(2)].assign(
                early_bps=lambda x: 1e4*np.log(x.early_last/x.early_first)),
        }
        for anchor, selected in anchors.items():
            for venue in VENUES:
                venue_data = selected.loc[selected.venue.eq(venue)]
                for scope in (*BROAD_GROUPS, "both groups"):
                    portion = (venue_data if scope == "both groups" else
                               venue_data.loc[venue_data.product_group.eq(scope)])
                    rows.append(price_prediction(portion, venue, scope, anchor, early_us))
    return calibration, pd.DataFrame(rows)


PRODUCTS = {
    "FGBS": ("Euro-Schatz", "EUR"), "FGBM": ("Euro-Bobl", "EUR"),
    "FGBL": ("Euro-Bund", "EUR"), "FGBX": ("Euro-Buxl", "EUR"),
    "FOAT": ("Long-Term Euro-OAT", "EUR"), "FBTP": ("Long-Term Euro-BTP", "EUR"),
    "FBTS": ("Short-Term Euro-BTP", "EUR"), "FESX": ("EURO STOXX 50", "EUR"),
    "FESB": ("EURO STOXX Banks", "EUR"), "FDAX": ("DAX", "EUR"),
    "FDXM": ("Mini-DAX", "EUR"), "FSMI": ("Swiss Market Index", "CHF"),
    "FXXP": ("STOXX Europe 600", "EUR"), "FMWN": ("MSCI World in EUR", "EUR"),
    "FMWO": ("MSCI World in USD", "USD"), "FBK2": ("Daily futures on KOSPI 200 futures", "KRW"),
}


def product_mapping(definitions, events, trades):
    rows = []
    for period, pool in zip(("before January 2021", "from January 2021"), definitions, strict=True):
        for rank, root in enumerate(pool, 1):
            group = "government_bond" if root in EUREX_GOVT else ("equity" if root in EUREX_EQUITY else "other")
            name, currency = PRODUCTS[root]
            selected = trades.loc[trades["product"].eq(root) & trades.delay_ns.gt(0)]
            selected = selected.loc[selected.event_id.map(events.release_date).ge(START)
                                    .eq(period == "from January 2021")]
            if not selected.currency.eq(currency).all():
                raise ValueError(f"Unexpected observed currency for {root} in {period}.")
            rows.append(dict(period=period, rank=rank, product=root, contract=name,
                             currency=currency, draft_group=group,
                             economic_group="government_bond" if group == "government_bond" else "equity",
                             postrelease_records_on_common_ism_dates=len(selected)))
    return pd.DataFrame(rows)


def main():
    full, events, trades, definitions = load_inputs()
    controls = load_placebos(full, events, definitions)
    flow = signed_flow(events, trades, controls)
    verify_primary_flow(events, trades)
    from_start = events.release_date.ge(START)
    direction = pd.concat([
        direction_agreement(events.loc[~from_start], trades).assign(period=f"Before {START.year}"),
        direction_agreement(events.loc[from_start], trades).assign(period=f"From {START.year}"),
    ], ignore_index=True)
    late = late_economics(events, trades, controls)
    calibration, price = price_continuation(events, trades)
    tables = {
        "signed_flow": flow,
        "direction_agreement": direction,
        "historical_bond_price_sign": calibration,
        "late_burst_economics": late,
        "price_continuation": price,
        "eurex_product_mapping": product_mapping(definitions, events, trades),
    }
    for name, table in tables.items():
        table.to_csv(HERE / f"{name}.csv", index=False)
        print(f"{name}: {len(table)} rows")


if __name__ == "__main__":
    main()
