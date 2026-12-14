"""Recompute the manuscript's execution, surprise, and placebo evidence."""

import numpy as np
import pandas as pd

from samples import EQUITY, OUTPUT, ROOT, inputs
from analyze_early_arrival_concentration import audit, window
from analyze_placebo_windows import OFFSET_FILES, align_windows, interval, read_extract
from old_analysis_extensions import analyze as ext
from reaction_data import group_metrics, select_window
from release_surprise_settings import PMI
from surprise_estimates import estimate, holm

FIGURES = ROOT / "Final_Submission/figures/draft3"
START = pd.Timestamp("2021-01-01")
RNG = np.random.default_rng(20261201)
GROUPS = ("all", "equity", "government_bond")
WINDOWS = {
    "pre": (-100_000, 0), "10us": (0, 10), "100us": (0, 100),
    "late": (100, 100_000), "1ms": (0, 1000), "late1ms": (1000, 100_000),
    "1to10": (1000, 10_000),
    "10to100": (10_000, 100_000), "100ms": (0, 100_000),
}
PRIMARY = {"notional_m_100us": "PPML", "markout_bps_100us": "OLS",
           "arrival_10us": "OLS", "log_capped": "OLS"}


def save(frame, name):
    frame.to_csv(OUTPUT / f"{name}.csv", index=False)


def subset(trades, events, scope="all"):
    result = trades.loc[trades.event_id.isin(events.index)]
    return result if scope == "all" else result.loc[result.product_group.eq(scope)]


def euro_convert(trades, rates, dates):
    values = trades.copy()
    date_keys = values.event_id.map(dates).dt.strftime("%Y-%m-%d")
    currency_rates = pd.Series(1., index=values.index)
    for currency in values.currency.unique():
        if currency != "EUR":
            use = values.currency.eq(currency)
            currency_rates.loc[use] = rates[currency].reindex(date_keys.loc[use], method="ffill").to_numpy()
    assert currency_rates.gt(0).all()
    for col in ("notional", "mark_notional", "gross_pnl"):
        values[col] = values[col] / currency_rates
    return values


def measured(source, money, events, windows):
    out = events.copy()
    for name, limits in windows.items():
        timing = group_metrics(select_window(source, *limits), events.index).set_index("event_id")
        finance = group_metrics(select_window(money, *limits), events.index).set_index("event_id")
        out[f"count_{name}"] = timing.trade_count
        out[f"delay_{name}"] = timing.min_delay_us
        out[f"notional_m_{name}"] = finance.notional / 1e6
        out[f"pnl_k_{name}"] = finance.gross_pnl_observed / 1000
        out[f"marked_notional_m_{name}"] = finance.mark_notional / 1e6
        out[f"marked_{name}"] = finance.mark_rows
        out[f"money_count_{name}"] = finance.trade_count
        out[f"markout_bps_{name}"] = finance.markout_bps
        out[f"complete_bps_{name}"] = finance.markout_bps_complete
    return out


def event_panel(events, trades, rates):
    results = []
    for venue, cohort in events.groupby("venue"):
        for scope in GROUPS:
            source = subset(trades, cohort, scope)
            native = source.loc[source.currency.eq(ext.NATIVE[venue])]
            converted = euro_convert(source, rates, cohort.release_date)
            for currency, money in (("native", native), ("EUR equivalent", converted)):
                frame = measured(source, money, cohort, WINDOWS)
                results.append(frame.assign(
                    scope=scope, money=currency, arrival_10us=100 * frame.count_10us.gt(0),
                    log_capped=np.log(frame.delay_100ms.fillna(100_000)),
                    positive=frame.signed_surprise_sd.clip(lower=0),
                    negative=(-frame.signed_surprise_sd).clip(lower=0),
                ))
    return pd.concat(results)


def regressions(panel):
    base = panel.loc[panel.money.eq("native") & panel.merge_status.eq("matched")]
    ism = base.loc[base.release.isin(PMI)]
    primary, robustness, groups, families = [], [], [], []
    for (venue, scope), section in ism.groupby(["venue", "scope"]):
        active = section.loc[section.common] if scope != "all" else section
        for outcome, model in PRIMARY.items():
            dest = groups if scope != "all" else primary
            dest.append(estimate(active, outcome, model, "common ISM" if scope != "all" else "venue ISM"))
            if scope == "all":
                designs = {
                    "common dates": active.loc[active.common],
                    "100 retained reaction records": active.loc[active.raw_reaction_records.ge(100)],
                    "absolute surprise below 1.5 SD": active.loc[active.abs_surprise_sd.lt(1.5)],
                    **{label: active.loc[active.release.eq(label)] for label in PMI},
                }
                for name, cohort in designs.items():
                    controls = "C(year)" if name in PMI else "C(release) + C(year)"
                    robustness.append(estimate(cohort, outcome, model, name, controls=controls))
                for term, other in (("positive", "negative"), ("negative", "positive")):
                    robustness.append(estimate(active, outcome, model, "asymmetric slopes",
                                               term=term, controls=f"C(release) + C(year) + {other}"))
        if scope == "all":
            robustness.append(estimate(active, "complete_bps_100us", "OLS", "all early marks present"))
            converted = panel.loc[panel.venue.eq(venue) & panel.money.eq("EUR equivalent")
                                  & panel.scope.eq("all") & panel.release.isin(PMI) & panel.merge_status.eq("matched")]
            for outcome, model in (("notional_m_100us", "PPML"), ("markout_bps_100us", "OLS"),
                                   ("notional_m_1ms", "PPML"), ("markout_bps_1ms", "OLS")):
                robustness.append(estimate(converted, outcome, model, "EUR equivalent"))
                if outcome.endswith("_1ms"):
                    robustness.append(estimate(active, outcome, model, "1 ms, native currency"))
        else:
            for outcome, model in (("notional_m_100us", "PPML"), ("markout_bps_100us", "OLS")):
                converted = panel.loc[panel.venue.eq(venue) & panel.money.eq("EUR equivalent") & panel.common
                                      & panel.scope.eq(scope) & panel.release.isin(PMI)
                                      & panel.merge_status.eq("matched")]
                robustness.append(estimate(converted, outcome, model, "common ISM, EUR equivalent"))
    for scope, cohort in ism.loc[ism.common].groupby("scope"):
        for outcome in ("markout_bps_100us", "arrival_10us"):
            pair = cohort.pivot(index=["event", "release_date", "year", "release", "abs_surprise_sd"],
                                columns="venue", values=outcome).reset_index()
            pair[outcome] = pair.CME - pair.EUREX
            groups.append(estimate(pair.assign(scope=scope, venue="CME minus Eurex"), outcome, "OLS",
                                   "paired venue difference"))
    for venue, cohort in base.loc[base.scope.eq("all")].groupby("venue"):
        for release in ("NFP", "FOMC"):
            other = cohort.loc[cohort.release.isin([*PMI, release])].copy()
            other["alternative"] = other.release.eq(release).astype(int)
            for outcome, model in (("count_100ms", "PPML"), ("notional_m_100ms", "PPML"),
                                   ("markout_bps_100ms", "OLS"), ("arrival_10us", "OLS")):
                for rhs in ("C(year)", "C(year) + abs_surprise_sd"):
                    families.append(estimate(other, outcome, model, release, term="alternative", controls=rhs))
            if release == "NFP":
                for outcome, model in PRIMARY.items():
                    families.append(estimate(other.loc[other.alternative.eq(1)], outcome, model,
                                             "within NFP", controls="C(year)"))
    save(holm(pd.DataFrame(primary)), "surprise_primary")
    save(pd.DataFrame(groups), "surprise_groups")
    save(pd.DataFrame(robustness), "surprise_robustness")
    save(pd.DataFrame(families), "release_comparisons")


def describe(panel, events, trades):
    base = panel.loc[panel.money.eq("native")]
    rows, econ, paired, mirror = [], [], [], []
    for (venue, release), group in base.loc[base.scope.eq("all")].groupby(["venue", "release"]):
        rows.append(dict(venue=venue, release=release, releases=len(group),
                         matched=group.verified_surprise.notna().sum(),
                         nonzero=(group.verified_surprise.notna() & group.verified_surprise.ne(0)).sum(),
                         **{f"active_{w}": group[f"count_{w}"].gt(0).sum() for w in WINDOWS},
                         **{f"count_{w}": group[f"count_{w}"].sum() for w in WINDOWS},
                         notional_m=group.notional_m_100ms.mean(),
                         mean_markout_bps=group.markout_bps_100ms.mean(),
                         marked_dates=group.markout_bps_100ms.notna().sum()))
    save(pd.DataFrame(rows), "release_levels")
    ism = base.loc[base.common & base.release.isin(PMI)]
    for (venue, scope), group in ism.groupby(["venue", "scope"]):
        for name in ("100us", "late", "1ms", "1to10", "10to100"):
            g = group
            values = g[f"markout_bps_{name}"].dropna()
            p, n = g[f"pnl_k_{name}"].to_numpy(), g[f"marked_notional_m_{name}"].to_numpy()
            draws = RNG.integers(len(g), size=(5000, len(g)))
            pool = p[draws].sum(axis=1) * 10 / n[draws].sum(axis=1)
            lo, hi = np.quantile(pool, [.025, .975])
            econ.append(dict(venue=venue, scope=scope, window=name, dates=len(g),
                             active=g[f"count_{name}"].gt(0).sum(), records=g[f"count_{name}"].sum(),
                             notional_m=g[f"notional_m_{name}"].mean(), gross_pnl_k=p.sum(),
                             marked_records=g[f"marked_{name}"].sum(), marked_dates=len(values),
                             marked_notional_m=n.sum(), equal_date_bps=values.mean(),
                             pooled_bps=p.sum()*10/n.sum(), pooled_ci_low=lo, pooled_ci_high=hi,
                             complete_dates=g[f"complete_bps_{name}"].notna().sum(),
                             complete_mean_bps=g[f"complete_bps_{name}"].mean()))
        for suffix in ("markout_bps", "complete_bps"):
            delta = group[f"{suffix}_100us"] - group[f"{suffix}_late"]
            paired.append(ext.compare(delta, group.release_date, "early minus later", "bp",
                                      venue=venue, scope=scope, outcome=suffix))
    for scope, data in ism.groupby("scope"):
        for outcome in ("markout_bps_100us", "markout_bps_late", "count_100us", "count_100ms",
                        "arrival_10us", "delay_10us"):
            pair = data.pivot(index="release_date", columns="venue", values=outcome)
            paired.append(ext.compare(pair.CME - pair.EUREX, pair.index.to_series(),
                                      "CME minus Eurex", "see outcome", scope=scope, outcome=outcome))
    for (venue, scope), data in panel.loc[panel.common & panel.release.isin(PMI)
                                         & panel.money.eq("EUR equivalent")].groupby(["venue", "scope"]):
        for outcome in ("notional_m_100us", "notional_m_100ms"):
            paired.append(ext.compare(data[outcome], data.release_date, "venue level", "EUR m",
                                      venue=venue, scope=scope, outcome=outcome))
    for scope, data in panel.loc[panel.common & panel.release.isin(PMI)
                                 & panel.money.eq("EUR equivalent")].groupby("scope"):
        for outcome in ("notional_m_100us", "notional_m_100ms"):
            pair = data.pivot(index="release_date", columns="venue", values=outcome)
            paired.append(ext.compare(pair.CME - pair.EUREX, pair.index.to_series(),
                                      "CME minus Eurex", "EUR m", scope=scope, outcome=outcome))
    for venue, cohort in events.loc[events.common & events.release.isin(PMI)].groupby("venue"):
        tape = subset(trades, cohort)
        for a, b in ((0, 10), (0, 100), (1000, 10_000), (0, 100_000)):
            pre = group_metrics(select_window(tape, -b, -a), cohort.index).set_index("event_id").trade_count
            post = group_metrics(select_window(tape, a, b), cohort.index).set_index("event_id").trade_count
            mirror.append(ext.compare(post - pre, cohort.release_date, "after minus before", "records",
                                      venue=venue, window=f"{a}–{b} us", pre_records=pre.sum(),
                                      post_records=post.sum(), pre_dates=pre.gt(0).sum(),
                                      post_dates=post.gt(0).sum()))
    save(pd.DataFrame(econ), "entry_markouts")
    save(pd.DataFrame(paired), "paired_outcomes")
    save(pd.DataFrame(mirror), "mirrored")
    period = events.loc[events.release.isin(PMI)]
    immediate = []
    for venue, sub in period.groupby("venue"):
        local = base.loc[base.venue.eq(venue) & base.scope.eq("all") & base.index.isin(sub.index)]
        for variable in ("count", "notional_m", "markout_bps"):
            delta = local[f"{variable}_100ms"] - local[f"{variable}_pre"]
            immediate.append(ext.compare(delta, local.release_date, "after minus before", variable,
                                          venue=venue, pre=local.loc[delta.notna(), f"{variable}_pre"].mean(),
                                          post=local.loc[delta.notna(), f"{variable}_100ms"].mean()))
    save(pd.DataFrame(immediate), "prepost")


def calendar_recurrence(common, trades, controls, regions):
    """Keep every common Eurex release and pool the screened anchors it has."""
    events = common.loc[common.venue.eq("EUREX")]
    daily = events[["release_date", "release"]].copy()
    daily["release_records"] = (window(subset(trades, events), 0, 10_000)
                                .groupby("event_id").size().reindex(events.index, fill_value=0))
    for offset, (covered, tape) in controls.items():
        ids = events.index.intersection(covered.index)
        counts = window(subset(tape, events.loc[ids]), 0, 10_000).groupby("event_id").size()
        daily[offset] = counts.reindex(ids, fill_value=0)
    observed = daily[list(controls)]
    daily["control_anchors"] = observed.notna().sum(axis=1)
    daily["zero_control_anchors"] = observed.eq(0).sum(axis=1)
    daily["control_records"] = observed.sum(axis=1, min_count=1)
    periods = {"all": daily, "before 2021": daily.loc[daily.release_date.lt(START)],
               "from 2021": daily.loc[daily.release_date.ge(START)]}
    rows, scans = [], []
    for period, group in periods.items():
        matched = group.loc[group.control_anchors.gt(0)]
        pooled = pd.concat([subset(tape, matched) for _, tape in controls.values()])
        scan = audit(f"Controls: common {period}", pooled, len(matched), regions)
        maxima = {row["maximizing"]: row for row in scan if row["region"] == "whole scan"}
        rows.append(dict(
            period=period, release_dates=len(group), release_records=group.release_records.sum(),
            release_active=group.release_records.gt(0).sum(), paired_dates=len(matched),
            paired_release_records=matched.release_records.sum(),
            paired_release_active=matched.release_records.gt(0).sum(),
            control_anchors=matched.control_anchors.sum(), zero_control_anchors=matched.zero_control_anchors.sum(),
            control_records=int(matched.control_records.sum()), control_active=matched.control_records.gt(0).sum(),
            control_max_records=maxima["trades"]["executions"],
            control_max_dates=maxima["dates"]["dates_with_execution"],
        ))
        for offset, (covered, tape) in controls.items():
            paired = events.loc[events.index.intersection(covered.index).intersection(group.index)]
            scans.extend(audit(f"{offset}: common {period}", subset(tape, paired), len(paired), regions))
            scans.extend(audit(f"Release {offset}: common {period}", subset(trades, paired), len(paired), regions[:1]))
        scans.extend(scan)
    save(daily.reset_index(), "calendar_recurrence_dates")
    save(pd.DataFrame(rows), "calendar_recurrence")
    return scans


def recurrence(events, trades, controls):
    common = events.loc[events.common & events.release.isin(PMI)]
    current = common.loc[common.release_date.ge(START)]
    all_rows, scans, audits, clock = [], [], [], []
    regions = [
        ("focal", 0, 10_000, False), ("mirrored", -10_000, 0, False),
        ("next", 10_000, 20_000, False), ("before scan", -100_000_000, 0, True),
        ("after scan", 10_000, 100_000_000, True),
    ]
    for venue, cohort in common.groupby("venue"):
        slices = {"all": cohort, "before 2021": cohort.loc[cohort.release_date.lt(START)],
                  "from 2021": current.loc[current.venue.eq(venue)]}
        for label, small in slices.items():
            tape = subset(trades, small)
            scans.extend(audit(f"{venue}: {label}", tape, len(small), regions))
        for keys, small in cohort.groupby(["year", "release"]):
            first = window(subset(trades, small), 0, 10_000)
            all_rows.append(dict(venue=venue, year=keys[0], release=keys[1], dates=len(small),
                                 active=first.event_id.nunique(), records=len(first)))
        positive = subset(trades, cohort).query("delay_ns > 0")
        threshold = 907 if venue == "EUREX" else 3700
        below = positive.loc[positive.delay_ns.lt(threshold)]
        audits.append(dict(venue=venue, dates=len(cohort), min_ns=positive.delay_ns.min(),
                           path_ns=threshold, below=len(below), below_dates=below.event_id.nunique()))
        local = cohort.assign(scope="all")
        tape = subset(trades, cohort)
        native = tape.loc[tape.currency.eq(ext.NATIVE[venue])]
        for shift in (-1000, -100, -5, -1, 0, 1, 5, 100, 1000):
            shifted = measured(tape, native, local, {"10us": (shift, shift+10), "100us": (shift, shift+100)})
            shifted["arrival_10us"] = 100 * shifted.count_10us.gt(0)
            for outcome, model in (("arrival_10us", "OLS"), ("notional_m_100us", "PPML"),
                                   ("markout_bps_100us", "OLS")):
                clock.append(dict(estimate(shifted, outcome, model, "common ISM"), shift_us=shift))
    for offset, (cohort, tape) in controls.items():
        scans.extend(audit(f"{offset}: offset-specific", tape, len(cohort),
                           regions[:3]+[("whole scan", -100_000_000, 100_000_000, True)]))
    scans.extend(calendar_recurrence(
        common, trades, controls, regions[:3]+[("whole scan", -100_000_000, 100_000_000, True)],
    ))
    cohorts = {name: pair[0] for name, pair in controls.items()}
    ids = set.intersection(*(set(frame.index) for frame in cohorts.values()))
    later_ids = ids.intersection(current.index)
    wide = events.loc[sorted(ids)]
    narrow = events.loc[sorted(later_ids)]
    for label, cohort in (("five-way full", wide), ("five-way later common", narrow)):
        scans.extend(audit(f"Release: {label}", subset(trades, cohort), len(cohort), regions))
        pooled = pd.concat([subset(data, cohort) for _, data in controls.values()])
        scans.extend(audit(f"Controls: {label}", pooled, len(cohort),
                           regions[:3]+[("whole scan", -100_000_000, 100_000_000, True)]))
        for offset, (_, data) in controls.items():
            scans.extend(audit(f"{offset}: {label}", subset(data, cohort), len(cohort),
                               regions[:3]+[("whole scan", -100_000_000, 100_000_000, True)]))
    save(pd.DataFrame(all_rows), "annual")
    save(pd.DataFrame(scans), "arrival_scan")
    save(pd.DataFrame(audits), "clock_audit")
    save(pd.DataFrame(clock), "clock_shifts")
    return wide, narrow


def controls_on_eurex(events, products):
    anchors = events.loc[events.venue.eq("EUREX")]
    ids = anchors.set_index(["release", "release_timestamp_ns"]).event_id.to_dict()
    known = events.groupby("release_timestamp_ns", sort=True).release.agg(lambda labels: tuple(set(labels)))
    matched = {}
    for offset, (suffix, seconds) in OFFSET_FILES.items():
        if not seconds:
            continue
        path = ROOT / "inputs/placebo_eurex" / f"economic_event_reactions_{suffix}.pickle"
        extracts, tape = read_extract(path, seconds, ids, (products, products),
                                      include_flow_fields=True, releases=PMI)
        exact = extracts.set_index("event_id").origin_ns
        extracts["origin_ns"] = extracts.origin_ns.astype("Int64")
        coverage = align_windows(anchors.reset_index(drop=True), extracts, known, seconds)
        coverage = coverage.loc[coverage.release.isin(PMI)].set_index("event_id")
        save(coverage.reset_index()[["event_id", "event", "available", "weekday", "local_clock_aligned",
                                    "calendar_clean", "nearby_recorded_release"]],
             f"control_{seconds}_coverage")
        selected = coverage.loc[coverage.calendar_clean, coverage.columns.intersection(anchors.columns)]
        selected = anchors.loc[selected.index]
        controls = tape.loc[tape.selected & tape.event_id.isin(selected.index)].copy()
        controls.loc[controls.side.eq("Before"), "delay_ns"] *= -1
        controls["side"] = controls.pop("aggressor_side")
        controls.loc[controls["product"].isin(EQUITY), "product_group"] = "equity"
        assert exact.index.is_unique
        matched[offset] = selected, controls
    return matched


def placebo_results(controls, cohorts, trades):
    rows, comparisons, slopes = [], [], []
    for cohort_name, shared in cohorts.items():
        for offset, (covered, records) in controls.items():
            events = covered if shared is None else covered.loc[covered.index.intersection(shared.index)]
            actual = subset(trades, events)
            neutral = subset(records, events)
            windows = {key: WINDOWS[key] for key in ("pre", "10us", "100us", "1to10", "100ms")}
            sides = {}
            for name, data in (("release", actual), ("control", neutral)):
                native = data.loc[data.currency.eq("EUR")]
                sides[name] = measured(data, native, events, windows)
                for key in windows:
                    cell = sides[name]
                    total = cell[f"money_count_{key}"].sum()
                    levels = cell[f"notional_m_{key}"]
                    rows.append(dict(cohort=cohort_name, offset=offset, side=name, window=key, dates=len(events),
                                     active=cell[f"count_{key}"].gt(0).sum(), records=cell[f"count_{key}"].sum(),
                                     mean_notional_m=levels.mean(), eur_records=total,
                                     pooled_notional_per_trade_m=levels.sum()/total if total else np.nan,
                                     mark_dates=cell[f"markout_bps_{key}"].notna().sum(),
                                     mean_bps=cell[f"markout_bps_{key}"].mean()))
            for action, guard in (("100ms", "100ms"), ("pre", "pre"), ("pre", "100ms"),
                                  ("10us", "10us"), ("100us", "100us"), ("1to10", "1to10")):
                for kind in ("count", "notional_m", "markout_bps", "arrival"):
                    if kind == "arrival":
                        delta = 100*(sides["release"][f"count_{action}"].gt(0).astype(int)
                                     - sides["control"][f"count_{guard}"].gt(0).astype(int))
                    else:
                        delta = sides["release"][f"{kind}_{action}"] - sides["control"][f"{kind}_{guard}"]
                    comparisons.append(ext.compare(delta, events.release_date, "release minus anchor", kind,
                                                   offset=offset, cohort=cohort_name, actual_slice=action,
                                                   control_slice=guard))
                    if cohort_name == "offset-specific" and action == guard:
                        datum = events.assign(scope="all", delta=delta)
                        slopes.append(dict(estimate(datum, "delta", "OLS", "paired release-minus-control"),
                                           offset=offset, window=action, metric=kind))
    save(pd.DataFrame(rows), "control_levels")
    save(pd.DataFrame(comparisons), "control_pairs")
    save(pd.DataFrame(slopes), "control_surprise")


def signed_flow(events, trades):
    rows, estimates = [], []
    for venue, data in events.groupby("venue"):
        ism = data.loc[data.release.isin(PMI)]
        common = ism.loc[ism.common]
        for label, small in {
            "venue ISM": ism, "common ISM": common,
            "common before 2021": common.loc[common.release_date.lt(START)],
            "common from 2021": common.loc[common.release_date.ge(START)],
            "NFP": data.loc[data.release.eq("NFP")], "FOMC": data.loc[data.release.eq("FOMC")],
        }.items():
            tape = subset(trades, small, "government_bond")
            flow = ext.flow_panel(tape, small, (0, 10))
            for stratum, cohort in {
                "all": flow, "above": flow.loc[flow.verified_surprise.gt(0)],
                "below": flow.loc[flow.verified_surprise.lt(0)],
                **({name: flow.loc[flow.release.eq(name)] for name in PMI} if label in
                   ("common ISM", "common before 2021", "common from 2021") else {}),
            }.items():
                nonzero = cohort.verified_surprise.notna() & cohort.verified_surprise.ne(0)
                usable = cohort.loc[cohort.active & nonzero]
                correct = usable.imbalance_pp * usable.verified_surprise < 0
                rows.append(dict(venue=venue, sample=label, stratum=stratum, covered=len(cohort),
                                 matched=cohort.verified_surprise.notna().sum(),
                                 all_active=cohort.active.sum(),
                                 **ext.direction_summary(correct, usable.imbalance_pp.eq(0), int(nonzero.sum()))))
        tape = subset(trades, common, "government_bond")
        for period, cohort in (("all", common), ("from 2021", common.loc[common.release_date.ge(START)])):
            for limits in ((0, 10), (0, 100), (10, 100), (100, 1000), (1000, 10_000), (37_000, 47_000), (48_000, 51_000)):
                for shift in ((-1, 0, 1) if limits == (0, 10) else (0,)):
                    frame = ext.flow_panel(subset(tape, cohort), cohort, limits, shift)
                    for active_only in (False, True):
                        selected = frame.loc[frame.active] if active_only else frame
                        outcomes = ("imbalance_pp", "count_imbalance_pp") if limits == (0, 10) and shift == 0 else ("imbalance_pp",)
                        for outcome in outcomes:
                            estimates.append(dict(ext.flow_fit(selected, "government_bond", str(limits), "signed flow",
                                                              outcome=outcome, shift=shift),
                                                  period=period, active_only=active_only))
    for label, time in (("all", events), ("before 2021", events.loc[events.release_date.lt(START)]),
                        ("from 2021", events.loc[events.release_date.ge(START)])):
        cohort = time.loc[time.common & time.release.isin(PMI)]
        panels = {}
        for venue, frame in cohort.groupby("venue"):
            panels[venue] = ext.flow_panel(subset(trades, frame, "government_bond"), frame, (0, 10)).set_index("event")
        cm, eu = panels["CME"].align(panels["EUREX"], join="inner", axis=0)
        nonzero = cm.verified_surprise.notna() & cm.verified_surprise.ne(0)
        active = cm.active & eu.active
        aligned = (cm.imbalance_pp * cm.verified_surprise < 0) & (eu.imbalance_pp * eu.verified_surprise < 0)
        rows.append(dict(venue="both", sample=label, stratum="all", covered=len(cm),
                         matched=cm.verified_surprise.notna().sum(), all_active=active.sum(),
                         **ext.direction_summary(aligned.loc[active & nonzero],
                                                 (cm.imbalance_pp.eq(0) | eu.imbalance_pp.eq(0)).loc[active & nonzero],
                                                 int(nonzero.sum()))))
    save(pd.DataFrame(rows), "direction")
    save(pd.DataFrame(estimates), "signed_flow")


def price_continuation(events, trades):
    tape = ext.trade_price_tape(events, trades)
    save(ext.training_price_calibration(tape, events), "historical_price_sign")
    rows, predictions = [], []
    for horizon in (100, 1000):
        endpoints = ext.price_endpoints(tape, horizon)
        usable = endpoints.loc[endpoints.early_timestamps.ge(1) & endpoints.late_timestamps.ge(2)]
        usable = usable.merge(events[["venue", "release_date"]], left_on="event_id",
                              right_index=True, validate="many_to_one")
        usable["later_bps"] = 1e4 * np.log(usable.late_last / usable.late_first)
        anchors = (
            ("last pre-release", usable.loc[usable.pre.notna()], "pre"),
            ("first early", usable.loc[usable.early_timestamps.ge(2)], "early_first"),
        )
        for name, data, field in anchors:
            change = data.assign(early_bps=1e4*np.log(data.early_last/data[field]))
            for venue, group in change.groupby("venue"):
                for scope in ("both groups", *ext.BROAD_GROUPS):
                    selected = group if scope == "both groups" else group.loc[group.product_group.eq(scope)]
                    rows.append(ext.price_prediction(
                        selected, venue, scope, name, horizon, predictions=predictions,
                    ))
    save(pd.DataFrame(rows), "price_continuation")
    points = pd.concat(predictions, ignore_index=True)
    save(points, "price_continuation_predictions")
    return points


def entry_sensitivity(panel):
    base = panel.loc[panel.common & panel.release.isin(PMI) & panel.money.eq("native")]
    rows = []
    for (venue, scope), group in base.groupby(["venue", "scope"]):
        for early, later in (("100us", "late"), ("1ms", "late1ms")):
            delta = group[f"markout_bps_{early}"] - group[f"markout_bps_{later}"]
            pooled = []
            for name in (early, later):
                gross = group[f"pnl_k_{name}"].sum()
                marked = group[f"marked_notional_m_{name}"].sum()
                pooled.append(10*gross/marked)
            rows.append(ext.compare(delta, group.release_date, "early minus later", "bp",
                                    venue=venue, scope=scope, cutoff=early,
                                    pooled_early=pooled[0], pooled_later=pooled[1]))
    for scope, data in base.groupby("scope"):
        for early, later in (("100us", "late"), ("1ms", "late1ms")):
            data = data.assign(decay=data[f"markout_bps_{early}"]-data[f"markout_bps_{later}"])
            aligned = data.pivot(index="release_date", columns="venue", values="decay")
            rows.append(ext.compare(aligned.CME-aligned.EUREX, aligned.index.to_series(),
                                    "CME minus Eurex decay", "bp", scope=scope, cutoff=early))
    save(pd.DataFrame(rows), "entry_sensitivity")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    events, trades, rank, rates, _ = inputs()
    save(rank, "ranking")
    save(events, "event_index")
    trades.to_csv(OUTPUT / "trade_ledger.csv.gz", index=False)
    panel = event_panel(events, trades, rates)
    panel.reset_index(drop=True).to_csv(OUTPUT / "event_panel.csv.gz", index=False)
    regressions(panel)
    describe(panel, events, trades)
    compare = controls_on_eurex(events, set(rank.loc[rank.selected, "product"]))
    wide, narrow = recurrence(events, trades, compare)
    placebo_results(compare, {"offset-specific": None, "five-way full": wide, "five-way later common": narrow}, trades)
    signed_flow(events, trades)
    common = events.loc[events.common & events.release.isin(PMI)]
    price_predictions = price_continuation(common, subset(trades, common))
    from illustrations import illustrate
    illustrate(events, trades, panel, rates, compare, common, price_predictions)
    entry_sensitivity(panel)


if __name__ == "__main__":
    main()
