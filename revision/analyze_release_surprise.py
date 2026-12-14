"""Build the event-level release-surprise tables, or redraw figures from saved tables.

Edit release_surprise_settings.py for data and release inputs.
Edit release_surprise_plots.py for figure formatting and export settings.
Use --help for path overrides. See README_release_surprise.md for the estimands.
"""

import argparse
import csv
import hashlib
import json
import pickle
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from scipy.stats import t
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

import release_surprise_plots as plots
import release_surprise_settings as settings
from release_surprise_settings import (
    BLS_ARCHIVE,
    BOOTSTRAP_DRAWS,
    CAPTURE_NS,
    CME_EQUITY,
    CURVE_QUANTILES,
    EUREX_EQUITY,
    EUREX_GOVT,
    FAST_THRESHOLDS_US,
    GROUPS,
    ISM_CALENDAR,
    NFP_ARCHIVE_DATES,
    PMI,
    PRE_BANDS_US,
    PROFIT_WINDOWS,
    SERIES,
    SHIFTS_US,
    SURPRISE_BIN_STARTS,
    TIMESTAMP_JITTER_US,
    TIMESTAMP_STRESS_US,
    TIMING_BANDS_US,
    TREASURIES,
    VENUE_FILES,
    WINDOWS,
)


# 1. Read the release calendar and trusted trade records.

class Trade:
    """Record name stored in the original pickles."""


class EventReactions:
    """Record name stored in the original pickles."""


class TradeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name in {"Trade", "EventReactions"}:
            return globals()[name]
        return super().find_class(module, name)


def nfp_calendar():
    dates = pd.to_datetime(NFP_ARCHIVE_DATES, format="%m%d%Y")
    ref = dates.to_period("M") - 1
    ref = ref.where(dates != pd.Timestamp("2025-11-20"), pd.Period("2025-09", "M"))
    if not ref.is_unique or set(ref) != set(pd.period_range("2019-04", "2025-09", freq="M")):
        raise ValueError("NFP calendar must cover each reference month exactly once.")
    return pd.DataFrame({"reference_month": ref.astype(str), "official_release_date": dates,
                         "release_calendar_url": [
                             f"https://www.bls.gov/news.release/archives/empsit_{d}.htm"
                             for d in NFP_ARCHIVE_DATES]})


def load_releases(release_dir=None):
    """Read the actual release and survey median from each configured series."""
    release_dir = settings.RELEASE_DATA_DIR if release_dir is None else Path(release_dir)
    tables = []
    for release, (filename, ticker, unit) in SERIES.items():
        path = release_dir / filename
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        reader = list(csv.reader(lines, delimiter="\t"))
        meta = {row[0]: row[1].strip() for row in reader if len(row) > 1 and row[0]}
        header_at = next(i for i, row in enumerate(reader) if row and row[0] == "Date")
        if meta.get("Security") != ticker or meta.get("Period") != ("D" if release == "FOMC" else "M"):
            raise ValueError(f"Unexpected ticker or frequency in {path}")
        header = reader[header_at]
        cols = [header.index(key) for key in ("Date", "ACTUAL_RELEASE", "BN_SURVEY_MEDIAN")]
        values = [[row[i].strip() for i in cols] for row in reader[header_at + 1:] if row and row[0].strip()]
        table = pd.DataFrame(values, columns=["source_date", "actual_raw", "consensus_raw"])
        table["source_date"] = pd.to_datetime(table.source_date, format="%d/%m/%Y")
        for key in ("actual", "consensus"):
            raw = table[key + "_raw"]
            numeric = pd.to_numeric(raw.str.replace(",", "", regex=False), errors="coerce")
            missing_token = raw.str.match(r"^(?:#N/A.*|N/A|NA|)$", case=False)
            if (numeric.isna() & ~missing_token).any() or np.isinf(numeric).any():
                raise ValueError(f"Unexpected {key} values in {path}")
            table[key] = numeric
        if release != "FOMC" and not table.source_date.dt.is_month_end.all():
            raise ValueError(f"Expected reference month ends in {path}")
        table["reference_month"] = table.source_date.dt.to_period("M").astype(str)
        table["join_key"] = (table.source_date.dt.strftime("%Y-%m-%d") if release == "FOMC"
                             else table.reference_month)
        tables.append(table.assign(release=release, source_file=filename, ticker=ticker,
                                   surprise_unit=unit, signed_surprise=(table.actual - table.consensus).round(10)))
    result = pd.concat(tables, ignore_index=True)
    if result.duplicated(["release", "join_key"]).any():
        raise ValueError("Duplicate source release keys.")
    return result


# 2. Build event outcomes from execution timestamps and trade records.

def trade_value(trade, venue):
    """Aggressor-signed gross markout and execution notional in venue currency."""
    if venue == "EUREX":
        if trade.currency != "EUR":
            return None
        price, mark, qty, multiplier, side = (trade.last_px, trade.markout_price,
                                              trade.last_qty, trade.multiplier, trade.aggressor_side)
        factor = 1.0
    else:
        price, mark, qty, multiplier, side = (trade.AvgPrice, trade.MarkoutPrice,
                                              trade.Qty, trade.Multiplier, trade.Side)
        if trade.MarketSegmentID not in TREASURIES | CME_EQUITY:
            raise ValueError(f"Unknown CME contract quotation: {trade.MarketSegmentID}")
        factor = 0.01 if trade.MarketSegmentID in TREASURIES else 1.0
    if any(v is None or not np.isfinite(v) or v <= 0 for v in (price, qty, multiplier)):
        return (np.nan, np.nan)
    exposure = qty * multiplier * factor
    if side not in (1, 2) or mark is None or not np.isfinite(mark) or mark <= 0:
        return (np.nan, price * exposure)
    return ((1 if side == 1 else -1) * (mark - price) * exposure, price * exposure)


def instrument_group(trade, venue):
    if venue == "CME":
        product = trade.MarketSegmentID
        equity, govt = CME_EQUITY, TREASURIES
    elif trade.security_type == "FUT":
        product = trade.product
        equity, govt = EUREX_EQUITY, EUREX_GOVT
    else:
        return "other"
    if product in equity:
        return "equity"
    if product in govt:
        return "government_bond"
    return "other"


def markout_metrics(values):
    covered = np.array([value for value in values if value is not None]).reshape(-1, 2)
    valid = covered[np.isfinite(covered).all(axis=1)]
    pnl, notional = valid.sum(axis=0)
    complete = len(valid) == len(covered)
    return {"markout_eligible": len(covered), "markout_valid": len(valid),
            "gross_pnl": float(pnl) if complete else np.nan,
            "notional": float(notional), "markout_bps": 1e4 * pnl / notional if complete and notional > 0 else np.nan}


def arrival_under_uniform_jitter(sorted_delays, window_ns, radius_ns):
    """Percent of offsets in [-radius_ns, radius_ns] giving a trade in (0, window_ns]."""
    candidates = sorted_delays[(sorted_delays > -radius_ns) & (sorted_delays < radius_ns + window_ns)]
    end = -radius_ns
    covered = 0
    for delay in candidates:
        start = max(-radius_ns, delay - window_ns)
        stop = min(radius_ns, delay)
        covered += max(0, stop - max(start, end))
        end = max(end, stop)
    return 100 * covered / (2 * radius_ns)


def summarize_event(event, venue, timestamp_field):
    """Return one row of timing, markout and pre-release outcomes."""
    # Subtract integers before dividing to preserve nanosecond differences.
    date = pd.to_datetime(str(event.ccyymmdd), format="%Y%m%d")
    timestamp_date = pd.Timestamp(event.timestamp, unit="ns").normalize()
    if timestamp_date != date:
        raise ValueError(f"Event date and timestamp disagree for {venue}/{event.label}/{date}")
    observed = [(getattr(trade, timestamp_field) - event.timestamp, trade)
                for trade in [*event.preactions, *event.reactions]]
    recorded = [(ns, trade) for ns, trade in observed if 0 < ns <= CAPTURE_NS]
    post = np.array([ns for ns, _ in recorded], dtype=np.int64)
    pre = np.array([ns for ns, _ in observed if -CAPTURE_NS <= ns < 0], dtype=np.int64)
    all_ns = np.sort(np.array([ns for ns, _ in observed], dtype=np.int64))
    row = {"venue": venue, "release": event.label, "release_date": date,
           "event": f"{event.label}_{event.ccyymmdd}",
           "release_timestamp_ns": event.timestamp, "raw_reaction_records": len(event.reactions),
           "raw_preaction_records": len(event.preactions),
           "zero_delay_records": int(np.count_nonzero(all_ns == 0)),
           "first_post_us": float(post.min() / 1000) if len(post) else np.nan,
           "markout_currency": "EUR" if venue == "EUREX" else "USD"}
    # Cumulative counts and first-arrival outcomes from the observed timestamps.
    for window in WINDOWS:
        limit = window * 1000
        row[f"post_count_{window}us"] = int((post <= limit).sum())
        row[f"pre_count_{window}us"] = int((pre >= -limit).sum())
    # Reclassify outcomes under alternate recorded release times.
    for shift in SHIFTS_US:
        adjusted = all_ns - shift * 1000
        row[f"shift_{shift:+d}us_count_10us"] = int(((adjusted > 0) & (adjusted <= 10000)).sum())
    for threshold in FAST_THRESHOLDS_US:
        triggered = bool((post <= threshold * 1000).any())
        row[f"arrival_by_{threshold}us_pct"] = 100 * int(triggered)
    row["arrival_state_10us"] = ("Fast ≤10 µs" if row["post_count_10us"] else
                                 "Later only" if len(post) else "No trade by 100 ms")
    total = len(post)
    row["early_10us_share_pct"] = 100 * row["post_count_10us"] / total if total else np.nan
    row["early_200us_share_pct"] = 100 * row["post_count_200us"] / total if total else np.nan
    row["positive_10us_count"] = row["post_count_10us"] if row["post_count_10us"] else np.nan
    values = [(ns, trade_value(trade, venue), instrument_group(trade, venue))
              for ns, trade in recorded]
    before = [(ns, trade_value(t, venue)) for ns, t in observed if -CAPTURE_NS <= ns < 0]
    around_release = before + [(ns, val) for ns, val, _ in values]
    around_release += [(ns, trade_value(t, venue)) for ns, t in observed if ns == 0]
    for shift in TIMESTAMP_STRESS_US:
        offset = shift * 1000
        adjusted = all_ns - offset
        for window in (10, 200):
            row[f"shift_{shift:+d}us_arrival_{window}us_pct"] = 100 * int(
                ((adjusted > 0) & (adjusted <= window * 1000)).any())
        shifted_values = (val for ns, val in around_release if offset < ns <= offset + 200000)
        row[f"shift_{shift:+d}us_markout_bps_200us"] = markout_metrics(shifted_values)["markout_bps"]
    for radius in TIMESTAMP_JITTER_US:
        for window in (10, 200):
            row[f"jitter_{radius}us_arrival_{window}us_pct"] = arrival_under_uniform_jitter(
                all_ns, window * 1000, radius * 1000
            )
    # The equal-duration broad window can be differenced directly in counts.
    row["post_minus_pre_count_100000us"] = row["post_count_100000us"] - row["pre_count_100000us"]
    # Combine trade markouts within early, later, and contract-category windows.
    for window in PROFIT_WINDOWS:
        for key, value in markout_metrics(val for ns, val, _ in values if ns <= 1000 * window).items():
            row[f"{key}_{window}us"] = value
    for lo, hi in TIMING_BANDS_US:
        band = [val for ns, val, _ in values if lo * 1000 < ns <= hi * 1000]
        row[f"count_{lo}_{hi}us"] = len(band)
        for key, value in markout_metrics(band).items():
            row[f"{key}_{lo}_{hi}us"] = value
    for window in (50, 100, 200, 500, 1000):
        later = markout_metrics(val for ns, val, _ in values if ns > window * 1000)
        row[f"early_minus_later_bps_{window}us"] = row[f"markout_bps_{window}us"] - later["markout_bps"]
    for group in ("equity", "government_bond"):
        row[f"{group}_count_10us"] = sum(ns <= 10000 and cls == group for ns, _, cls in values)
        covered = [val for ns, val, cls in values if ns <= 200000 and cls == group]
        row[f"{group}_markout_bps_200us"] = markout_metrics(covered)["markout_bps"]
    # Divide the three pre-release intervals by their durations for comparable rates.
    for lo, hi in PRE_BANDS_US:
        band = [val for ns, val in before if -hi * 1000 <= ns < -lo * 1000]
        duration_ms = (hi - lo) / 1000
        row[f"pre_trades_per_ms_{lo}_{hi}us"] = len(band) / duration_ms
        notionals = [val[1] for val in band if val is not None]
        row[f"pre_notional_per_ms_{lo}_{hi}us"] = (
            sum(notionals) / duration_ms if np.isfinite(notionals).all() else np.nan
        )
    for measure in ("trades", "notional"):
        unit = f"pre_{measure}_per_ms_"
        row[f"pre_near_minus_far_{measure}_per_ms"] = (
            row[f"{unit}0_10000us"]
            - (40 * row[f"{unit}10000_50000us"] + 50 * row[f"{unit}50000_100000us"]) / 90
        )
    return row


def load_event_outcomes(event_dir=None):
    """Read the two venue files and build one outcome row per supported release."""
    event_dir = settings.EVENT_DATA_DIR if event_dir is None else Path(event_dir)
    rows = []
    for venue, (filename, timestamp_field) in VENUE_FILES.items():
        with (event_dir / filename).open("rb") as fp:
            events = TradeUnpickler(fp).load()
        for event in events:
            if event.label not in SERIES:
                continue
            rows.append(summarize_event(event, venue, timestamp_field))
    result = pd.DataFrame(rows)
    if result.duplicated(["venue", "event"]).any():
        raise ValueError("Duplicate venue/event records.")
    return result


# 3. Match outcomes to the release series, then scale forecast errors by series.

def match_surprises(events, releases, calendar):
    events = events.copy()
    events["join_key"] = (events.release_date.dt.to_period("M") - 1).astype(str)
    fomc = events.release.eq("FOMC")
    events.loc[fomc, "join_key"] = events.loc[fomc, "release_date"].dt.strftime("%Y-%m-%d")
    # Exact official dates take priority for NFP, including delayed releases.
    monthly_nfp = events.release.eq("NFP")
    official_month = events.release_date.map(calendar.set_index("official_release_date").reference_month)
    verified_date = monthly_nfp & official_month.notna()
    events.loc[verified_date, "join_key"] = official_month.loc[verified_date]
    merged = events.merge(releases, on=["release", "join_key"], how="left", validate="many_to_one")
    monthly_nfp = merged.release.eq("NFP")
    merged = merged.join(calendar.set_index("reference_month"), on="join_key", validate="many_to_one")
    merged.loc[~monthly_nfp, ["official_release_date", "release_calendar_url"]] = [pd.NaT, None]
    matched = merged.source_date.notna()
    merged["merge_status"] = np.select(
        [monthly_nfp & merged.official_release_date.isna(),
         monthly_nfp & merged.official_release_date.ne(merged.release_date),
         ~matched, merged.signed_surprise.isna()],
        ["nfp_calendar_unverified", "nfp_release_date_mismatch", "no_release_key", "missing_actual_or_consensus"],
        default="matched",
    )
    merged["verified_surprise"] = merged.signed_surprise.where(merged.merge_status.eq("matched"))
    merged["year"] = merged.release_date.dt.year
    merged["predates_validation_cutoff"] = merged.release_date < pd.Timestamp("2024-01-05")
    usable = merged.loc[merged.merge_status.eq("matched")].drop_duplicates(["release", "join_key"])
    scales = (usable.groupby("release").verified_surprise
              .agg(unique_releases="size", surprise_sd="std", nonzero_releases=lambda x: x.ne(0).sum()))
    merged = merged.join(scales[["surprise_sd"]], on="release", validate="many_to_one")
    merged["signed_surprise_sd"] = merged.verified_surprise / merged.surprise_sd.where(merged.surprise_sd > 0)
    merged["abs_surprise_sd"] = merged.signed_surprise_sd.abs()
    merged["abs_surprise_raw"] = merged.verified_surprise.abs()
    merged["surprise_group"] = pd.Series(pd.NA, index=merged.index, dtype="string")
    group_limits = {}
    for release in PMI:
        magnitudes = usable.loc[usable.release.eq(release), "verified_surprise"].abs()
        limits = np.quantile(magnitudes, [1/3, 2/3])
        if limits[0] >= limits[1]:
            raise ValueError(f"Tertile cutoffs coincide for {release}")
        group_limits[release] = list(map(float, limits))
        belongs = merged.release.eq(release) & merged.verified_surprise.notna()
        merged.loc[belongs, "surprise_group"] = pd.cut(
            merged.loc[belongs, "abs_surprise_raw"], [-np.inf, *limits, np.inf], labels=GROUPS
        ).astype("string")
    merged["common_release"] = (merged.groupby(["release", "release_date"]).verified_surprise.transform("count")
                                .eq(len(VENUE_FILES)) & merged.verified_surprise.notna())
    return merged.sort_values(["release_date", "release", "venue"]), scales, group_limits


# 4. Estimate the surprise associations and summarize the observed bins.

def adjusted_surprise_curve(fitted, data, family, outcome):
    """Average fitted levels at fixed surprise over the estimation sample's controls."""
    low, high = data.abs_surprise_sd.quantile(CURVE_QUANTILES)
    grid = np.linspace(low, high, 121)
    observed_design = fitted.model.exog
    surprise_column = fitted.model.exog_names.index("abs_surprise_sd")
    # These additive models have a single surprise column and no interactions.
    matrix = np.repeat(observed_design[None, :, :], len(grid), axis=0)
    matrix[:, :, surprise_column] = grid[:, None]
    linear = matrix @ fitted.params.to_numpy()
    if family == "PPML":
        levels = np.exp(linear)
        mean = levels.mean(axis=1)
        gradient = np.einsum("gi,gip->gp", levels, matrix) / (len(data) * mean[:, None])
        interval_center = np.log(mean)
    else:
        mean = linear.mean(axis=1)
        gradient = matrix.mean(axis=1)
        interval_center = mean
    covariance = fitted.cov_params().to_numpy()
    variance = np.einsum("gp,pq,gq->g", gradient, covariance, gradient)
    se = np.sqrt(np.maximum(variance, 0))
    critical = t.ppf(.975, data.release_date.nunique() - 1)
    lower, upper = interval_center - critical * se, interval_center + critical * se
    if family == "PPML":
        lower, upper = np.exp(lower), np.exp(upper)
    return pd.DataFrame({"venue": data.venue.iloc[0], "outcome": outcome,
                         "abs_surprise_sd": grid, "adjusted_mean": mean, "ci_low": lower,
                         "ci_high": upper, "n_events": len(data), "model": family})


def estimate(data, outcome, family, sample, controls="C(release) + C(year)", primary=False,
             term="abs_surprise_sd", curves=None):
    venue = data.venue.iloc[0] if len(data) else None
    data = data.dropna(subset=[outcome, term]).copy()
    clusters = data.release_date.nunique()
    result = {"sample": sample, "venue": venue, "term": term,
              "outcome": outcome, "model": family, "n_events": len(data), "n_date_clusters": clusters,
              "zero_outcomes": int(data[outcome].eq(0).sum()), "primary": primary}
    if clusters < 20 or data[outcome].nunique() < 2:
        return dict(result, status="insufficient sample or outcome variation")
    formula = f'Q("{outcome}") ~ {term} + {controls}'
    cov = {"groups": data.release_date}
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        if family == "PPML":
            fitted = smf.glm(formula, data, family=sm.families.Poisson()).fit(
                cov_type="cluster", cov_kwds=cov, use_t=True)
        else:
            fitted = smf.ols(formula, data).fit(cov_type="cluster", cov_kwds=cov, use_t=True)
    if fitted.nobs != len(data) or np.linalg.matrix_rank(fitted.model.exog) < fitted.model.exog.shape[1]:
        raise ValueError(f"Sample loss or rank-deficient regression for {result}")
    lo, hi = fitted.conf_int().loc[term]
    coef = fitted.params[term]
    if not np.isfinite([lo, hi, coef, fitted.pvalues[term]]).all() or not getattr(fitted, "converged", True):
        raise ValueError(f"Invalid estimate for {result}")
    if curves is not None:
        curves.append(adjusted_surprise_curve(fitted, data, family, outcome))
    effect, low, high = (100 * np.expm1([coef, lo, hi])) if family == "PPML" else (coef, lo, hi)
    return dict(result, status="ok", formula=formula, coefficient=coef, std_error=fitted.bse[term],
                p_value=fitted.pvalues[term], effect=effect, ci_low=low, ci_high=high,
                effect_unit="percent change in expected count" if family == "PPML" else "outcome units",
                warnings=" | ".join(sorted({str(w.message) for w in captured})))


def run_regressions(matched, curves=None):
    pmi = matched.loc[matched.release.isin(PMI)]
    rows = []
    outcomes = {"post_count_10us": "PPML", "markout_bps_200us": "OLS",
                "post_count_200us": "PPML", "post_count_100000us": "PPML",
                "gross_pnl_200us": "OLS", "markout_bps_10us": "OLS"}
    core = {"post_count_10us", "markout_bps_200us"}
    for venue, group in pmi.groupby("venue"):
        for outcome, family in outcomes.items():
            rows.append(estimate(group, outcome, family, "ISM main", primary=outcome in core,
                                 curves=curves if outcome in core else None))
        nfp = matched.loc[matched.venue.eq(venue) & matched.release.eq("NFP")]
        for sample, subset in [("ISM common release dates", group.loc[group.common_release]),
                               ("ISM with >=100 raw post records", group.loc[group.raw_reaction_records.ge(100)]),
                               ("NFP only", nfp)]:
            for outcome in sorted(core):
                rows.append(estimate(subset, outcome, outcomes[outcome], sample))
        # NFP has no observed positive 10-us counts in the present dataset.
        # Use 100 ms for the exploratory comparison across release families.
        rows.append(estimate(nfp, "post_count_100000us", "PPML", "NFP only"))
        both = pd.concat([group, nfp]).assign(is_nfp=lambda a: a.release.eq("NFP").astype(int))
        rows.append(estimate(both, "post_count_100000us", "PPML", "NFP versus ISM, year adjusted",
                             "C(year)", term="is_nfp"))
        rows.append(estimate(both, "post_count_100000us", "PPML", "NFP versus ISM, surprise adjusted",
                             "abs_surprise_sd + C(year)", term="is_nfp"))
        for outcome in ("pre_count_100000us", "post_minus_pre_count_100000us"):
            rows.append(estimate(group, outcome, "PPML" if outcome.startswith("pre_") else "OLS",
                                 "ISM pre-release and paired windows"))
        for outcome in ("post_count_10us", "post_count_200us", "markout_bps_200us"):
            rows.append(estimate(group, outcome, outcomes[outcome], "ISM adjusted for pre-release activity",
                                 "C(release) + C(year) + np.log1p(pre_count_100000us)"))
        for shift in SHIFTS_US:
            rows.append(estimate(group, f"shift_{shift:+d}us_count_10us", "PPML", "ISM release-time sensitivity"))
        for window in (5, 20, 100, 1000):
            rows.append(estimate(group, f"post_count_{window}us", "PPML", "ISM window sensitivity"))
    table = pd.DataFrame(rows)
    primary = table.primary & table.status.eq("ok")
    if primary.any():
        table.loc[primary, "p_holm_primary"] = multipletests(table.loc[primary, "p_value"], method="holm")[1]
    return table


def group_statistics(pmi, columns, bootstrap):
    rng = np.random.default_rng(20261120)
    rows = []
    for (venue, label), group in pmi.groupby(["venue", "surprise_group"], sort=True):
        for outcome in columns:
            by_date = group.groupby("release_date")[outcome].agg(["sum", "count"])
            sums = by_date["sum"].to_numpy()
            counts = by_date["count"].to_numpy()
            n = counts.sum()
            low = high = np.nan
            if bootstrap and n >= 2 and (counts > 0).sum() >= 2:
                draws = rng.integers(len(by_date), size=(BOOTSTRAP_DRAWS, len(by_date)))
                den = counts[draws].sum(axis=1)
                boot = sums[draws].sum(axis=1)[den > 0] / den[den > 0]
                low, high = np.quantile(boot, [.025, .975])
            rows.append({"venue": venue, "surprise_group": label, "outcome": outcome,
                         "group_events": len(group), "observed_outcomes": n,
                         "mean": sums.sum() / n if n else np.nan, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def timing_regressions(pmi, curves=None):
    rows = []
    core = {"arrival_by_10us_pct": "OLS", "positive_10us_count": "OLS",
            "early_10us_share_pct": "OLS", "early_minus_later_bps_200us": "OLS"}
    for _, group in pmi.groupby("venue"):
        for outcome, family in core.items():
            rows.append(estimate(group, outcome, family, "Fast arrival and early execution", primary=True,
                                 curves=curves if outcome == "early_minus_later_bps_200us" else None))
        for cutoff in FAST_THRESHOLDS_US:
            rows.append(estimate(group, f"arrival_by_{cutoff}us_pct", "OLS", "Fast threshold grid"))
        for lo, hi in TIMING_BANDS_US:
            count_sample, markout_sample = ("Late aggregate window", "Late aggregate window") if (
                lo, hi) == (200, 100000) else ("Disjoint count windows", "Disjoint markout windows")
            rows.append(estimate(group, f"count_{lo}_{hi}us", "PPML", count_sample))
            rows.append(estimate(group, f"markout_bps_{lo}_{hi}us", "OLS", markout_sample))
        for cutoff in (50, 100, 200, 500, 1000):
            for outcome in (f"markout_bps_{cutoff}us", f"early_minus_later_bps_{cutoff}us"):
                rows.append(estimate(group, outcome, "OLS", "Markout cutoff grid"))
        for outcome, family in [("arrival_by_10us_pct", "OLS"), ("post_count_10us", "PPML"),
                                ("markout_bps_200us", "OLS")]:
            rows.append(estimate(group, outcome, family, "Signed surprise at fixed magnitude",
                                 "abs_surprise_sd + C(release) + C(year)", term="signed_surprise_sd"))
        for sample, subset in [
            ("Common release dates", group.loc[group.common_release]),
            ("At least 100 raw reaction records", group.loc[group.raw_reaction_records.ge(100)]),
            ("Before 5 January 2024", group.loc[group.predates_validation_cutoff]),
            ("From 5 January 2024", group.loc[~group.predates_validation_cutoff]),
        ]:
            for outcome, family in core.items():
                rows.append(estimate(subset, outcome, family, sample))
        common = group.loc[group.common_release]
        for asset in ("equity", "government_bond"):
            rows.append(estimate(common, f"{asset}_count_10us", "PPML", "Common dates and contract category"))
            rows.append(estimate(common, f"{asset}_markout_bps_200us", "OLS", "Common dates and contract category"))
        for shift in TIMESTAMP_STRESS_US:
            for window in (10, 200):
                rows.append(estimate(group, f"shift_{shift:+d}us_arrival_{window}us_pct",
                                     "OLS", "Timestamp stress"))
            rows.append(estimate(group, f"shift_{shift:+d}us_markout_bps_200us", "OLS", "Timestamp stress"))
        for radius in TIMESTAMP_JITTER_US:
            for window in (10, 200):
                rows.append(estimate(group, f"jitter_{radius}us_arrival_{window}us_pct",
                                     "OLS", "Uniform event-level timestamp jitter"))
        for lo, hi in PRE_BANDS_US:
            for measure in ("trades", "notional"):
                rows.append(estimate(group, f"pre_{measure}_per_ms_{lo}_{hi}us", "OLS", "Pre-release rate"))
        for measure in ("trades", "notional"):
            rows.append(estimate(group, f"pre_near_minus_far_{measure}_per_ms", "OLS", "Pre-release rate change"))
    table = pd.DataFrame(rows)
    mask = table.primary & table.status.eq("ok")
    table.loc[mask, "p_holm_primary"] = multipletests(table.loc[mask, "p_value"], method="holm")[1]
    return table


def summarize_speed(pmi, matched):
    by_type = matched.groupby(["venue", "release"]).agg(
        events=("event", "size"),
        fast_events=("arrival_state_10us", lambda x: x.eq("Fast ≤10 µs").sum()),
        later_only_events=("arrival_state_10us", lambda x: x.eq("Later only").sum()),
        no_trade_events=("arrival_state_10us", lambda x: x.eq("No trade by 100 ms").sum()),
        first_trade_median_us=("first_post_us", "median"),
        arrival_by_200us_pct=("arrival_by_200us_pct", "mean"),
    ).reset_index()
    grouped = pmi.groupby(["venue", "surprise_group"]).agg(
        events=("event", "size"), fast_pct=("arrival_by_10us_pct", "mean"),
        later_only_pct=("arrival_state_10us", lambda x: 100 * x.eq("Later only").mean()),
        no_trade_pct=("arrival_state_10us", lambda x: 100 * x.eq("No trade by 100 ms").mean()),
        first_trade_median_us=("first_post_us", "median"),
        mean_fast_count_given_fast=("positive_10us_count", "mean"),
        mean_fast_count=("post_count_10us", "mean"),
    ).reset_index()
    return grouped, by_type


def surprise_bin_means(pmi):
    """Observed means at the average surprise among contributing events in each bin."""
    data = pmi.assign(surprise_bin=pd.cut(
        pmi.abs_surprise_sd, [*SURPRISE_BIN_STARTS, np.inf], right=False
    ))
    states = {
        "arrival_by_10us_pct": "Fast ≤10 µs",
        "later_only_pct": "Later only",
        "no_trade_by_100ms_pct": "No trade by 100 ms",
    }
    for column, state in states.items():
        data[column] = 100 * data.arrival_state_10us.eq(state)
    outcomes = ["post_count_10us", "markout_bps_200us", "early_minus_later_bps_200us", *states]
    long = data.melt(id_vars=["venue", "surprise_bin", "abs_surprise_sd"], value_vars=outcomes,
                     var_name="outcome", value_name="observed").dropna(subset=["observed"])
    bins = long.groupby(["venue", "outcome", "surprise_bin"], observed=True).agg(
        mean_surprise_sd=("abs_surprise_sd", "mean"),
        observed_mean=("observed", "mean"),
        n_events=("observed", "size"),
    ).reset_index()
    bins["bin_start_sd"] = bins.surprise_bin.map(lambda b: b.left).astype(float)
    bins["bin_end_sd"] = bins.surprise_bin.map(lambda b: b.right).astype(float)
    return bins.drop(columns="surprise_bin")


# 5. Assemble the exports. The plot-only branch bypasses all data and model code.

def run_analysis(event_dir, release_dir, output):
    """Build the event panel, estimate the regressions, and export tables and figures."""
    output.mkdir(parents=True, exist_ok=True)
    releases = load_releases(release_dir)
    calendar = nfp_calendar()
    merged, scales, limits = match_surprises(load_event_outcomes(event_dir), releases, calendar)
    usable = merged.loc[merged.merge_status.eq("matched")].copy()
    pmi = usable.loc[usable.release.isin(PMI)]
    curves = []
    regressions = run_regressions(usable, curves)
    timing_models = timing_regressions(pmi, curves)
    surprise_curves = pd.concat(curves, ignore_index=True)
    surprise_bins = surprise_bin_means(pmi)
    speed_groups, speed_by_type = summarize_speed(pmi, usable)
    timing_columns = ([f"arrival_by_{w}us_pct" for w in FAST_THRESHOLDS_US]
                      + ["positive_10us_count", "early_10us_share_pct", "early_200us_share_pct"]
                      + [f"markout_bps_{lo}_{hi}us" for lo, hi in TIMING_BANDS_US]
                      + [f"early_minus_later_bps_{w}us" for w in (50, 100, 200, 500, 1000)]
                      + [f"pre_{metric}_per_ms_{lo}_{hi}us"
                         for lo, hi in PRE_BANDS_US for metric in ("trades", "notional")]
                      + [f"pre_near_minus_far_{metric}_per_ms" for metric in ("trades", "notional")])
    timing_groups = group_statistics(pmi, timing_columns, True)
    groups = group_statistics(pmi, ["post_count_10us", "post_count_200us", "markout_bps_200us",
                                    "gross_pnl_200us", "pre_count_100000us", "post_count_100000us"], True)
    profiles = group_statistics(pmi, [f"{period}_count_{w}us" for period in ("pre", "post") for w in WINDOWS], False)
    coverage = (merged.groupby(["venue", "release", "merge_status"]).size().rename("events").reset_index())
    type_summary = (usable.groupby(["venue", "release"]).agg(
        events=("event", "size"), nonzero_surprises=("verified_surprise", lambda s: s.ne(0).sum()),
        mean_abs_surprise=("abs_surprise_raw", "mean"), mean_early_trades=("post_count_10us", "mean"),
        mean_pre_trades=("pre_count_100000us", "mean"), mean_post_trades=("post_count_100000us", "mean"),
        n_with_markout=("markout_bps_200us", "count"), mean_markout_bps=("markout_bps_200us", "mean"))
        .reset_index())
    f = usable.loc[usable.release.eq("FOMC")].copy()
    fomc_summary = (f.assign(rate_surprise=f.verified_surprise.ne(0)).groupby(["venue", "rate_surprise"])
                    .agg(events=("event", "size"), mean_early_trades=("post_count_10us", "mean"),
                         mean_pre_trades=("pre_count_100000us", "mean"),
                         n_with_markout=("markout_bps_200us", "count"),
                         mean_markout_bps=("markout_bps_200us", "mean")).reset_index())
    files = {
        "event_surprise_panel": merged, "merge_coverage": coverage,
        "unmatched_events": merged.loc[~merged.merge_status.eq("matched"),
                                        ["venue", "event", "release", "release_date", "join_key", "source_date",
                                         "official_release_date", "release_calendar_url", "merge_status"]],
        "release_source_values": releases, "nfp_official_schedule": calendar,
        "surprise_scales": scales.reset_index(), "surprise_group_summary": groups,
        "timing_profiles": profiles, "regressions": regressions,
        "release_type_summary": type_summary, "fomc_rate_surprise_descriptive": fomc_summary,
        "timing_regressions": timing_models, "timing_group_summary": timing_groups,
        "fast_slow_by_surprise": speed_groups, "fast_slow_by_release_type": speed_by_type,
        "surprise_response_curves": surprise_curves, "surprise_response_bins": surprise_bins,
    }
    for name, table in files.items():
        table.to_csv(output / f"{name}.csv", index=False, date_format="%Y-%m-%d")
    inputs = [release_dir / names[0] for names in SERIES.values()]
    inputs += [event_dir / filename for filename, _ in VENUE_FILES.values()]
    metadata = {
        "input_sha256": {
            str(p.relative_to(settings.PROJECT_DIR) if p.is_relative_to(settings.PROJECT_DIR) else p):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs
        },
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "module_sha256": {
            Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (settings, plots)
        },
        "calendar_sources": {"NFP": BLS_ARCHIVE, "ISM": ISM_CALENDAR},
        "records_total": len(merged), "matched_venue_events": len(usable),
        "primary_ism_venue_events": len(pmi), "primary_ism_unique_releases": int(pmi.event.nunique()),
        "pmi_absolute_surprise_tertile_cutoffs_points": limits,
        "surprise_curve_display_quantiles": CURVE_QUANTILES,
        "surprise_bin_lower_edges_sd": SURPRISE_BIN_STARTS,
        "bootstrap_draws": BOOTSTRAP_DRAWS, "windows_us": WINDOWS,
        "fast_thresholds_us": FAST_THRESHOLDS_US, "timing_bands_us": TIMING_BANDS_US,
        "pre_bands_us": PRE_BANDS_US, "timestamp_stress_us": TIMESTAMP_STRESS_US,
        "timestamp_jitter_radius_us": TIMESTAMP_JITTER_US,
        "contract_groups": {"EUREX equity": sorted(EUREX_EQUITY), "EUREX government bond": sorted(EUREX_GOVT),
                            "CME equity": sorted(CME_EQUITY), "CME government bond": sorted(TREASURIES)},
        "spread_available": False, "has_pre_release_trades": True,
        "covered_currencies": {"EUREX": "EUR trades only for markout", "CME": "USD"},
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    plots.draw_figures(output, files)
    print(coverage.to_string(index=False))
    print(regressions.loc[regressions.primary, ["venue", "outcome", "n_events", "effect",
                                               "ci_low", "ci_high", "p_holm_primary"]].to_string(index=False))
    print(f"Results saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-dir", type=Path, help="Folder containing the two venue trade pickles.")
    parser.add_argument("--release-dir", type=Path, help="Folder containing the release survey exports.")
    parser.add_argument("--output", type=Path, help="Destination for full results or redrawn figures.")
    parser.add_argument("--plots-only", action="store_true", help="Draw figures from saved CSVs.")
    parser.add_argument("--results-dir", type=Path, help="Saved CSV folder for --plots-only.")
    args = parser.parse_args()

    if args.plots_only:
        if args.event_dir or args.release_dir:
            parser.error("--event-dir and --release-dir apply to a full analysis.")
        source = (args.results_dir or settings.RESULTS_DIR).resolve()
        output = (args.output or source / "figures_custom").resolve()
        plots.redraw_saved_figures(source, output)
        print(f"Figures saved to {output}")
        return
    if args.results_dir:
        parser.error("--results-dir requires --plots-only.")
    run_analysis((args.event_dir or settings.EVENT_DATA_DIR).resolve(),
                 (args.release_dir or settings.RELEASE_DATA_DIR).resolve(),
                 (args.output or settings.RESULTS_DIR).resolve())


if __name__ == "__main__":
    main()
