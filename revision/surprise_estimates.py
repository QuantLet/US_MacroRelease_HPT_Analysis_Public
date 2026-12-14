"""Estimate surprise associations across the observed reaction windows."""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from reaction_data import BROAD_GROUPS, NATIVE, group_metrics
from release_surprise_settings import PMI


CONTROLS = "C(release) + C(year)"
PRIMARY = {
    "notional_200us_m": ("PPML", "% change in expected notional"),
    "markout_200us_bps": ("OLS", "basis points"),
    "arrival_10us_pct": ("OLS", "percentage points"),
    "log_first_capped_100ms": ("OLS", "% change in geometric capped delay"),
}


def make_event_panel(windows):
    """Put the same events on both sides of all financial and timing comparisons."""
    output = []
    for (venue, scope), data in windows.groupby(["venue", "scope"], sort=False):
        timing = data.loc[data.currency.eq("ALL")]
        index = timing.loc[timing.window.eq("post_100ms")].set_index("event_id")
        panel = index[["venue", "scope", "event", "release", "release_date", "year", "common_release",
                       "merge_status", "verified_surprise", "abs_surprise_sd", "signed_surprise_sd",
                       "surprise_group", "raw_reaction_records"]].copy()
        panel["arrival_10us_pct"] = 100 * (timing.loc[timing.window.eq("post_10us")]
                                           .set_index("event_id").trade_count.gt(0))
        panel["first_delay_us"] = index.min_delay_us
        panel["median_delay_us"] = index.median_delay_us
        panel["p90_delay_us"] = index.p90_delay_us
        panel["first_capped_100ms_us"] = index.min_delay_us.fillna(100_000)
        for key in ("first_capped_100ms", "first_delay", "median_delay", "p90_delay"):
            panel[f"log_{key}"] = np.log(panel[f"{key}_us"])
        panel["post_100ms_count"] = index.trade_count
        for name, data_in_window in timing.groupby("window", sort=False):
            panel[f"{name}_count"] = data_in_window.set_index("event_id").trade_count
        local = data.loc[data.currency.eq(NATIVE[venue])]
        financial = {}
        for name, window in local.groupby("window", sort=False):
            window = window.set_index("event_id")
            financial[f"{name}_notional_m"] = window.notional / 1e6
            financial[f"{name}_markout_bps"] = window.markout_bps
            financial[f"{name}_markout_bps_complete"] = window.markout_bps_complete
            financial[f"{name}_gross_pnl_complete_k"] = window.gross_pnl_complete / 1000
            financial[f"{name}_notional_rows"] = window.notional_rows
            financial[f"{name}_mark_rows"] = window.mark_rows
        panel = panel.join(pd.DataFrame(financial))
        panel["notional_200us_m"] = panel.post_200us_notional_m
        panel["markout_200us_bps"] = panel.post_200us_markout_bps
        panel["markout_200us_bps_complete"] = panel.post_200us_markout_bps_complete
        panel["early_mark_complete_pct"] = (
            100 * panel.post_200us_mark_rows.eq(panel.post_200us_notional_rows)
        ).where(panel.post_200us_notional_rows.gt(0))
        panel["early_minus_late_markout_bps"] = panel.markout_200us_bps - (
            data.loc[data.currency.eq(NATIVE[venue]) & data.window.isin(
                ["post_200us_1ms", "post_1_10ms", "post_10_100ms"])]
            .groupby("event_id")[["gross_pnl_observed", "mark_notional"]].sum()
            .pipe(lambda d: 1e4 * d.gross_pnl_observed / d.mark_notional.where(d.mark_notional.gt(0))))
        panel["post_minus_pre_notional_m"] = panel.post_100ms_notional_m - panel.pre_100ms_notional_m
        panel["post_minus_pre_count"] = panel.post_100ms_count - panel.pre_100ms_count
        panel["pre_near_minus_far_notional_m_per_ms"] = (
            panel.pre_10ms_notional_m / 10
            - (panel.pre_10_50ms_notional_m + panel.pre_50_100ms_notional_m) / 90
        )
        panel["pre_near_minus_far_count_per_ms"] = (
            panel.pre_10ms_count / 10 - (panel.pre_10_50ms_count + panel.pre_50_100ms_count) / 90
        )
        panel["positive_surprise_sd"] = panel.signed_surprise_sd.clip(lower=0)
        panel["negative_surprise_sd"] = -panel.signed_surprise_sd.clip(upper=0)
        output.append(panel.reset_index())
    return pd.concat(output, ignore_index=True)


def estimate(data, outcome, family, label, *, term="abs_surprise_sd", controls=CONTROLS, unit=None):
    sample = data.dropna(subset=[outcome, term]).copy()
    n_eligible = len(sample)
    if family == "PPML" and (sample[outcome] < 0).any():
        raise ValueError(f"PPML outcome is negative: {outcome}")
    if family == "PPML":
        # A fixed-effect level with an all-zero outcome has a limit of minus infinity.
        while len(sample):
            keep = np.ones(len(sample), dtype=bool)
            for name in ("release", "year"):
                if f"C({name})" not in controls:
                    continue
                keep &= sample.groupby(name)[outcome].transform("sum").gt(0).to_numpy()
            if keep.all():
                break
            sample = sample.loc[keep].copy()
    n_clusters = sample.release_date.nunique()
    transformed = family == "PPML" or (
        outcome.startswith("log_") and label != "paired venue difference"
    )
    if unit is None:
        unit = ("% change in expected outcome" if family == "PPML" else
                "% change in geometric delay" if transformed else "outcome units")
    result = dict(sample=label, venue=data.venue.iloc[0] if len(data) else None,
                  scope=data.scope.iloc[0] if len(data) else None, outcome=outcome,
                  term=term, model=family, events_available=len(data), events_with_outcome=n_eligible,
                  zero_fe_removed=n_eligible-len(sample), events_used=len(sample),
                  date_clusters=n_clusters, zero_outcomes=int(sample[outcome].eq(0).sum()),
                  unit=unit)
    if n_clusters < 20 or sample[outcome].nunique() < 2 or sample[term].nunique() < 2:
        return dict(result, status="insufficient sample or variation")
    if family == "PPML" and sample[outcome].gt(0).sum() < 10:
        return dict(result, status="fewer than 10 positive outcomes")

    formula = f'Q("{outcome}") ~ {term} + {controls}'
    kwargs = {"cov_type": "cluster", "cov_kwds": {"groups": sample.release_date}, "use_t": True}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = (smf.glm(formula, sample, family=sm.families.Poisson())
                 if family == "PPML" else smf.ols(formula, sample))
        if len(model.endog) != len(sample) or np.linalg.matrix_rank(model.exog) != model.exog.shape[1]:
            return dict(result, status="rank-deficient or incomplete design", formula=formula)
        try:
            fitted = model.fit(**kwargs)
        except (ValueError, np.linalg.LinAlgError) as error:
            return dict(result, status=f"fit failed: {error}", formula=formula)
    coefficient = fitted.params[term]
    low, high = fitted.conf_int().loc[term]
    p_value = fitted.pvalues[term]
    if not (getattr(fitted, "converged", True) and np.isfinite([coefficient, low, high, p_value]).all()):
        return dict(result, status="nonfinite or nonconverged", formula=formula)
    effect, ci_low, ci_high = [coefficient, low, high]
    if transformed:
        effect, ci_low, ci_high = 100 * np.expm1([effect, ci_low, ci_high])
    return dict(result, status="ok", formula=formula, coefficient=coefficient,
                effect=effect, ci_low=ci_low, ci_high=ci_high, p_value=p_value,
                fit_warnings=" | ".join(sorted({str(w.message) for w in caught})))


def holm(results):
    results["holm_p"] = np.nan
    use = results.status.eq("ok")
    if use.any():
        results.loc[use, "holm_p"] = multipletests(results.loc[use, "p_value"], method="holm")[1]
    return results


def analyze_surprise(panel, stress):
    pmi = panel.loc[panel.release.isin(PMI) & panel.merge_status.eq("matched")]
    base = pmi.loc[pmi.scope.eq("all")]
    checks = [("post_10us_count", "PPML"), ("post_100ms_count", "PPML"),
              ("log_first_delay", "OLS"), ("log_median_delay", "OLS"), ("log_p90_delay", "OLS"),
              ("markout_200us_bps_complete", "OLS"), ("early_minus_late_markout_bps", "OLS"),
              ("early_mark_complete_pct", "OLS")]
    for w in ("post_10us", "post_1ms", "post_10ms", "post_100ms", "pre_100ms",
              "pre_10ms", "pre_10_50ms", "pre_50_100ms"):
        checks.extend([(f"{w}_notional_m", "PPML"), (f"{w}_markout_bps", "OLS")])
    for w in ("post_10_200us", "post_200us_1ms", "post_1_10ms", "post_10_100ms"):
        checks.extend([(f"{w}_notional_m", "PPML"), (f"{w}_markout_bps", "OLS")])
    checks.extend((name, "OLS") for name in (
        "post_200us_gross_pnl_complete_k", "post_100ms_gross_pnl_complete_k",
        "post_minus_pre_notional_m", "post_minus_pre_count",
        "pre_near_minus_far_notional_m_per_ms", "pre_near_minus_far_count_per_ms",
    ))
    primary, secondary, paired, prepost = [], [], [], []
    for _, data in base.groupby("venue"):
        complete = data.loc[data.raw_reaction_records.ge(100)]
        common = data.loc[data.common_release.eq(True)]
        for outcome, (family, unit) in PRIMARY.items():
            primary.append(estimate(data, outcome, family, "all matched ISM", unit=unit))
            for label, subset in (("common ISM dates", common), ("at least 100 raw reactions", complete),
                                  ("absolute surprise below 1.5 SD", data.loc[data.abs_surprise_sd.lt(1.5)]),
                                  *((series, data.loc[data.release.eq(series)]) for series in PMI)):
                secondary.append(estimate(subset, outcome, family, label, unit=unit))
            for term, other in (("positive_surprise_sd", "negative_surprise_sd"),
                                ("negative_surprise_sd", "positive_surprise_sd")):
                secondary.append(estimate(data, outcome, family, "separate signed slopes", term=term,
                                          controls=f"{CONTROLS} + {other}", unit=unit))
        for name, family in checks:
            unit = ("% change in expected outcome" if family == "PPML" else
                    "% change in geometric delay" if name.startswith("log_") else "outcome units")
            secondary.append(estimate(data, name, family, "all matched ISM", unit=unit))
        for outcome, pre, post in (
            ("trade count", "pre_100ms_count", "post_100ms_count"),
            ("native notional millions", "pre_100ms_notional_m", "post_100ms_notional_m"),
            ("gross markout basis points", "pre_100ms_markout_bps", "post_100ms_markout_bps"),
        ):
            both = data[[pre, post]].dropna()
            difference = (both[post] - both[pre]).to_numpy()
            rng = np.random.default_rng(951)
            boot = rng.choice(difference, (5000, len(difference))).mean(axis=1)
            prepost.append({"venue": data.venue.iloc[0], "outcome": outcome, "events": len(both),
                            "mean_pre": both[pre].mean(), "mean_post": both[post].mean(),
                            "post_minus_pre_mean": difference.mean(),
                            "ci_low": np.quantile(boot, .025), "ci_high": np.quantile(boot, .975)})

    for (venue, scope), data in pmi.loc[pmi.scope.isin(BROAD_GROUPS) & pmi.common_release.eq(True)].groupby(
        ["venue", "scope"]
    ):
        for outcome, (family, unit) in PRIMARY.items():
            paired.append(estimate(data, outcome, family, "common ISM dates", unit=unit))

    for scope, data in pmi.loc[pmi.common_release.eq(True)].groupby("scope"):
        for outcome, unit in (("arrival_10us_pct", "percentage points"),
                              ("log_first_capped_100ms", "log-microsecond difference"),
                              ("markout_200us_bps", "basis points")):
            difference = data.pivot(index=["event", "release_date", "release", "year", "abs_surprise_sd"],
                                    columns="venue", values=outcome).reset_index()
            difference[outcome] = difference.CME - difference.EUREX
            difference = difference.assign(venue="CME minus EUREX", scope=scope)
            paired.append(estimate(difference, outcome, "OLS", "paired venue difference", unit=unit))

    nfp = panel.loc[panel.scope.eq("all") & panel.release.eq("NFP") & panel.merge_status.eq("matched")]
    for _, data in nfp.groupby("venue"):
        outcomes = (("post_100ms_count", "PPML"), ("post_100ms_notional_m", "PPML"),
                    ("post_100ms_markout_bps", "OLS"), ("log_first_capped_100ms", "OLS"))
        for outcome, family in outcomes:
            for label, subset in (("calendar-matched NFP", data),
                                  ("calendar-matched NFP without 2020", data.loc[data.year.ne(2020)])):
                secondary.append(estimate(subset, outcome, family, label))

    stress = stress.loc[stress.release.isin(PMI) & stress.merge_status.eq("matched")].copy()
    stress["notional_200us_m"] = stress.notional / 1e6
    stress["scope"] = "all"
    shifts = []
    for (venue, shift), data in stress.groupby(["venue", "shift_us"]):
        for outcome, family in (("arrival_10us_pct", "OLS"), ("notional_200us_m", "PPML"), ("markout_bps", "OLS")):
            shifts.append(dict(estimate(data, outcome, family, "shifted recorded release time"), shift_us=shift))

    summary = []
    supported = panel.loc[panel.scope.eq("all") & panel.merge_status.eq("matched")].copy()
    supported["signed_group"] = np.select([supported.verified_surprise.gt(0), supported.verified_surprise.lt(0)],
                                          ["positive", "negative"], default="zero")
    for by, data in (("ISM magnitude tertile", base), ("signed surprise", supported)):
        column = "surprise_group" if by.startswith("ISM") else "signed_group"
        fields = ["venue", "release", column]
        for key, group in data.groupby(fields):
            for outcome in ("post_10us_count", "arrival_10us_pct", "first_delay_us", "first_capped_100ms_us",
                            "post_200us_notional_m", "post_200us_markout_bps",
                            "post_100ms_count", "post_100ms_notional_m", "post_100ms_markout_bps"):
                values = group[outcome].dropna()
                summary.append(dict(zip(fields[:2], key[:2]), grouping=by, group=key[2], outcome=outcome,
                                    events=len(group), nonmissing=len(values), mean=values.mean(),
                                    median=values.median()))
    return {"primary_surprise_estimates": holm(pd.DataFrame(primary)),
            "surprise_sensitivity": pd.DataFrame(secondary), "common_product_estimates": pd.DataFrame(paired),
            "pre_post_matched": pd.DataFrame(prepost), "timestamp_stress": pd.DataFrame(shifts),
            "surprise_descriptives": pd.DataFrame(summary)}


def currency_and_release_comparisons(windows, panel):
    by_currency = windows.loc[
        windows.scope.eq("all") & windows.release.isin(PMI) & windows.merge_status.eq("matched")
        & windows.currency.ne("ALL") & windows.window.isin(["post_200us", "post_100ms", "pre_100ms"])
    ].copy()
    by_currency["notional_m"] = by_currency.notional / 1e6
    money, release_types = [], []
    for (venue, currency, window), data in by_currency.groupby(["venue", "currency", "window"]):
        for outcome, family in (("notional_m", "PPML"), ("markout_bps", "OLS")):
            money.append(dict(estimate(data, outcome, family, "all matched ISM", unit=(
                "% change in expected notional" if family == "PPML" else "basis points")),
                currency=currency, window=window, events_with_trades=int(data.trade_count.gt(0).sum()),
                trades=data.trade_count.sum(), valid_marks=data.mark_rows.sum()))

    combined = panel.loc[
        panel.scope.eq("all") & panel.merge_status.eq("matched") & panel.release.isin([*PMI, "NFP"])
    ].assign(is_nfp=lambda d: d.release.eq("NFP").astype(int))
    for venue, data in combined.groupby("venue"):
        for outcome, family in (("post_100ms_count", "PPML"), ("post_100ms_notional_m", "PPML"),
                                ("post_100ms_markout_bps", "OLS"), ("log_first_capped_100ms", "OLS")):
            for description, rhs in (("ISM versus NFP, year controls", "C(year)"),
                                     ("ISM versus NFP, year and surprise controls", "C(year) + abs_surprise_sd")):
                release_types.append(estimate(data, outcome, family, description, term="is_nfp", controls=rhs))
    return {"currency_surprise_estimates": pd.DataFrame(money),
            "release_type_comparison": pd.DataFrame(release_types)}


def early_window_review(events, trades):
    """Compare markouts before and after common and original first cutoffs."""
    pmi = events.loc[events.release.isin(PMI) & events.merge_status.eq("matched")]
    cutoff_rows, checks = [], []
    for venue, sample in pmi.groupby("venue"):
        source = trades.loc[trades.event_id.isin(sample.event_id) & trades.delay_ns.gt(0)
                            & trades.delay_ns.le(100_000_000)]
        usd_eur = source.loc[source.currency.eq(NATIVE[venue])]
        index = pd.Index(sample.event_id, name="event_id")
        for cutoff in (2.5, 5, 10, 18, 50, 100, 200, 500, 1000):
            first = group_metrics(usd_eur.loc[usd_eur.delay_ns.le(cutoff * 1000)], index)
            later = group_metrics(usd_eur.loc[usd_eur.delay_ns.gt(cutoff * 1000)], index)
            compare = sample.merge(first[["event_id", "markout_bps"]].rename(
                columns={"markout_bps": "early_markout_bps"}), on="event_id", validate="one_to_one")
            compare = compare.merge(later[["event_id", "markout_bps"]].rename(
                columns={"markout_bps": "late_markout_bps"}), on="event_id", validate="one_to_one")
            compare["early_minus_later_bps"] = compare.early_markout_bps - compare.late_markout_bps
            compare["scope"] = "all"
            checks.append(dict(estimate(compare, "early_minus_later_bps", "OLS", "all matched ISM",
                                        unit="basis points"), cutoff_us=cutoff))
            for window, frame in (("up to cutoff", first), ("after cutoff through 100 ms", later)):
                observed = frame.markout_bps.dropna()
                total_marked = frame.mark_notional.sum()
                cutoff_rows.append(dict(
                    venue=venue, currency=NATIVE[venue], cutoff_us=cutoff, entry_window=window,
                    total_announcements=len(sample), announcements_with_markout=len(observed),
                    notional=frame.notional.sum(), mark_notional=total_marked,
                    observed_gross_pnl=frame.gross_pnl_observed.sum(),
                    pooled_markout_bps=1e4 * frame.gross_pnl_observed.sum() / total_marked if total_marked else np.nan,
                    announcement_mean_markout_bps=observed.mean(), announcement_sd_markout_bps=observed.std(),
                ))

        cleaned = source.loc[~source.identical_fields_after_first & source.delay_ns.le(200_000)]
        dedup = sample.merge(group_metrics(cleaned.loc[cleaned.currency.eq(NATIVE[venue])], index),
                             on="event_id", validate="one_to_one").assign(scope="all")
        dedup["notional_m"] = dedup.notional / 1e6
        for outcome, family in (("notional_m", "PPML"), ("markout_bps", "OLS")):
            checks.append(dict(estimate(dedup, outcome, family, "drop identical-field repeats"), cutoff_us=200))
    return {"early_cutoff_markout_levels": pd.DataFrame(cutoff_rows),
            "early_cutoff_surprise_estimates": pd.DataFrame(checks)}
