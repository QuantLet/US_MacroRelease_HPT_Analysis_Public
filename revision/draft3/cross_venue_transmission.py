"""Reconstruct the transmission results from authorized Draft 3 intermediates."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, hypergeom

NS_PER_MS = 1_000_000
KEYS = ["event", "product", "contract_id"]
HORIZONS = (1, 5, 10, 30)
WINDOWS = ((10, 27, 37), (10, 37, 47), (10, 47, 57), (1, 37, 47), (5, 37, 47), (30, 37, 47))
SEED = 20261214


def load_sample(ledger, event_index, fx):
    events = pd.read_csv(event_index)
    events = events.loc[events.common & events.release.str.startswith("ISM")]
    if events.event.nunique() != 142 or not events.groupby("event").venue.nunique().eq(2).all():
        raise ValueError("The event index must contain the 142 common Draft 3 ISM releases.")
    trades = pd.read_csv(ledger, low_memory=False)
    trades = trades.loc[trades.event_id.isin(events.event_id)].copy()
    trades["eur_notional"] = trades.notional
    rates = pd.read_csv(fx).set_index("Date").sort_index()
    for currency in trades.currency.dropna().unique():
        if currency != "EUR":
            mask = trades.currency.eq(currency)
            conversion = rates[currency].dropna().reindex(trades.loc[mask, "release_date"], method="ffill")
            if conversion.isna().any() or conversion.le(0).any():
                raise ValueError(f"Missing or invalid FX rate for {currency}.")
            trades.loc[mask, "eur_notional"] /= conversion.to_numpy()
    cme = trades.loc[trades.venue.eq("CME") & trades.contract_id.notna()
                     & trades.entry_price.gt(0) & trades.entry_price.lt(np.inf)
                     & trades.quantity.gt(0) & trades.quantity.lt(np.inf)]
    equity = trades.loc[trades.venue.eq("EUREX") & trades.product_group.eq("equity")]
    return events, cme, equity


def price_tape(trades):
    """Use one volume-weighted price per contract and exact timestamp."""
    labeled = trades.assign(weighted_price=trades.entry_price * trades.quantity)
    tape = (labeled.groupby(KEYS + ["delay_ns"])[["weighted_price", "quantity"]]
            .sum().reset_index().sort_values("delay_ns"))
    return tape.assign(price=tape.weighted_price / tape.quantity)


def equity_returns(cme, tape):
    rank = cme.groupby(KEYS).size().rename("executions").reset_index()
    main = (rank.sort_values(["executions", "contract_id"], ascending=[False, True])
            .drop_duplicates(["event", "product"]))
    tape = tape.merge(main[KEYS], on=KEYS, how="inner", validate="many_to_one")
    before = tape.loc[tape.delay_ns.lt(0)].groupby(KEYS).price.last()
    changes = {}
    for h in HORIZONS:
        after = tape.loc[tape.delay_ns.gt(0) & tape.delay_ns.le(h * NS_PER_MS)].groupby(KEYS).price.last()
        changes[h] = np.log(after / before).groupby("event").mean().rename("cme_return")
    return changes


def flow_sign(equity, low, high, weight):
    part = equity.loc[equity.delay_ns.gt(low * NS_PER_MS) & equity.delay_ns.le(high * NS_PER_MS)]
    signed = part[weight] * part.side.map({1: 1, 2: -1})
    sign = np.sign(signed.groupby(part.event).sum(min_count=1))
    return sign, part.groupby("event").size()


def conditional_direction_p(sample):
    """Hold both sign margins fixed within ISM series and surprise direction."""
    distribution = np.array([1.0])
    for _, group in sample.groupby(["release", "surprise_sign"], dropna=False):
        n = len(group)
        cme_up, eurex_up = group.cme.gt(0).sum(), group.late.gt(0).sum()
        both_up = np.arange(max(0, cme_up + eurex_up - n), min(cme_up, eurex_up) + 1)
        support = n - cme_up - eurex_up + 2 * both_up
        probabilities = np.zeros(n + 1)
        probabilities[support] = hypergeom.pmf(both_up, n, cme_up, eurex_up)
        distribution = np.convolve(distribution, probabilities)
    return distribution[int(sample.cme.eq(sample.late).sum()):].sum()


def direction_table(returns, equity, announcements, weight):
    rows = []
    early, early_n = flow_sign(equity, 0, 10, weight)
    for h, low, high in WINDOWS:
        late, _ = flow_sign(equity, low, high, weight)
        frame = pd.concat({"cme": np.sign(returns[h]), "late": late, "early": early,
                           "early_n": early_n}, axis=1)
        valid = frame.cme.isin((-1, 1)) & frame.late.isin((-1, 1))
        frame = frame.loc[valid].join(announcements, validate="one_to_one")
        agree = frame.cme.eq(frame.late)
        opposite = frame.early.mul(frame.cme).lt(0)
        absent = frame.early_n.isna()
        total, matching = len(frame), int(agree.sum())
        subset_n, subset_matches = int(opposite.sum()), int(agree[opposite].sum())
        rows.append({
            "eurex_notional": weight, "cme_horizon_ms": h, "eurex_start_ms": low, "eurex_end_ms": high,
            "all_agree": matching, "all_dates": total,
            "all_binomial_p": binomtest(matching, total, alternative="greater").pvalue,
            "all_stratified_p": conditional_direction_p(frame),
            "opposite_agree": subset_matches, "opposite_dates": subset_n,
            "opposite_binomial_p": binomtest(subset_matches, subset_n).pvalue if subset_n else np.nan,
            "no_early_eurex_agree": int(agree[absent].sum()), "no_early_eurex_dates": int(absent.sum()),
        })
    return rows


def price_change_times(tape, use_pre_release_anchor):
    if not use_pre_release_anchor:
        tape = tape.loc[tape.delay_ns.gt(0)]
    changes = tape.groupby(KEYS, sort=False).price.diff()
    changes = tape.loc[changes.notna() & changes.ne(0) & tape.delay_ns.gt(0)
                       & tape.delay_ns.le(10 * NS_PER_MS)]
    return changes.groupby("event").delay_ns.apply(lambda v: v.to_numpy()).to_dict()


def lag_histograms(eurex_times, cme_times):
    """Count all execution/change pairs in one-ms bins, with exact ns boundaries."""
    n = len(eurex_times)
    hist = np.empty((n, n, 60), dtype=np.int32)
    for i, t_eurex in enumerate(eurex_times):
        for j, t_cme in enumerate(cme_times):
            lags = (t_eurex[:, None] - t_cme).ravel()
            keep = lags[(lags > 0) & (lags <= 60 * NS_PER_MS)]
            hist[i, j] = np.bincount((keep - 1) // NS_PER_MS, minlength=60)
    return hist


def rolling_sums(bins):
    total = np.column_stack((np.zeros(len(bins)), bins.cumsum(axis=1)))
    return total[:, 10:] - total[:, :-10]


def permutation_windows(hist, permutations, groups=None):
    """Draw date permutations, with optional exchangeability groups.

    With groups, allow fixed points so the observed pairing is in the
    permutation group. Without groups, use the cross-date-only benchmark.
    """
    if len(hist) < 2:
        raise ValueError("The lag permutation test needs at least two eligible release dates.")
    diag = np.arange(len(hist))
    rng = np.random.default_rng(SEED)
    null = np.empty((permutations, hist.shape[2]))
    blocks = [] if groups is None else [np.flatnonzero(groups == g) for g in np.unique(groups)]
    pos = 0
    while pos < permutations:
        candidates = np.broadcast_to(diag, (min(256, permutations - pos), len(diag)))
        if groups is None:
            shuffled = rng.permuted(np.broadcast_to(diag, (256, len(diag))), axis=1)
            shuffled = shuffled[(shuffled != diag).all(axis=1)][:len(candidates)]
        else:
            shuffled = candidates.copy()
            for block in blocks:
                shuffled[:, block] = rng.permuted(candidates[:, block], axis=1)
        null[pos:pos + len(shuffled)] = hist[diag, shuffled].sum(axis=1)
        pos += len(shuffled)
    same = hist[diag, diag].sum(axis=0, keepdims=True)
    return same, null


def test_lag_weights(hist, permutations, weighting, groups=None):
    if weighting == "equal_date":
        total = hist.sum(axis=2, keepdims=True)
        date_shares = hist / np.maximum(total, 1)
        shares_and_coverage = np.concatenate((date_shares, total > 0), axis=2)
        same, null = permutation_windows(shares_and_coverage, permutations, groups)
        same, null = same[:, :-1] / same[:, -1:], null[:, :-1] / null[:, -1:]
    else:
        same, null = permutation_windows(hist, permutations, groups)
        same, null = same / same.sum(axis=1, keepdims=True), null / null.sum(axis=1, keepdims=True)
    same, null = rolling_sums(same)[0], rolling_sums(null)
    mean = null.mean(axis=0)
    calibration = np.vstack((same, null)) if groups is not None else null
    center, standard_deviation = calibration.mean(axis=0), calibration.std(axis=0)
    z = (same - center) / standard_deviation
    scanned = ((null - center) / standard_deviation).max(axis=1)
    w = 35
    return {
        "weighting": weighting, "eurex_cme_dates": len(hist),
        "same_date_share_35_45": same[w], "null_share_35_45": mean[w],
        "relative_excess_35_45_pct": 100 * (same[w] / mean[w] - 1),
        "one_sided_p_35_45": (1 + (null[:, w] >= same[w] - 1e-12).sum()) / (len(null) + 1),
        "max_test_adjusted_p": (1 + (scanned >= z.max() - 1e-12).sum()) / (len(null) + 1),
        "strongest_window_start_ms": int(z.argmax()),
        "strongest_window_end_ms": int(z.argmax()) + 10, "permutations": len(null), "seed": SEED,
    }


def lag_table(eurex, equity_tape, treasury_tape, permutations):
    eurex_times = (eurex.loc[eurex.delay_ns.gt(0)].groupby("event").delay_ns
                   .apply(lambda v: v.to_numpy()).to_dict())
    rows = []
    for group, tape in [("equity", equity_tape), ("treasury", treasury_tape)]:
        for anchor in (True, False):
            cme_times = price_change_times(tape, anchor)
            dates = sorted(eurex_times.keys() & cme_times.keys())
            hist = lag_histograms([eurex_times[date] for date in dates], [cme_times[date] for date in dates])
            for weighting in ("pooled_pairs", "equal_date") if group == "equity" else ("pooled_pairs",):
                rows.append({"cme_group": group, "pre_release_anchor": anchor,
                             **test_lag_weights(hist, permutations, weighting)})
    return rows


def lag_table_all_active(eurex, equity_tape, announcements, permutations):
    eurex_times = (eurex.loc[eurex.delay_ns.gt(0)].groupby("event").delay_ns
                   .apply(lambda v: v.to_numpy()).to_dict())
    cme_active = set(equity_tape.loc[equity_tape.delay_ns.gt(0), "event"])
    dates = sorted(eurex_times.keys() & cme_active)
    if len(dates) != 139:
        raise ValueError(f"Expected 139 jointly active equity dates, found {len(dates)}.")
    matched = announcements.loc[dates]
    blocked = (matched.release + "_" + matched.release_date.ge("2021-01-01").astype(str)).to_numpy()
    empty = np.array([], dtype=np.int64)
    rows = []
    for anchor in (True, False):
        changes = price_change_times(equity_tape, anchor)
        hist = lag_histograms([eurex_times[date] for date in dates],
                              [changes.get(date, empty) for date in dates])
        same = hist[np.arange(len(dates)), np.arange(len(dates))]
        for label, groups in [("unrestricted", np.zeros(len(dates), dtype=int)),
                              ("within_series_and_era", blocked), ("different_date_only", None)]:
            for weight in ("pooled_pairs", "equal_date"):
                rows.append({
                    "pre_release_anchor": anchor, "shuffle": label,
                    "dates_with_cme_price_change": sum(date in changes for date in dates),
                    "dates_with_observed_lag_pairs": int((same.sum(axis=1) > 0).sum()),
                    "observed_pairs_0_60": int(same.sum()),
                    "observed_pairs_35_45": int(same[:, 35:45].sum()),
                    **test_lag_weights(hist, permutations, weight, groups),
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--event-index", type=Path, required=True)
    parser.add_argument("--fx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=19999)
    parser.add_argument("--all-active-equity", action="store_true",
                        help="Run the lag test on all 139 jointly active equity dates.")
    args = parser.parse_args()
    if args.permutations < 100:
        parser.error("--permutations must be at least 100")
    events, cme, eurex = load_sample(args.ledger, args.event_index, args.fx)
    announcements = (events.loc[events.venue.eq("CME"), ["event", "release", "release_date", "verified_surprise"]]
                     .set_index("event"))
    announcements["surprise_sign"] = np.sign(announcements.verified_surprise)
    cme_equity = cme.loc[cme["product"].isin(["ES", "NQ", "RTY", "YM"])]
    tape = price_tape(cme_equity)
    if args.all_active_equity:
        lag = pd.DataFrame(lag_table_all_active(eurex, tape, announcements, args.permutations))
        args.output.mkdir(parents=True, exist_ok=True)
        lag.to_csv(args.output / "lag_139_results.csv", index=False)
        print(f"Processed 139 jointly active equity dates. Aggregate results: {args.output}")
        return
    returns = equity_returns(cme_equity, tape)
    directions = pd.DataFrame(direction_table(returns, eurex, announcements, "notional")
                              + direction_table(returns, eurex, announcements, "eur_notional"))
    treasuries = price_tape(cme.loc[cme.product_group.eq("government_bond")])
    lag = pd.DataFrame(lag_table(eurex, tape, treasuries, args.permutations))
    args.output.mkdir(parents=True, exist_ok=True)
    directions.to_csv(args.output / "direction_results.csv", index=False)
    lag.to_csv(args.output / "lag_results.csv", index=False)
    print(f"Processed {events.event.nunique()} matched releases. Aggregate results: {args.output}")


if __name__ == "__main__":
    main()
