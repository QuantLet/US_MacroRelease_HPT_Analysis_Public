"""Fit a release-date-clustered distributed-lag Poisson model for Eurex flow."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from scipy.stats import f

from cross_venue_transmission import KEYS, NS_PER_MS, load_sample, price_tape

N_BINS = 100
LAG_MS = np.arange(1, 61)
LAG_COLUMNS = [f"cme_basis_{i}" for i in range(4)]
EQUITY_ROOTS = ["ES", "NQ", "RTY", "YM"]


def bin_counts(records, dates):
    index = (records.delay_ns - 1) // NS_PER_MS
    counts = records.assign(ms=index).groupby(["event", "ms"]).size()
    grid = pd.MultiIndex.from_product([dates, range(N_BINS)], names=["event", "ms"])
    if not counts.index.isin(grid).all():
        raise ValueError("Execution timestamps must belong to the requested releases and bins.")
    return counts.reindex(grid, fill_value=0).to_numpy().reshape(len(dates), N_BINS)


def lag_design(counts, basis):
    """Use only previous CME bins. Lag 1 is the immediately preceding bin."""
    return np.stack([
        np.stack([np.convolve(release, np.r_[0, column])[:N_BINS] for column in basis.T], axis=1)
        for release in counts
    ])


def model_sample(events, cme, eurex):
    positive = lambda trades: trades.delay_ns.gt(0) & trades.delay_ns.le(N_BINS * NS_PER_MS)
    cme = cme.loc[cme["product"].isin(EQUITY_ROOTS)]
    dates = sorted(set(cme.loc[positive(cme), "event"]) & set(eurex.loc[positive(eurex), "event"]))
    if len(dates) != 139:
        raise ValueError(f"Expected 139 jointly active equity releases, found {len(dates)}.")
    event_info = events.loc[events.venue.eq("CME")].set_index("event").loc[dates]
    if event_info.signed_surprise_sd.isna().any():
        raise ValueError("Missing standardized ISM surprise in the active sample.")
    cme = cme.loc[cme.event.isin(dates)]
    eurex = eurex.loc[eurex.event.isin(dates)]
    tape = price_tape(cme)
    difference = tape.groupby(KEYS, sort=False).price.diff()
    changes = tape.loc[positive(tape) & difference.notna() & difference.ne(0)]
    y = bin_counts(eurex.loc[positive(eurex)], dates)
    cme_counts = bin_counts(changes, dates)

    panel = pd.DataFrame({
        "event": np.repeat(dates, N_BINS),
        "ms": np.tile(np.arange(N_BINS), len(dates)),
        "executions": y.ravel(),
    })
    panel["release_date"] = panel.event.map(event_info.release_date)
    panel["series_era"] = panel.event.map(
        event_info.release + "_" + event_info.release_date.ge("2021-01-01").astype(str)
    )
    panel["signed_surprise"] = panel.event.map(event_info.signed_surprise_sd)
    panel["absolute_surprise"] = panel.signed_surprise.abs()
    panel["own_previous_ms"] = np.log1p(
        np.stack([np.convolve(day, [0, 1])[:N_BINS] for day in y]).ravel()
    )
    panel["own_previous_2_to_5_ms"] = np.log1p(
        np.stack([np.convolve(day, [0, 0, 1, 1, 1, 1])[:N_BINS] for day in y]).ravel()
    )
    return panel, cme_counts


def prepare_baseline(panel):
    # Event effects absorb all release-level intercepts. Time effects absorb the
    # common timing profile. Use smooth time interactions for news characteristics.
    baseline = dmatrix("C(event) + C(ms)", panel, return_type="dataframe")
    clock = np.asarray(dmatrix("bs(t, df=5, include_intercept=False) - 1", {"t": panel.ms}))
    categories = pd.get_dummies(panel.series_era, drop_first=True, dtype=float)
    smooth = {}
    controls = {**{str(k): v for k, v in categories.items()},
                "signed_surprise": panel.signed_surprise,
                "absolute_surprise": panel.absolute_surprise}
    for control, values in controls.items():
        for j in range(clock.shape[1]):
            smooth[f"{control}_clock_{j}"] = values.to_numpy() * clock[:, j]
    return pd.concat([baseline, pd.DataFrame(smooth, index=panel.index)], axis=1)


def fit_model(panel, baseline, basis, cme_counts, use_own, name):
    exposures = pd.DataFrame(lag_design(cme_counts, basis).reshape(-1, basis.shape[1]),
                             index=panel.index, columns=LAG_COLUMNS)
    own = panel[["own_previous_ms", "own_previous_2_to_5_ms"]] if use_own else None
    design = pd.concat([baseline, own, exposures], axis=1)
    if np.linalg.matrix_rank(design.to_numpy()) != design.shape[1]:
        raise ValueError(f"Rank-deficient design in {name}")
    fit = sm.GLM(panel.executions, design, family=sm.families.Poisson()).fit(
        method="IRLS", cov_type="cluster", cov_kwds={"groups": panel.release_date},
        atol=1e-8, maxiter=100,
    )
    if not fit.converged:
        raise RuntimeError(f"Poisson model did not converge in {name}")
    beta = fit.params.loc[LAG_COLUMNS].to_numpy()
    cov = fit.cov_params().loc[LAG_COLUMNS, LAG_COLUMNS].to_numpy()
    if np.linalg.eigvalsh(cov).min() <= 0:
        raise RuntimeError(f"Cluster covariance of lag coefficients is not positive definite in {name}")
    df_num, df_den = len(beta), panel.release_date.nunique() - 1
    wald_f = float(beta @ np.linalg.solve(cov, beta) / df_num)
    # The joint confidence ellipsoid projects to a simultaneous curve band.
    critical = np.sqrt(df_num * f.ppf(.95, df_num, df_den))
    log_rr = basis @ beta
    se = np.sqrt(np.einsum("ij,jk,ik->i", basis, cov, basis))
    peak = int(np.argmax(log_rr))
    summary = {
        "specification": name, "release_dates": df_den + 1, "observations": len(panel),
        "eurex_executions": int(panel.executions.sum()), "cme_price_changes": int(cme_counts.sum()),
        "cme_dates_with_price_changes": int((cme_counts.sum(axis=1) > 0).sum()),
        "clustered_wald_f": wald_f, "numerator_df": df_num, "denominator_df": df_den,
        "joint_p": f.sf(wald_f, df_num, df_den), "largest_estimated_lag_ms": LAG_MS[peak],
        "largest_estimated_rate_change_pct": 100 * np.expm1(log_rr[peak]),
        "any_95pct_simultaneous_band_excludes_zero": bool((np.abs(log_rr) > critical * se).any()),
    }
    curve = pd.DataFrame({
        "specification": name, "lag_ms": LAG_MS,
        "rate_change_pct": 100 * np.expm1(log_rr),
        "simultaneous_95_low_pct": 100 * np.expm1(log_rr - critical * se),
        "simultaneous_95_high_pct": 100 * np.expm1(log_rr + critical * se),
    })
    return summary, curve


def plot_curve(curves, output):
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(7.1, 4.1), layout="constrained")
    series = curves.loc[curves.specification.eq("primary")]
    axis.fill_between(series.lag_ms, series.simultaneous_95_low_pct,
                      series.simultaneous_95_high_pct, color="#9abac9", alpha=.52,
                      label="95% simultaneous confidence band")
    axis.plot(series.lag_ms, series.rate_change_pct, color="#23556b", lw=2,
              label="Estimated rate change")
    axis.axhline(0, color="#657177", linewidth=.9, linestyle="--")
    axis.set(xlim=(1, 60), xlabel="Time since CME price change (ms)",
             ylabel="Change in Eurex equity execution rate (%)")
    axis.legend(frameon=False, loc="best")
    axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "distributed_lag_curve.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--event-index", type=Path, required=True)
    parser.add_argument("--fx", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    events, cme, eurex = load_sample(args.ledger, args.event_index, args.fx)
    panel, changes = model_sample(events, cme, eurex)
    basis = np.asarray(dmatrix("cr(lag, df=4) - 1", {"lag": LAG_MS}))
    baseline = prepare_baseline(panel)
    early_changes = changes.copy()
    early_changes[:, 10:] = 0

    results = []
    curves = []
    for name, counts, own in [("primary", changes, True),
                              ("only_cme_changes_in_first_10ms", early_changes, True),
                              ("without_eurex_history", changes, False)]:
        summary, curve = fit_model(panel, baseline, basis, counts, own, name)
        results.append(summary)
        curves.append(curve)
        print(f"{name}: joint p = {summary['joint_p']:.6g}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(results)
    profile = pd.concat(curves, ignore_index=True)
    summary.to_csv(args.output / "distributed_lag_results.csv", index=False)
    profile.to_csv(args.output / "distributed_lag_curve.csv", index=False)
    plot_curve(profile, args.output)


if __name__ == "__main__":
    main()
