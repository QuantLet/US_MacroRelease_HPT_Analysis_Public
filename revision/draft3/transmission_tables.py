"""Generate the fitted-peak and cross-venue tables for the revised manuscript."""
from manuscript_tables import make, read

MODE_SAMPLES = ("eurex_before_2021", "eurex_from_2021", "cme_full_80_20")


def delay(us):
    if us < 0.005:
        return "0"
    if us >= 1000:
        return rf"\({us / 1000:.2f}\,\ms\)"
    return rf"\({us:.2f}\,\us\)"


def mixture_peaks():
    rows = []
    for key in MODE_SAMPLES:
        fitted = read(f"{key}_modes").query("source == 'fitted'")
        first_sample = True
        for density, modes in fitted.groupby("coordinates", sort=False):
            for i, row in enumerate(modes.itertuples()):
                rows.append([
                    row.sample if first_sample else "", density if i == 0 else "",
                    delay(row.peak_us), f"{delay(row.basin_left_us)}--{delay(row.basin_right_us)}",
                    f"{100 * row.basin_mass:.1f}", r"\(>100\)" if row.valley_ratio > 100 else f"{row.valley_ratio:.2f}",
                    "Yes" if row.valley_ratio >= 1.25 else "No",
                ])
                first_sample = False
    make("mixture_peaks", "Peaks of the fitted mixture densities", "llccrrc",
         ["Sample", "Density", "Peak", "Basin", r"Mass (\%)", "Peak/trough", r"25\%"], rows,
         r"Each row describes one interior local maximum of the fitted mixture using average forecast component shares. "
         r"Linear-time density is per microsecond and log-time density is per unit of natural log time. "
         r"Basin mass is the share of forecast probability between neighboring troughs or the model-window endpoints. "
         r"The lower endpoint is positive in the model and rounds to zero here. The ratio compares the peak with the higher "
         r"flanking minimum. The last column indicates whether the ratio reaches 1.25, the cutoff in Table~\ref{tab:modes}. "
         r"The fitted parameters are reported in Tables~\ref{tab:components} and~\ref{tab:amplitudes}.",
         placement="H")


def p_number(p):
    return r"<0.001" if p < .0005 else f"{p:.3f}"


def agreement(matches, total, p):
    return rf"\({matches}/{total}\ ({p_number(p)})\)"


def direction_table():
    rows = []
    for row in read("direction_results").query("eurex_notional == 'eur_notional'").itertuples():
        rows.append([
            rf"\((0,{row.cme_horizon_ms}]\,\ms\)", rf"\(({row.eurex_start_ms},{row.eurex_end_ms}]\,\ms\)",
            agreement(row.all_agree, row.all_dates, row.all_binomial_p),
            agreement(row.opposite_agree, row.opposite_dates, row.opposite_binomial_p),
            f"{row.no_early_eurex_agree}/{row.no_early_eurex_dates}",
        ])
    make("transmission", "Direction of later Eurex equity flow and the earlier CME equity move", "llccc",
         ["CME window", "Eurex window", "All eligible dates", "Early Eurex opposite", "No early Eurex trades"],
         rows,
         r"Entries report dates on which the signs of the CME return and Eurex net aggressive notional agree, divided "
         r"by dates when both signs are nonzero. CME returns average log price changes from the last pre-release execution "
         r"across available ES, NQ, RTY and YM roots, using each root's most active contract by execution count over the capture. "
         r"All Eurex notionals are converted to EUR before aggregation. Early Eurex covers \((0,10]\,\ms\). "
         r"The last column requires no Eurex equity execution in that interval. Parentheses give one-sided exact binomial "
         r"\(p\)-values against 50\% for all eligible dates and two-sided values for the opposite-flow subset. "
         r"The analysis starts with 142 common ISM release dates. The comparisons are exploratory.")


def lag_table():
    summary = read("distributed_lag_results").set_index("specification")
    profile = read("distributed_lag_curve")
    positive = profile.loc[profile.lag_ms.eq(40)].set_index("specification")
    lag = read("lag_139_results")
    variants = [
        ("Primary", "primary"), ("CME price changes through 10 ms", "only_cme_changes_in_first_10ms"),
        ("Excluding recent Eurex activity controls", "without_eurex_history"),
    ]
    rows = []
    for label, key in variants:
        estimate = positive.loc[key]
        interval = (rf"\({estimate.rate_change_pct:.2f}\ "
                    rf"[{estimate.simultaneous_95_low_pct:.2f},\,{estimate.simultaneous_95_high_pct:.2f}]\)")
        rows.append(["Distributed lag", label, interval, f"{summary.at[key, 'joint_p']:.3f}"])
    anchored = lag.loc[lag.pre_release_anchor & lag.weighting.eq("pooled_pairs")].set_index("shuffle")
    for label, key in [("All-date shuffle", "unrestricted"),
                       ("Within ISM series and era", "within_series_and_era")]:
        result = anchored.loc[key]
        rows.append(["Date permutation", label, rf"\({result.relative_excess_35_45_pct:.2f}\)",
                     f"{result.max_test_adjusted_p:.3f}"])
    make("transmission_timing", "Cross-venue timing tests on 139 jointly active equity releases", "llcc",
         ["Test", "Specification", r"Effect (\%)", r"Global \(p\)"], rows,
         r"The distributed-lag effect is the estimated change in the Eurex equity execution rate at a 40 ms lag for one "
         r"additional CME price change. Brackets give a 95\% simultaneous confidence band. The global test is a release-date-clustered "
         r"Wald test on the lag curve from 1 to 60 ms in a Poisson count model. The primary model uses all prior CME price changes "
         r"in the capture and adjusts for recent Eurex activity, release fixed effects, and the timing profile of the announcement. "
         r"The permutation effect is the relative excess of positive lags in 35--45 ms. Its global \(p\)-value adjusts for "
         r"the search across 10 ms windows through 60 ms. Nominal \(p\)-values at 35--45 ms are "
         + f"{anchored.at['unrestricted', 'one_sided_p_35_45']:.3f} and "
         + f"{anchored.at['within_series_and_era', 'one_sided_p_35_45']:.3f}, respectively.")


if __name__ == "__main__":
    mixture_peaks()
    direction_table()
    lag_table()
