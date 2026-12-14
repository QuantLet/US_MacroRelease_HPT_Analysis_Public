"""Generate timing result tables and provenance-aware manuscript text."""
import math

import pandas as pd

from manuscript_tables import DEST, HERE, RESULTS, bounds, make, read

KEYS = ("eurex_before_2021", "eurex_from_2021", "cme_full_80_20")
LABELS = dict(zip(KEYS, ("Eurex before 2021", "Eurex from 2021", "CME pooled")))
ARCHIVED = HERE.parent / "results/final_model_k_audit.csv"
SAMPLES = {
    KEYS[0]: (13, 4389, 5, 1778),
    KEYS[1]: (62, 17738, 16, 4653),
    KEYS[2]: (100, 38852, 25, 9913),
}


def fmt(value, digits=2):
    if pd.isna(value):
        return r"\textemdash"
    if abs(value) >= 1e4 or (0 < abs(value) < .001):
        mantissa, power = f"{value:.2e}".split("e")
        return rf"\({float(mantissa):g}\times10^{{{int(power)}}}\)"
    return f"{value:.{digits}f}"


def plot_timing_scores(scores, *, archived=False):
    """Plot paired test-date bootstrap intervals for each model relative to Poisson."""
    import json
    import matplotlib.pyplot as plt
    import numpy as np

    if archived:
        saved = read("timing_poisson_gains")
    else:
        ledger = pd.read_csv(RESULTS / "trade_ledger.csv.gz", usecols=["event", "venue", "delay_ns"])
    rng = np.random.default_rng(20261203)
    models = ["Homogeneous Poisson", "Omori", "Hawkes", "Weibull ACD", "Mixture"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharex=True, sharey=True,
                             layout="constrained")
    fig.get_layout_engine().set(wspace=.16)
    results = []
    for ax, (period, sample) in zip(axes, LABELS.items()):
        rows = scores.loc[scores["sample"].eq(sample)].set_index("model").loc[models]
        if archived:
            intervals = saved.loc[saved["sample"].eq(sample)].set_index("model")
        else:
            if period == "eurex_before_2021":
                folder = HERE.parents[1] / "workflow/hpt_timeframes_regularized/runs" / period / "1c760e98061ab8e1"
            else:
                runs = RESULTS / "timing_runs" / period
                folder = runs / json.loads((runs / "latest.json").read_text())["run_key"]
            test = pd.read_csv(folder / "split_events.csv").query("partition == 'test'")
            profile = pd.read_csv(RESULTS / f"{period}_profiles.csv", float_precision="round_trip")
            edges = np.r_[profile.lower_us, profile.upper_us.iloc[-1]]
            venue = "CME" if period == "cme_full_80_20" else "EUREX"
            events = ledger.loc[ledger.venue.eq(venue) & ledger.delay_ns.gt(0)].groupby("event").delay_ns
            counts = np.stack([np.histogram(events.get_group(event) / 1000, bins=edges)[0]
                               for event in test.event])
            np.testing.assert_array_equal(counts.sum(axis=1), test.trades)
            np.testing.assert_allclose(counts.sum(axis=0) / counts.sum(), profile.heldout_mass, atol=1e-14)
            # Aggregate before resampling so that releases sharing a date always stay together.
            dates = pd.factorize(test.date)[0]
            n_dates = test.date.nunique()
            draws = rng.integers(n_dates, size=(9999, n_dates))
            totals = np.bincount(dates, weights=counts.sum(axis=1))[draws].sum(axis=1)
        ax.axvline(0, color="#434950", linestyle="--", linewidth=1.2, zorder=1)
        for y, (name, row) in enumerate(rows.iterrows()):
            if archived:
                gain, low, high = intervals.loc[name, ["gain", "ci_low", "ci_high"]]
            else:
                log_ratio = np.log2(np.maximum(profile[row.key] / profile.poisson_homogeneous, 1e-300))
                bits = counts @ log_ratio
                gain = bits.sum() / counts.sum()
                np.testing.assert_allclose(gain, row.pooled - rows.loc[models[0], "pooled"], atol=1e-10)
                gains = np.bincount(dates, weights=bits)[draws].sum(axis=1) / totals
                low, high = np.quantile(gains, [.025, .975])
            results.append(dict(sample=sample, model=name, gain=gain, ci_low=low, ci_high=high))
            color = "#155979" if name == "Mixture" else "#495762"
            ax.hlines(y, low, high, color=color, linewidth=1.6)
            ax.vlines([low, high], y-.075, y+.075, color=color, linewidth=1)
            ax.plot(gain, y, "D" if name == "Mixture" else "o", ms=6, color=color, zorder=3)
            label = "0.000" if name == models[0] else f"{gain:+.3f}".replace("-", "−")
            ax.annotate(label, (gain, y), xytext=(0, 7), ha="center", va="bottom",
                        textcoords="offset points", fontsize=9, color=color)
        retained = int(read(f"{period}_amplitude_filter").retained.sum())
        ax.set_title(f"{sample}\n{retained} retained phases · {int(rows.test_releases.iloc[0])} test releases", fontsize=10)
        ax.set(xlim=(-.28, 1.52), ylim=(4.6, -.6), xticks=[0, .5, 1.0],
               yticks=range(5), yticklabels=models)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.14)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#707780")
            spine.set_linewidth(.8)
    fig.supxlabel("Execution-weighted log-score gain over homogeneous Poisson (bits per execution)", fontsize=10)
    dest = DEST.parent / "figures" / "draft3"
    dest.mkdir(parents=True, exist_ok=True)
    stats = pd.DataFrame(results)
    axes[0].set_xlim(min(-.28, stats.ci_low.min()-.045), max(1.52, stats.ci_high.max()+.045))
    if not archived:
        stats.to_csv(RESULTS / "timing_poisson_gains.csv", index=False)
    fig.savefig(dest / "timing_forecast_scores.pdf", transparent=True, bbox_inches="tight")
    plt.close(fig)


def timing_model(*, plot=True):
    diagnostics = read("fit_diagnostics").set_index("sample")
    frozen = set(diagnostics.index)
    scores = read("timing_scores")
    if plot:
        plot_timing_scores(scores)
    rows = []
    for key, label in LABELS.items():
        fit = diagnostics.loc[label] if label in frozen else None
        a, b, c, d = SAMPLES[key]
        selection = "Fit pending"
        if fit is not None:
            selection = ("Fixed candidate" if fit.fixed_candidate else
                         "Training selected" if fit.passes_cv_reliability_gate else "Validation fallback")
        rows.append([label, fit.K if fit is not None else r"\textemdash",
                     fit.retained_K if fit is not None else r"\textemdash", a, f"{b:,}", c, f"{d:,}", selection])
    make("timing_samples","Chronological samples for the conditional timing models","lrrrrrrl",
         ["Model sample","Fitted","Retained","Train releases","Train records","Test releases","Test records","Selection"],rows,
         "The 100-record screen applies to the selected source reaction list. Fitted and Retained give the component counts before and after the expected-amplitude filter. The timing window uses positive recorded delays through 100 milliseconds.")
    rows = []
    for (sample, model), row in scores.set_index(["sample","model"]).iterrows():
        interval = bounds(row.mixture_gain,row.ci_low,row.ci_high,3) if model!="Mixture" else r"\textemdash"
        pooled = row.pooled if abs(row.pooled) >= .0005 else 0
        event_mean = row.event_mean if abs(row.event_mean) >= .0005 else 0
        model_label = f"Mixture ({int(diagnostics.at[sample, 'retained_K'])} components)" if model == "Mixture" else model
        rows.append([sample,model_label,f"{pooled:.3f}",f"{event_mean:.3f}",f"{row.tv:.3f}",interval])
    make("timing_scores","Held-out accuracy of execution-timing forecasts","llrrrr",
         ["Sample","Forecast","Pooled bits","Mean bits","TV",r"Mixture gain and 95\% interval"],rows,
         r"Pooled and Mean are held-out log scores in bits per execution relative to homogeneous Poisson. Pooled weights executions equally and Mean weights releases equally. Higher scores indicate better forecasts. TV is pooled total variation between observed and predicted bin shares, with smaller values indicating closer agreement. Gain subtracts the row forecast from the mixture using unrounded pooled scores. The 95 percent intervals jointly resample test dates with forecasts held fixed.")
    phase_rows, amplitudes, modal_rows, checks, candidates = [], [], [], [], []
    for key, label in LABELS.items():
        if label not in frozen:
            continue
        fit = diagnostics.loc[label]
        refresh = getattr(fit, "refresh_converged", None)
        checks.append([label, fmt(fit.training_grad_norm), f"{fit.training_min_ess:.1f}", fit.training_warnings,
                       fmt(getattr(fit,"phi",float("nan"))),
                       "Yes" if refresh is True or refresh==1 else ("No" if refresh is False or refresh==0 else "--"),
                       "Pass" if fit.training_converged else "Above threshold"])
        group = read(f"{key}_phases")
        for r in group.itertuples():
            which = label if r.phase == 1 else ""
            phase_rows.append([which, int(r.phase), fmt(r.peak_linear_us),
                               fmt(r.peak_log_density_us), fmt(r.p10_us), fmt(r.p90_us),
                               fmt(r.gamma_shape), fmt(r.gamma_power),
                               fmt(math.log(r.peak_log_density_us)-math.log(r.gamma_shape)/r.gamma_power)])
            amplitudes.append([which, int(r.phase), fmt(r.expected_trades_per_event),
                               f"{r.amplitude_log_median:.2f}", f"{r.amplitude_log_sd:.2f}",
                               fmt(r.fitted_share_pct),
                               bounds(r.test_event_mean_share_pct,r.test_share_ci_low_pct,r.test_share_ci_high_pct,1)])
        all_modes = read(f"{key}_modes")
        for (src, coord, bandwidth), block in all_modes.assign(
                bandwidth=all_modes.smoothing_log_sd.fillna(0)).groupby(["source","coordinates","bandwidth"]):
            modal_rows.append([label,src.title(),coord,"--" if bandwidth==0 else f"{bandwidth:.2f}",
                               *[(block.valley_ratio >= 1+p/100).sum() for p in (0,20,25,30,50,100)]])
        path = RESULTS/f"{key}_selection.csv"
        if path.is_file():
            grid = pd.read_csv(path)
        elif key == KEYS[0]:
            grid = pd.read_csv(ARCHIVED).loc[lambda d: d.timeframe.eq("Eurex before January 2021")]
        else:
            continue
        for r in grid.itertuples():
            candidates.append([label if r.K==1 else "", r.K, r.folds_converged,
                               f"{r.mean_bits_per_trade:.3f}", f"{r.timing_diff_vs_ref:.3f}",
                               f"{r.paired_se:.3f}",fmt(r.whole_set_grad_norm)])
    make("components", "Component timing and shape","lrrrrrrrr",
         ["Sample",r"\(k\)","Linear peak","Log peak","P10","P90",r"Shape \(d_k\)",r"Power \(p_k\)",r"\(\log a_k\)"],phase_rows,
         r"Each row describes one retained generalized-gamma component, ordered by its log-time peak. Linear peak and Log peak are delays maximizing density per unit of time and per unit of log time, respectively. P10 and P90 bound the central 80 percent of component delays. All four delays are in microseconds. Shape and Power are dimensionless, and \(\log a_k\) is the natural log of the scale measured in microseconds.", placement="H")
    make("amplitudes","Component amplitudes and held-out allocation","lrrrrrr",
         ["Sample",r"\(k\)",r"\(E[A]\)",r"\(m_k\)",r"\(\sigma_k\)","Share",r"Assigned [95\% CI]"],amplitudes,
         r"For each retained component, \(E[A]\) is the expected capped count per release. The latent log amplitude has location \(m_k\) and standard deviation \(\sigma_k\). Share is the renormalized forecast percentage. Assigned is the mean percentage of held-out executions allocated fractionally to the component, weighting releases equally. Brackets give 95 percent intervals from resampling test dates with fitted parameters held fixed.", placement="H")
    make("modes","Mode counts by density measure and prominence","llllrrrrrr",
         ["Sample","Profile","Density","Bandwidth","0","20","25","30","50","100"],modal_rows,
         r"Entries count interior peaks. The six numeric headings give the minimum percentage by which a peak must exceed its higher neighboring trough. Linear-time density is per microsecond and log-time density is per unit of natural log time. Bandwidth is the smoothing standard deviation in log time for empirical profiles. The fitted mixture is evaluated directly.",long=True)
    make("model_validation","Training-only component-count validation","lrrrrrr",
         ["Sample",r"\(K\)","Passing folds","Mean bits","Gap","Paired SE","Full gradient"],candidates,
         r"For each candidate component count \(K\), Mean bits is the mean validation log score relative to homogeneous Poisson, weighting releases equally. Gap is the score minus the best eligible score. Paired SE is the standard error of this difference. Eligibility requires at least two of ten training folds to meet the projected-gradient threshold of \(10^{-6}\). Full gradient refers to the fit on all training releases.",long=True)
    make("fit_diagnostics","Final numerical fit diagnostics","lrrrrll",
         ["Sample","Gradient","Min. ESS","Warnings",r"\(\phi\)","Refresh stable","Gradient screen"],checks,
         r"Gradient is the projected-gradient norm for the final fit. The screen passes at \(10^{-6}\). Min. ESS is the lowest importance-sampling effective sample size across training releases. Warnings counts numerical warnings in training, \(\phi\) is negative-binomial dispersion, and Refresh stable indicates whether updating the sampling proposal met the movement criterion.", placement="H")
    if (RESULTS/"timing_sensitivity.csv").is_file():
        alternate, = read("timing_sensitivity").itertuples(index=False)
        selected = scores.loc[scores["sample"].eq(alternate.sample) & scores.key.eq("mixture")].iloc[0]
        selected_k = int(diagnostics.at[alternate.sample, "retained_K"])
        make("timing_sensitivity", "Seven- and eight-component timing forecasts for Eurex from 2021", "llrrrr",
             ["Retained", "Specification", "Pooled bits", "Mean bits", "TV", r"Gain and 95\% interval"],
             [[selected_k, "Eight fitted", fmt(selected.pooled, 3), fmt(selected.event_mean, 3),
               fmt(selected.tv, 3), r"\textemdash"],
              [alternate.K, "Seven fitted", fmt(alternate.pooled, 3), fmt(alternate.event_mean, 3),
               fmt(alternate.tv, 3), bounds(alternate.gain_vs_selected, alternate.ci_low, alternate.ci_high, 3)]],
             f"Both fits use the same {alternate.test_dates} held-out dates and {int(alternate.test_executions):,} executions. "
             "Both forecasts apply the amplitude filter. Pooled and Mean are bits per execution relative to Poisson, weighting executions and releases equally, respectively. The gain subtracts the selected fit's pooled score and the interval resamples dates. "
             "TV is pooled total variation. The fixed-size fit uses the same regularization and starts from archived "
             "parameters with 2,048 draws and at most one proposal refresh.", placement="H")
    subset_rows = []
    for key, label in LABELS.items():
        filename = RESULTS/f"{key}_component_support_2.csv"
        if not filename.is_file():
            continue
        frame = pd.read_csv(filename)
        if "one_se_components" in frame and "components" in frame:
            row = frame.loc[frame["sample"].eq("all saved folds")].iloc[0]
            subset_rows.append([label,int(row.one_se_components)])
    if subset_rows:
        make("deletion","Training-fold component deletion and reweighting","lr",
             ["Sample","Smallest supported subset"],subset_rows,
             r"For each allowed subset size, component weights are re-estimated within the training folds. The table gives the smallest number of components whose mean validation score lies within one paired standard error of the best-scoring subset size. Each release contributes equally.", placement="H")


def change_points():
    rows = []
    common = read("common_break_model_scores").loc[lambda d: d.scope.eq("all") & d.selected_on_train]
    for r in common.itertuples():
        rows.append(["Common ISM",r.venue.title() if r.venue=="EUREX" else r.venue,
                    r.grid,int(r.model.split()[1]),r.scored_test_events,
                    bounds(r.event_mean_gain_over_original,r.ci_low,r.ci_high,3)])
    for r in read("break_model_scores").itertuples():
        rows.append(["Model samples",r.sample,r.grid,r.one_se_segments,r.test_events,
                     bounds(r.test_gain_bits_per_trade,r.ci_low,r.ci_high,3)])
    make("break_scores","Grid sensitivity of training-selected timing breaks","llrrrr",
         ["Design","Sample","Grid","Segments","Test releases",r"Gain and 95\% interval"],rows,
         r"Grid gives the nominal number of candidate bins. Segments is the number selected using training releases. Gain is the held-out log score in bits per execution relative to rates refitted on the original four intervals, weighting test releases equally. Positive values favor the selected breaks. Brackets give 95 percent test-date bootstrap intervals.")
    rows = []
    transfers = read("common_cross_series_timing_validation")
    for r in transfers.loc[transfers.model.eq("optimized training cutoffs")].itertuples():
        rows.append(["Eurex" if r.venue == "EUREX" else r.venue,
                     r.train_series.removeprefix("ISM ").capitalize(),
                     r.test_series.removeprefix("ISM ").capitalize(), r.train_events,
                     r.test_events_with_trades, r.selected_training_segments,
                     bounds(r.event_mean_gain, r.ci_low, r.ci_high, 3)])
    make("break_transfer", "Chronological transfer between ISM series", "lllrrrr",
         ["Venue", "Training series", "Test series", "Train", "Test", "Segments", r"Gain and 95\% interval"],
         rows, "Each model trains on one series during 2019--2022 and forecasts the other in 2023--2025 on the primary grid. Gain is event-mean bits per execution relative to rates trained on the same source series using the original intervals. Intervals resample test dates.")
    rows = []
    for r in read("common_break_boundaries").loc[lambda d:d.scope.eq("all")].itertuples():
        rows.append(["Common ISM","Eurex" if r.venue=="EUREX" else "CME",r.boundary_order,
                     bounds(r.estimate_us,r.bootstrap_p025_us,r.bootstrap_p975_us,1)])
    for r in read("break_model_locations").itertuples():
        rows.append(["Model samples",r.sample,r.boundary,
                     bounds(r.time_us,r.bootstrap_p025_us,r.bootstrap_p975_us,1)])
    make("break_locations","Break locations on the primary grid","llrr",
         ["Design","Sample","Order",r"Location and 95\% interval (\us)"],rows,
         r"Locations are elapsed microseconds after the scheduled release on the primary 132-bin candidate grid. Order follows increasing delay within each sample. Brackets give 95 percent intervals from resampling training dates and re-estimating boundaries with the selected segment count fixed.",long=True)


if __name__ == "__main__":
    timing_model()
    change_points()
