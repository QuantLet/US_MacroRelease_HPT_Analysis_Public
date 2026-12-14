"""Build and execute the regularized results notebook."""

import json
import os
from pathlib import Path
import tempfile
import textwrap
import traceback

from hpt_timeframes_regularized.conditional_report import update_analysis, update_comparisons


HERE = Path(__file__).resolve().parent
TEMPLATE = HERE.parent / "hpt_timeframes" / "HPT_Timeframe_Final_Results.ipynb"
NOTEBOOK = HERE / "HPT_Amplitude_Regularized_Results.ipynb"


def conditional_timing_source():
    return textwrap.dedent('''
        # Compare each held-out announcement's observed timing density with its frozen training density.
        def evaluate_conditional_timing(contexts):
            predictions, event_scores, density_scores = [], [], []
            nrows = (len(contexts) + 1) // 2
            fig, axes = plt.subplots(nrows, 2, figsize=(11, 3.25 * nrows),
                                     layout="constrained", sharex=True, squeeze=False)
            for ax, (period, context) in zip(axes.flat, contexts.items()):
                ns = context["ns"]
                sample = context["samples"]["test"]
                observed = sample["Y"]
                totals = observed.sum(axis=1)
                if not totals.sum():
                    raise ValueError(f"{period} has no test trades to evaluate")
                edges = ns["EDGES"]
                widths = np.diff(edges)
                profiles = timing_profiles(context)
                pooled = observed_density(context, "test")

                for name, profile in profiles.items():
                    event_scores.append(timing_metrics.timing_scores(observed, profile, widths).assign(
                        timeframe=TITLES[period], model=name, event=sample["names"], scale_us=1.0,
                    ))
                    density_scores.append({"timeframe": TITLES[period], "model": name,
                                           "pooled_density_tv": timing_metrics.density_tv(pooled, profile / widths, widths)})

                expected = profiles[MODEL_NAME] / widths
                empirical = timing_metrics.trade_density(observed, widths)
                nbins = len(expected)
                predictions.append(pd.DataFrame({
                    "timeframe": TITLES[period], "event": np.repeat(sample["names"], nbins),
                    "bin_start_us": np.tile(edges[:-1], len(totals)),
                    "bin_end_us": np.tile(edges[1:], len(totals)),
                    "bin_width_us": np.tile(widths, len(totals)),
                    "observed_total": np.repeat(totals, nbins),
                    "observed_density_per_us": empirical.ravel(),
                    "fitted_density_per_us": np.tile(expected, len(totals)),
                }))
                grid = np.unique(np.r_[np.geomspace(edges[0], edges[-1], 1000), edges])
                ax.plot(grid, np.interp(grid, edges, np.r_[0, (pooled * widths).cumsum()]),
                        color=TEST_COLOR, label="Observed test CDF")
                ax.plot(grid, np.interp(grid, edges, np.r_[0, (expected * widths).cumsum()]),
                        color=MODEL_COLOR, linestyle="--", label="Frozen training CDF")
                ax.set(xscale="log", xlim=(edges[0], edges[-1]), ylim=(0, 1),
                       title=f"{TITLES[period]} · {len(totals)} test events")
                ax.grid(axis="y", alpha=0.2)

            for ax in list(axes.flat)[len(contexts):]:
                ax.set_visible(False)
            axes.flat[0].legend(loc="upper left", frameon=False, fontsize=8)
            fig.suptitle("Held-out timing CDFs from integrated densities")
            fig.supxlabel("Time after announcement (µs)")
            fig.supylabel("Cumulative probability")
            finish_figure(fig, contexts, "conditional_timing_test")

            events = pd.concat(event_scores, ignore_index=True)
            summary = timing_metrics.summarize_timing(events, ["timeframe"]).rename(columns={"events": "test_events"})
            summary = summary.merge(pd.DataFrame(density_scores), on=["timeframe", "model"], validate="one_to_one")
            save_table(contexts, "conditional_timing_test_predictions", pd.concat(predictions, ignore_index=True))
            save_table(contexts, "conditional_timing_test_event_scores", events)
            return save_table(contexts, "conditional_timing_test_summary", summary), events


        CONDITIONAL_TIMING_SUMMARY, CONDITIONAL_TIMING_EVENTS = evaluate_conditional_timing(contexts)
        # Bits per trade are relative to constant intensity. Higher is better.
        # CDF gap is the mean across test events of the largest cumulative-share error.
        display(CONDITIONAL_TIMING_SUMMARY.assign(model=CONDITIONAL_TIMING_SUMMARY.model.map(LABELS)))
    ''').strip()


def build_report():
    notebook = json.loads(TEMPLATE.read_text())
    notebook["metadata"].pop("hpt_execution", None)
    notebook["cells"][0]["source"][0] = "# Top-15 Eurex futures and CME timing results\n"
    notebook["cells"][0]["source"] = "".join(notebook["cells"][0]["source"]).replace(
        "Within each period, the latest 20% of distinct announcement dates form the held-out test sample.",
        "Each period uses the original chronological test cutoff and its retained announcement dates.",
    ).splitlines(keepends=True)
    notebook["cells"][0]["source"].append(
        "\n\nThis report compares probability densities of trade timing conditional on observed totals. "
        "Each bin’s probability is divided by its width, so the area under each full-window density is one. "
        "The fitted density comes from training and is used for both splits. "
        "Eurex uses the top 15 futures products by EUR-equivalent training-window notional within each timeframe. "
        "The original test dates are retained and the 100-reaction requirement is reapplied after filtering.\n"
    )
    sections = {
        "timeframe-06": (
            "Cross-validation over the phase count",
            "Each inner validation announcement is scored against its fold’s trained timing profile, given its observed total. "
            "Points weight announcements equally. The absolute plot shows ±1 event standard error. The difference plot "
            "uses paired differences relative to the best eligible timing score. The vertical marker shows the final K. "
            "For Eurex, eligibility requires a projected gradient of at most 10⁻⁶ in at least two of ten folds. "
            "The full-training gradient is reported separately. CME uses the archived screening rule."
        ),
        "timeframe-09": (
            "Timing scores on training and test events",
            "Training rows describe in-sample timing. Test rows evaluate frozen training densities. The timing score is "
            "the log density ratio relative to uniform timing, in bits per trade. Density total variation (TV) is half "
            "the integrated absolute density difference. Lower TV means the observed and fitted densities overlap more."
        ),
        "timeframe-11": (
            "Timing densities on logarithmic and linear time axes",
            "Blue circles show pooled training density and orange diamonds show pooled test density. "
            "Whiskers use one whole-announcement bootstrap standard error. The black line shows the frozen training density. "
            "The zooms use the original estimation bins. Zero observed densities are omitted on the log density axis."
        ),
        "timeframe-14": (
            "Phase timing and density contributions",
            "The area under each weighted phase density gives its share of trades. The total fitted density integrates to one. "
            "Weighted-density crossings give descriptive boundaries between overlapping phases."
        ),
        "timeframe-17": (
            "Timing densities and residuals",
            "Residuals are observed minus fitted timing densities. The cumulative gap integrates each density residual "
            "over its bin width and reports the difference in cumulative probability in percentage points. "
            "Shading gives pointwise 95% confidence intervals "
            "from resampling whole announcements."
        ),
        "timeframe-19": (
            "Timing Q–Q plots from raw trade times",
            "Following `Eurex_HPT_Multiphase_GenGamma_Model_correct.ipynb`, evaluate the continuous fitted timing CDF "
            "at every observed trade time. Compare the empirical quantiles of those probabilities with uniform quantiles. "
            "Both train and test use the current frozen training phase weights. The continuous mixture integrates to the "
            "same fitted probabilities on the original 208 bins.\n\n"
            "Shading shows the 2.5th and 97.5th percentiles after resampling whole announcements and keeping the fitted "
            "CDF fixed. The signed gap shows the distance from the diagonal. The time markers show where 10 µs, 1 ms "
            "and 10 ms fall on the fitted CDF. The table reports raw-time Kolmogorov–Smirnov distances."
        ),
        "timeframe-21": (
            "Cumulative timing residuals and multinomial reference checks",
            "The figure shows cumulative observed minus expected trade shares and 95% pointwise confidence intervals from "
            "resampling whole announcements. The table separately reports model-reference p-values under multinomial "
            "allocation with each announcement’s observed total fixed. Holm adjustment groups timing statistics across ranges."
        ),
        "timeframe-23": (
            "Six trained benchmarks",
            "Each benchmark uses training data. Its fitted timing density integrates to one over the 100 ms window."
        ),
        "timeframe-25": (
            "Held-out model and benchmark comparison",
            "The tables and plot compare fitted timing densities on the test set. Rank uses pooled bits per trade above uniform "
            "timing. The event-mean score gives each announcement equal weight."
        ),
        "timeframe-27": (
            "Paired held-out timing comparisons",
            "Differences compare Generalized Gamma with each benchmark on the same announcement in bits per trade. "
            "Bars show ±1 paired standard error. Holm adjustment covers six native-grid comparisons per timeframe."
        ),
        "timeframe-29": (
            "Timing comparisons across resolutions",
            "Observed and fitted probability masses are aggregated onto each grid, then divided by the resulting bin widths. "
            "Holm adjustment covers six benchmarks across four resolutions in each timeframe. "
            "The native-grid table also reports pooled cumulative timing gaps at the bin edges."
        ),
        "timeframe-32": (
            "Saved results",
            "The report folder contains fit fingerprints, conditional timing scores, per-announcement density predictions, and PNG and PDF figures."
        ),
    }
    code_cells = {
        "timeframe-07": ("Cross-validation timing scores", '''
            CV_TABLE = timing_cv_tables(contexts)
            plot_timing_cv(contexts, CV_TABLE)
        '''),
        "timeframe-08": ("Paired cross-validation timing scores", '''
            plot_timing_cv(contexts, CV_TABLE, relative=True)
            display(CV_TABLE)
        '''),
        "timeframe-10": ("Conditional timing scores on train and test", '''
            MULTISCALE_EVENT_SCORES, MULTISCALE_RESULTS = timing_metrics.multiscale_timing(contexts, TITLES, timing_profiles)
            save_table(contexts, "multiscale_scores_per_event", MULTISCALE_EVENT_SCORES)
            save_table(contexts, "multiscale_model_comparison", MULTISCALE_RESULTS)
            MODEL_SCORES = MULTISCALE_RESULTS.query("scale_us == 1 and model == @MODEL_NAME")
            save_table(contexts, "gengamma_train_test_scores", MODEL_SCORES)
            display(MODEL_SCORES)
        '''),
        "timeframe-18": ("Timing densities and residuals", '''
            DENSITY_COMPARISON = plot_density_comparison(contexts)
            display(DENSITY_COMPARISON)
            plot_residuals(contexts)
            plot_residuals(contexts, linear=True)
        '''),
        "timeframe-20": ("Timing Q–Q plots from raw trade times", '''
            TIMING_DIAGNOSTICS = plot_timing(contexts)
            display(TIMING_DIAGNOSTICS[[
                "timeframe", "partition", "events", "trades", "KS_raw_time", "max_abs_quantile_gap",
                "uniform_quantile_at_max_gap", "share_of_diagonal_inside_pointwise_band",
            ]])
        '''),
        "timeframe-22": ("Cumulative timing residuals and multinomial reference checks", '''
            GOF_TABLE = plot_gof(contexts)
            display(GOF_TABLE[[
                "timeframe", "partition", "range", "status", "observed_mass_in_range", "fitted_mass_in_range", "p_range_mass_upper",
                "KS", "p_KS_holm", "AD_sup", "p_AD_sup_holm", "p_CvM_holm", "p_KS_event_holm",
            ]])
        '''),
        "timeframe-26": ("Native-grid conditional timing rankings", '''
            TEST_SUMMARY = CONDITIONAL_TIMING_SUMMARY
            save_table(contexts, "native_heldout_comparison", TEST_SUMMARY)
            display(TEST_SUMMARY.pivot(index="model", columns="timeframe", values="pooled_bits_per_trade").rename(index=LABELS))
            display(TEST_SUMMARY.pivot(index="model", columns="timeframe", values="pooled_density_tv").rename(index=LABELS))
            plot_benchmark_scores(contexts, TEST_SUMMARY)
        '''),
        "timeframe-28": ("Paired conditional timing differences", '''
            PAIRED_RESULTS = timing_pair_table(contexts, CONDITIONAL_TIMING_EVENTS, "native_paired_comparisons")
            display(PAIRED_RESULTS)
            plot_paired(contexts, CONDITIONAL_TIMING_EVENTS)
        '''),
        "timeframe-30": ("Conditional timing scores at all resolutions", '''
            heldout = MULTISCALE_RESULTS.query("partition == 'test'")
            display(heldout.pivot(index=["timeframe", "model"], columns="scale_us", values="pooled_bits_per_trade"))
            display(heldout.query("scale_us == 1")[[
                "timeframe", "model", "pooled_density_tv", "mean_event_density_tv", "mean_max_cdf_gap_pp",
                "pooled_cdf_MAD", "pooled_cdf_KS",
            ]])
        '''),
        "timeframe-31": ("Multiscale paired timing comparisons", '''
            MULTISCALE_PAIRED = timing_pair_table(
                contexts, MULTISCALE_EVENT_SCORES.query("partition == 'test'"), "multiscale_paired_comparisons",
            )
            display(MULTISCALE_PAIRED.pivot(index=["timeframe", "benchmark"], columns="scale_us",
                                            values=["mean_difference", "p_two_sided_holm"]))
        '''),
        "timeframe-33": ("Headline conditional timing results", '''
            HEADLINE_RESULTS = write_timing_summary(contexts, REPORT_DIR, CONDITIONAL_TIMING_SUMMARY)
            display(HEADLINE_RESULTS)
            print(f"Tables {REPORT_DIR / 'tables'}")
            print(f"Figures {REPORT_DIR / 'figures'}")
        '''),
    }
    for cell in notebook["cells"]:
        code = "".join(cell["source"])
        title = cell.get("metadata", {}).get("title")
        cell_id = cell["id"]
        if title == "Analysis functions":
            code = code.replace(
                "from hpt_timeframes import run",
                "from hpt_timeframes import run\nfrom hpt_timeframes_regularized import regularization, timing_metrics",
            ).replace(
                'execute(source[prefix], ns, f"<saved model analysis: {prefix}>")',
                'execute(source[prefix], ns, f"<saved model analysis: {prefix}>")\n'
                '        if settings := manifest.get("amplitude_regularization"):\n'
                '            if sha256_file(Path(regularization.__file__)) != settings["objective_source_sha256"]:\n'
                '                raise RuntimeError(f"{period} regularization implementation changed since fitting")\n'
                '            regularization.install_objective(ns, settings["strength"])',
            ).replace('report = run.HERE / "analysis" / run.manifest_key(signature)',
                      'report = output_root.parent / "analysis" / run.manifest_key(signature)')
            code = update_comparisons(update_analysis(code))
        elif title == "Configuration and imports":
            code = code.replace('"hpt_timeframes" / "HPT_Timeframe_Final_Results.ipynb"',
                                '"hpt_timeframes_regularized" / "HPT_Amplitude_Regularized_Results.ipynb"')
        elif title == "Report settings":
            code = code.replace('PROJECT_DIR / "hpt_timeframes" / "runs"',
                                'PROJECT_DIR / "hpt_timeframes_regularized" / "runs"')
        elif cell_id == "timeframe-03":
            code += ("\n\nEurex training uses amplitude regularization. The CME fits use the unregularized objective. "
                     "The analysis scores the timing profiles derived from these training fits.")
        elif cell_id in sections:
            heading, paragraph = sections[cell_id]
            code = f"## {heading}\n\n{paragraph}\n"
        elif cell_id in code_cells:
            cell["metadata"]["title"], body = code_cells[cell_id]
            code = textwrap.dedent(body).strip() + "\n"
        elif cell_id == "timeframe-15":
            code = code.replace(
                '"timeframe", "phase", "linear_peak_in_window_us", "population_mean_trades_per_event",\n'
                '    "expected_trade_share", "posterior_train_mean_trades", "posterior_test_mean_trades",',
                '"timeframe", "phase", "linear_peak_in_window_us", "expected_trade_share",',
            ).replace('"median_us", "shape", "power", "alpha", "tau",', '"median_us", "shape", "power",')
        elif cell_id == "timeframe-16":
            cell["metadata"]["title"] = "Timing density by phase"
        elif cell_id == "timeframe-24":
            code = code.replace('display(BENCHMARK_PARAMETERS)',
                                'display(BENCHMARK_PARAMETERS.drop(columns=["mean_event_amplitude", "phi"]))')
        cell["source"] = code.splitlines(keepends=True)
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
    notebook["cells"].extend([
        {"id": "amplitude-comparison-intro", "cell_type": "markdown", "metadata": {}, "source": [
            "## Comparison with the reference fits\n\n",
            "For each Eurex timeframe we evaluate the earlier all-instrument model and the top-15 refit on "
            "the same filtered test trades. The original CME reference comparison is shown on its existing sample.",
        ]},
        {"id": "amplitude-comparison", "cell_type": "code", "metadata": {"title": "Baseline and final timing shapes"},
         "execution_count": None, "outputs": [], "source": [
            "BASELINE_TIMING = compare_baseline_timing(contexts)\n", "display(BASELINE_TIMING)\n",
        ]},
    ])
    timing_position = next(i for i, cell in enumerate(notebook["cells"]) if cell["id"] == "timeframe-25")
    notebook["cells"].insert(timing_position, {
        "id": "conditional-timing-test", "cell_type": "code",
        "metadata": {"title": "Held-out timing conditional on observed trade totals"},
        "execution_count": None, "outputs": [], "source": conditional_timing_source().splitlines(keepends=True),
    })
    return notebook


def execute_report():
    os.environ.setdefault("IPYTHONDIR", str(Path(tempfile.gettempdir()) / "hpt-notebook-ipython"))
    from IPython.utils.capture import capture_output
    from ipykernel.inprocess.manager import InProcessKernelManager

    notebook = build_report()
    previous = Path.cwd()
    os.chdir(HERE)
    manager = InProcessKernelManager()
    manager.start_kernel(show_banner=False)
    shell = manager.kernel.shell

    def checkpoint():
        temporary = NOTEBOOK.with_suffix(".ipynb.tmp")
        temporary.write_text(json.dumps(notebook, indent=1, ensure_ascii=False))
        os.replace(temporary, NOTEBOOK)

    try:
        checkpoint()
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            with capture_output() as captured:
                result = shell.run_cell("".join(cell["source"]), store_history=True)
            cell["execution_count"] = result.execution_count
            for stream in ("stdout", "stderr"):
                if value := getattr(captured, stream):
                    cell["outputs"].append({"output_type": "stream", "name": stream, "text": value})
            cell["outputs"].extend({
                "output_type": "display_data", "data": output.data, "metadata": output.metadata or {},
            } for output in captured.outputs)
            error = result.error_before_exec or result.error_in_exec
            if error:
                cell["outputs"].append({
                    "output_type": "error", "ename": type(error).__name__, "evalue": str(error),
                    "traceback": traceback.format_exception(type(error), error, error.__traceback__),
                })
                checkpoint()
                raise error
        notebook["metadata"]["hpt_execution"] = {
            "completed": True, "code_cells": sum(cell["cell_type"] == "code" for cell in notebook["cells"]),
        }
        checkpoint()
        print(f"Executed report saved at {NOTEBOOK}", flush=True)
    finally:
        manager.shutdown_kernel()
        os.chdir(previous)
