"""Fixed-total timing diagnostics for the generated results notebook."""

import ast
import textwrap


def update_analysis(source):
    changes = (
        (
            '        groups = [(ns["sim_params"](context["fit"]["x"], pop["spec"]), len(sample["names"]))]\n'
            '        reference, event_reference = ns["simulate_cum"](groups, config["bootstrap_reference"], rng, sorted(set(nbs.values())))\n'
            '        test, event_test = ns["simulate_cum"](groups, config["bootstrap_test"], rng, sorted(set(nbs.values())))',
            '        ranges = sorted(set(nbs.values()))\n'
            '        profile = timing_profiles(context)[MODEL_NAME]\n'
            '        totals = sample["Y"].sum(axis=1).astype(int)\n'
            '        reference, event_reference = simulate_fixed_totals(profile, totals, config["bootstrap_reference"], rng, ranges, ns["ev_share"])\n'
            '        test, event_test = simulate_fixed_totals(profile, totals, config["bootstrap_test"], rng, ranges, ns["ev_share"])',
        ),
        (
            '            test_range_counts = test[:, :nb].sum(axis=1)\n',
            '            observed_mass = observed_trades / totals.sum()\n'
            '            test_range_mass = test[:, :nb].sum(axis=1) / totals.sum()\n',
        ),
        (
            '"events": len(sample["names"]), "bins": nb, "observed_trades_in_range": observed_trades,',
            '"events": len(sample["names"]), "bins": nb, "observed_mass_in_range": observed_mass,\n'
            '                "fitted_mass_in_range": profile[:nb].sum(),',
        ),
        (
            '"p_range_count_upper": (1 + np.sum(test_range_counts >= observed_trades)) / (1 + len(test_range_counts)),',
            '"p_range_mass_upper": (np.nan if end is None else\n'
            '                                       (1 + np.sum(test_range_mass >= observed_mass)) / (1 + len(test_range_mass))),',
        ),
        (
            'title=f"{TITLES[period]} · {partition}", xlabel="Right bin edge (µs)",',
            'title=f"{TITLES[period]} · {partition}", xlabel="Right bin edge (µs)",',
        ),
        (
            '            ax.fill_between(plot["x"], plot["low"], plot["high"], color=TRAIN_COLOR, alpha=0.18,\n'
            '                            label="95% pointwise predictive range")\n'
            '            ax.axhspan(-plot["ks95"], plot["ks95"], color=TEST_COLOR, alpha=0.07, label="95% simultaneous KS range")\n'
            '            ax.plot(plot["x"], plot["gap"], color=MODEL_COLOR, linewidth=1, label="Observed minus simulated reference")',
            '            profile = timing_profiles(context)[MODEL_NAME]\n'
            '            gaps = (event_bootstrap_shares(context, partition) - profile).cumsum(axis=1)[:, :-1]\n'
            '            low, high = np.quantile(gaps, [0.025, 0.975], axis=0)\n'
            '            ax.fill_between(plot["x"], low, high, color=TEST_COLOR if partition == "test" else TRAIN_COLOR,\n'
            '                            alpha=0.18, label="95% event-bootstrap CI")\n'
            '            ax.axhline(0, color="#777777", linewidth=0.8)\n'
            '            ax.plot(plot["x"], plot["gap"], color=MODEL_COLOR, linewidth=1, label="Observed minus fitted CDF")',
        ),
        (
            '        sample, pop = context["samples"][partition], population(context)',
            '        sample = context["samples"][partition]',
        ),
        (
            '            mean, sd = reference_cdf.mean(axis=0), reference_cdf.std(axis=0, ddof=1)',
            '            mean = profile[:nb - 1].cumsum() / profile[:nb].sum()\n'
            '            sd = reference_cdf.std(axis=0, ddof=1)',
        ),
        (
            '            event_mean = valid_reference.mean(axis=0)',
            '            event_mean = mean',
        ),
        (
            '            "predictive_total": np.quantile(test.sum(axis=1) / len(sample["names"]), [0.025, 0.5, 0.975]),\n',
            '',
        ),
        (
            'def plot_benchmark_scores(contexts):',
            'def plot_benchmark_scores(contexts, timing_summary):',
        ),
        (
            '        table = context["test_summary"].sort_values("mean_log_score")\n'
            '        labels = [LABELS[name] for name in table.model]\n'
            '        ax.barh(labels, table.mean_log_score, color=[MODEL_COLOR if name == MODEL_NAME else TRAIN_COLOR for name in table.model])\n'
            '        for index, value in enumerate(table.mean_log_score):\n'
            '            ax.text(value, index, f" {value:,.2f}", va="center", ha="left", fontsize=8, color="white")\n'
            '        ax.set(title=f"{TITLES[period]} · n={int(table.events.iloc[0])} test events",\n'
            '               xlabel="Mean held-out log score (higher is better)")',
            '        table = timing_summary.loc[timing_summary.timeframe.eq(TITLES[period])].sort_values("pooled_bits_per_trade")\n'
            '        labels = [LABELS[name] for name in table.model]\n'
            '        ax.scatter(table.pooled_bits_per_trade, labels,\n'
            '                   color=[MODEL_COLOR if name == MODEL_NAME else TRAIN_COLOR for name in table.model])\n'
            '        ax.axvline(0, color="#888888", linewidth=0.8)\n'
            '        ax.set_xscale("symlog", linthresh=0.1)\n'
            '        ax.set(title=f"{TITLES[period]} · n={int(table.test_events.iloc[0])} test events",\n'
            '               xlabel="Conditional timing score (bits per trade, symlog scale)")',
        ),
        (
            'def plot_paired(contexts):\n    table = paired_results(contexts)',
            'def plot_paired(contexts, timing_events):',
        ),
        (
            '        group = table.loc[table.timeframe.eq(TITLES[period])].sort_values("mean_difference")\n'
            '        ax.errorbar(group.mean_difference, [LABELS[name] for name in group.benchmark],\n'
            '                    xerr=group.paired_se_mean, fmt="o", color=MODEL_COLOR, capsize=4)',
            '        group = timing_events.loc[timing_events.timeframe.eq(TITLES[period])]\n'
            '        scores = group.pivot(index="event", columns="model", values="bits_per_trade")\n'
            '        differences = scores.drop(columns=MODEL_NAME).rsub(scores[MODEL_NAME], axis=0)\n'
            '        mean = differences.mean().sort_values()\n'
            '        ax.errorbar(mean, [LABELS[name] for name in mean.index], xerr=differences.sem().reindex(mean.index),\n'
            '                    fmt="o", color=MODEL_COLOR, capsize=4)',
        ),
        (
            '        ax.set(title=TITLES[period], xlabel="Mean test score gain for Generalized Gamma (±1 paired SE)")',
            '        ax.set_xscale("symlog", linthresh=0.1)\n'
            '        ax.set(title=TITLES[period],\n'
            '               xlabel="Generalized Gamma timing gain (bits per trade, ±1 paired SE, symlog)")',
        ),
    )
    for before, after in changes:
        if source.count(before) != 1:
            raise ValueError(f"Conditional report template changed near {before.splitlines()[0]}")
        source = source.replace(before, after)
    return source + "\n\n" + textwrap.dedent('''
        def timing_profiles(context):
            ns, fit = context["ns"], context["fit"]
            profiles = {MODEL_NAME: ns["gamma_predictive_shape"](fit["x"], fit["spec"])}
            profiles.update({name: model["q"] / model["q"].sum()
                             for name, model in context["benchmarks"].items()})
            return profiles


        def observed_density(context, partition):
            counts = context["samples"][partition]["Y"].sum(axis=0)
            return timing_metrics.trade_density(counts, np.diff(context["ns"]["EDGES"]))


        def simulate_fixed_totals(profile, totals, n_boot, rng, ranges, event_share):
            pooled = []
            event_cdfs = {nb: [] for nb in ranges}
            for start in range(0, n_boot, 50):
                draws = rng.multinomial(totals, profile, size=(min(50, n_boot - start), len(totals)))
                if not np.all(draws.sum(axis=-1) == totals):
                    raise RuntimeError("A conditional bootstrap draw changed an announcement total")
                pooled.append(draws.sum(axis=1))
                for nb in ranges:
                    event_cdfs[nb].append(np.stack([event_share(draw, nb) for draw in draws]))
            return np.concatenate(pooled), {nb: np.concatenate(parts) for nb, parts in event_cdfs.items()}


        def event_bootstrap_shares(context, partition):
            def compute():
                counts = context["samples"][partition]["Y"]
                n_boot = context["config"]["event_bootstrap"]
                seed = context["config"]["seed"] + 10000 * (partition == "test")
                rng = np.random.default_rng(seed)
                mult = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=n_boot)
                pooled = mult @ counts
                totals = pooled.sum(axis=1)
                valid = totals > 0
                if valid.sum() < 2:
                    raise ValueError("Too few nonempty announcement bootstrap replicates")
                return pooled[valid] / totals[valid, None]
            return cached(context, f"event_bootstrap_shares_{partition}", compute)
    ''').strip() + "\n"


def update_comparisons(source):
    replaced = {
        "cv_tables", "plot_cv", "model_scores", "phase_tables", "plot_phase_components",
        "plot_benchmark_shapes", "comparison_tables", "multiscale_paired", "paired_results", "write_summary",
        "population", "posterior", "amplitude_moment", "binned_prediction", "cdf_values",
        "timing_diagnostics", "plot_timing", "count_prediction_table", "plot_residuals", "plot_reconstruction",
        "plot_fit", "rate_points", "rate_limits",
    }
    lines = source.splitlines(keepends=True)
    for node in reversed(ast.parse(source).body):
        if isinstance(node, ast.FunctionDef) and node.name in replaced:
            del lines[node.lineno - 1:node.end_lineno]
    source = "".join(lines).replace('        pop = population(context)\n', '')
    source = source.replace('''        wanted = {"agg_matrix", "nb2_ll", "gamma_predictive_shape"}''', '''        comparison_code = comparison_code.replace(
            'R=R_SHAPE_MC, seed=0):', 'R=R_SHAPE_MC, seed=0, phase_shares=False):',
        ).replace('    return sh.mean(0)',
                  '    return (A / A.sum(1, keepdims=True)).mean(0) if phase_shares else sh.mean(0)')
        wanted = {"agg_matrix", "gamma_predictive_shape"}''')
    source = source.replace('        "analysis_code": ANALYSIS_IMPLEMENTATION_HASH,',
                            '        "analysis_code": ANALYSIS_IMPLEMENTATION_HASH,\n'
                            '        "timing_metrics": sha256_file(Path(timing_metrics.__file__)),')
    for field in ("test_summary", "paired", "test_scores", "diagnostics"):
        source = "".join(line for line in source.splitlines(keepends=True)
                         if not line.strip().startswith(f'"{field}": pd.read_csv('))
    return source + "\n\n" + textwrap.dedent('''
        def density_points(ax, context, partition, centers, widths, factor=1.0):
            density = observed_density(context, partition) * factor
            se = event_bootstrap_shares(context, partition).std(axis=0, ddof=1) / widths * factor
            positive = density > 0
            color, marker = (TRAIN_COLOR, "o") if partition == "train" else (TEST_COLOR, "D")
            ax.errorbar(centers[positive] / factor, density[positive],
                        yerr=np.vstack([np.minimum(se[positive], 0.95 * density[positive]), se[positive]]),
                        fmt=marker, markersize=3, capsize=1.5, elinewidth=0.6, alpha=0.8,
                        color=color, label=f"Observed {partition}")
            return density


        def log_density_limits(ax, observed, fitted):
            positive = observed[observed > 0]
            if positive.size:
                ax.set_ylim(0.05 * positive.min(), 2 * max(positive.max(), fitted.max()))


        def density_fit_panel(ax, context, heading, bounds, factor, scale):
            edges = context["ns"]["EDGES"]
            widths = np.diff(edges)
            centers = np.sqrt(edges[:-1] * edges[1:]) if scale == "log" else (edges[:-1] + edges[1:]) / 2
            fitted = timing_profiles(context)[MODEL_NAME] / widths
            ax.stairs(fitted * factor, edges / factor, color=MODEL_COLOR, linewidth=1.5,
                      label="Frozen training density")
            observed = np.stack([density_points(ax, context, partition, centers, widths, factor)
                                 for partition in ("train", "test")])
            unit = "ms" if factor == 1000 else "µs"
            ax.set(title=heading, xlabel=f"Time after announcement ({unit})",
                   ylabel=f"Timing density (1/{unit})", xlim=bounds, xscale=scale, yscale="log")
            visible = (edges[:-1] / factor < bounds[1]) & (edges[1:] / factor > bounds[0])
            log_density_limits(ax, observed[:, visible], fitted[visible] * factor)
            ax.grid(alpha=0.2)


        def plot_fit(contexts, linear=False):
            if linear:
                views = (("Full window", (0, 100), 1000.0), ("First 20 µs", (0, 20), 1.0),
                         ("20–1,000 µs", (20, 1000), 1.0))
                for period, context in contexts.items():
                    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
                    for ax, (heading, bounds, factor) in zip(axes, views):
                        density_fit_panel(ax, context, heading, bounds, factor, "linear")
                    axes[0].legend(fontsize=8)
                    fig.suptitle(f"{TITLES[period]} · K={context['frozen']['selected_k']}")
                    finish_figure(fig, contexts, f"{period}_linear_fit")
                return
            fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
            for ax, (period, context) in zip(axes.flat, contexts.items()):
                edges = context["ns"]["EDGES"]
                title = f"{TITLES[period]} · K={context['frozen']['selected_k']}"
                density_fit_panel(ax, context, title, (edges[0], edges[-1]), 1.0, "log")
                ax.legend(fontsize=8)
            for ax in list(axes.flat)[len(contexts):]:
                ax.set_visible(False)
            finish_figure(fig, contexts, "gengamma_train_test_log_time")


        def plot_density_comparison(contexts):
            rows = []
            fig, axes = plt.subplots(len(contexts), 2, figsize=(13, 2.8 * len(contexts)),
                                     layout="constrained", squeeze=False)
            for panels, (period, context) in zip(axes, contexts.items()):
                edges = context["ns"]["EDGES"]
                widths = np.diff(edges)
                fitted = timing_profiles(context)[MODEL_NAME] / widths
                centers = np.sqrt(edges[:-1] * edges[1:])
                for ax, partition in zip(panels, ("train", "test")):
                    observed = density_points(ax, context, partition, centers, widths)
                    ax.stairs(fitted, edges, color=MODEL_COLOR, label="Frozen training density")
                    ax.set(title=f"{TITLES[period]} · {partition}", xscale="log", yscale="log",
                           xlim=(edges[0], edges[-1]), xlabel="Time after announcement (µs)",
                           ylabel="Timing density (1/µs)")
                    log_density_limits(ax, observed, fitted)
                    ax.legend(fontsize=8)
                    rows.append({"timeframe": TITLES[period], "partition": partition,
                                 "observed_density_integral": observed @ widths,
                                 "fitted_density_integral": fitted @ widths,
                                 "pooled_density_tv": timing_metrics.density_tv(observed, fitted, widths),
                                 "max_abs_density_gap_per_us": np.max(np.abs(observed - fitted))})
            finish_figure(fig, contexts, "conditional_bin_densities")
            return save_table(contexts, "density_comparison", pd.DataFrame(rows))


        def plot_residuals(contexts, linear=False):
            fig, axes = plt.subplots(len(contexts), 2, sharex="row", squeeze=False,
                                     figsize=(13, 2.85 * len(contexts)), layout="constrained")
            rows = []
            factor, unit = (1000, "ms") if linear else (1, "µs")
            for (bin_ax, cumulative_ax), (period, context) in zip(axes, contexts.items()):
                edges = context["ns"]["EDGES"]
                widths = np.diff(edges)
                fitted = timing_profiles(context)[MODEL_NAME] / widths
                grid = edges if linear else np.unique(np.r_[np.geomspace(edges[0], edges[-1], 1000), edges])
                bins = np.clip(np.searchsorted(edges, grid, side="right") - 1, 0, len(fitted) - 1)
                elapsed = grid - edges[bins]
                for partition, color in (("train", TRAIN_COLOR), ("test", TEST_COLOR)):
                    observed = observed_density(context, partition)
                    residual = observed - fitted
                    draws = event_bootstrap_shares(context, partition) / widths - fitted
                    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
                    cumulative = np.r_[0, 100 * (residual * widths).cumsum()]
                    cumulative_draws = np.column_stack((np.zeros(len(draws)), 100 * (draws * widths).cumsum(axis=1)))
                    grid_draws = cumulative_draws[:, bins] + 100 * elapsed * draws[:, bins]
                    cum_low, cum_high = np.quantile(grid_draws, [0.025, 0.975], axis=0)
                    bin_ax.fill_between(edges / factor, factor * np.r_[low, low[-1]],
                                        factor * np.r_[high, high[-1]], step="post", color=color, alpha=0.15)
                    bin_ax.stairs(residual * factor, edges / factor, baseline=None, color=color, linewidth=1,
                                  label=partition.capitalize())
                    cumulative_ax.fill_between(grid / factor, cum_low, cum_high, color=color, alpha=0.15)
                    cumulative_ax.plot(grid / factor, np.interp(grid, edges, cumulative), color=color, linewidth=1.5)
                    if not linear:
                        rows.append(pd.DataFrame({
                            "timeframe": TITLES[period], "partition": partition, "bin_start_us": edges[:-1],
                            "bin_end_us": edges[1:], "bin_width_us": widths, "observed_density_per_us": observed,
                            "fitted_density_per_us": fitted, "density_residual_per_us": residual,
                            "cumulative_residual_pp": cumulative[1:],
                        }))
                bin_ax.set(title=f"{TITLES[period]} · density gap", ylabel=f"Density gap (1/{unit}, symlog)")
                bin_ax.set_yscale("symlog", linthresh=1e-5 * factor)
                cumulative_ax.set(title=f"{TITLES[period]} · integrated gap", ylabel="CDF gap (pp)")
                for ax in (bin_ax, cumulative_ax):
                    ax.axhline(0, color="#777777", linewidth=0.8)
                    ax.set(xscale="linear" if linear else "log",
                           xlim=(0 if linear else edges[0], edges[-1] / factor))
            axes[0, 0].legend(title="95% pointwise event-bootstrap intervals", fontsize=8, title_fontsize=8)
            fig.supxlabel(f"Time after announcement ({unit})")
            suffix = "_linear" if linear else ""
            finish_figure(fig, contexts, f"conditional_density_residuals{suffix}")
            if not linear:
                save_table(contexts, "conditional_density_residuals", pd.concat(rows, ignore_index=True))


        def training_timing_cdf(context, times):
            ns, fit = context["ns"], context["fit"]
            edges = ns["EDGES"]
            grid = np.unique(np.r_[edges, np.clip(times, edges[0], edges[-1])])
            decoded = ns["decode"](fit["x"], ns["spec_of"](fit))
            phase_mass = ns["phase_q"](decoded["ell"], decoded["shape"], decoded["power"], np.log(grid))[0]
            weights = ns["gamma_predictive_shape"](fit["x"], fit["spec"], phase_shares=True)
            cumulative = np.r_[0, weights @ phase_mass.cumsum(axis=1)]
            cumulative = np.clip(cumulative, 0, 1)
            cumulative[-1] = 1
            return np.interp(times, grid, cumulative, left=0, right=1)


        def plot_timing(contexts):
            fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
            gap_fig, gap_axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True)
            levels = np.linspace(0.0005, 0.9995, 1000)
            plot_levels = np.r_[0.0, levels, 1.0]
            ref_times = np.array([10, 1000, 10000])
            ref_names = ("10 µs", "1 ms", "10 ms")
            rows, intervals = [], []
            for ax, gap_ax, (period, context) in zip(axes.flat, gap_axes.flat, contexts.items()):
                samples = context["samples"]
                # Both splits and time markers use the same continuous training CDF.
                trade_times = [times for partition in ("train", "test") for times in samples[partition]["delays"]]
                cdf = training_timing_cdf(context, np.concatenate([ref_times, *trade_times]))
                positions = np.cumsum([len(ref_times), *(len(times) for times in trade_times)])
                ref_cdf, *per_event = np.split(cdf, positions[:-1])
                n_train = len(samples["train"]["names"])
                for partition, color, delays in (
                    ("train", TRAIN_COLOR, per_event[:n_train]), ("test", TEST_COLOR, per_event[n_train:]),
                ):
                    u = np.sort(np.concatenate(delays))
                    raw_times = np.concatenate(samples[partition]["delays"])
                    n = len(u)
                    quantiles = np.quantile(u, levels)
                    config = context["config"]
                    interval = event_quantile_band(delays, levels, config["event_bootstrap"],
                                                   config["seed"] + 10000 * (partition == "test"))
                    low, high = interval["low"], interval["high"]
                    gap = quantiles - levels
                    peak = int(np.argmax(np.abs(gap)))
                    ks = max(np.max(np.arange(1, n + 1) / n - u), np.max(u - np.arange(n) / n))
                    rows.append({
                        "timeframe": TITLES[period], "partition": partition,
                        "K": context["frozen"]["selected_k"], "events": len(delays), "trades": n,
                        "KS_raw_time": ks, "max_abs_quantile_gap": abs(gap[peak]),
                        "uniform_quantile_at_max_gap": levels[peak],
                        "share_of_diagonal_inside_pointwise_band": np.mean((low <= levels) & (levels <= high)),
                        **{f"observed_cdf_{time}_us": (raw_times <= time).mean() for time in ref_times},
                        **{f"fitted_cdf_{time}_us": value for time, value in zip(ref_times, ref_cdf)},
                    })
                    intervals.append(pd.DataFrame({
                        "timeframe": TITLES[period], "partition": partition, "uniform_quantile": levels,
                        "observed_CDF_quantile": quantiles, "quantile_gap": gap,
                        "bootstrap_low95": low, "bootstrap_high95": high,
                        "bootstrap_replicates": interval["replicates"],
                    }))
                    values = np.r_[0.0, quantiles, 1.0]
                    lo, hi = np.r_[0.0, low, 1.0], np.r_[0.0, high, 1.0]
                    ax.fill_between(plot_levels, lo, hi, color=color, alpha=0.2)
                    ax.plot(plot_levels, values, color=color, linewidth=1.6,
                            label=f"{partition.capitalize()} · KS {ks:.3f}")
                    gap_ax.fill_between(plot_levels, lo - plot_levels, hi - plot_levels, color=color, alpha=0.2)
                    gap_ax.plot(plot_levels, values - plot_levels, color=color, linewidth=1.6,
                                label=partition.capitalize())

                ax.plot([0, 1], [0, 1], color=MODEL_COLOR, linestyle=":", linewidth=1.1, label="Uniform reference")
                gap_ax.axhline(0, color=MODEL_COLOR, linestyle=":", linewidth=1.1)
                for value, label, height in zip(ref_cdf, ref_names, (0.02, 0.13, 0.23)):
                    ax.axvline(value, color="#888888", linewidth=0.7, linestyle=":")
                    ax.text(value, height, f" {label}", color="#666666", fontsize=8, rotation=90, va="bottom")
                ax.set(title=TITLES[period], xlim=(0, 1), ylim=(0, 1), aspect="equal",
                       xlabel="Uniform quantile", ylabel="Quantile of fitted CDF at observed times")
                gap_ax.set(title=TITLES[period], xlim=(0, 1))
                for panel in (ax, gap_ax):
                    panel.grid(alpha=0.2)
                    panel.legend(fontsize=8)
            for panels in (axes, gap_axes):
                for panel in list(panels.flat)[len(contexts):]:
                    panel.set_visible(False)
            fig.suptitle("Timing Q–Q plots using raw trade times\\n95% pointwise announcement-bootstrap bands")
            gap_fig.suptitle("Timing Q–Q gaps from the uniform diagonal")
            gap_fig.supxlabel("Uniform quantile")
            gap_fig.supylabel("Observed quantile minus uniform quantile")
            finish_figure(fig, contexts, "train_test_probability_qq")
            finish_figure(gap_fig, contexts, "train_test_probability_qq_gap")
            save_table(contexts, "qq_bootstrap_intervals", pd.concat(intervals, ignore_index=True))
            return save_table(contexts, "raw_timing_diagnostics", pd.DataFrame(rows))


        def timing_cv_tables(contexts):
            events, summaries = [], []
            for period, context in contexts.items():
                scores, summary = timing_metrics.cross_validated_timing(context)
                events.append(scores.assign(timeframe=TITLES[period]))
                summaries.append(summary.assign(timeframe=TITLES[period]))
            save_table(contexts, "cross_validation_timing_event_scores", pd.concat(events, ignore_index=True))
            return save_table(contexts, "cross_validation", pd.concat(summaries, ignore_index=True))


        def plot_timing_cv(contexts, table, relative=False):
            fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
            for ax, (period, context) in zip(axes.flat, contexts.items()):
                group = table.loc[table.timeframe.eq(TITLES[period])].sort_values("K")
                score, error = ("timing_diff_vs_ref", "paired_se") if relative else ("mean_bits_per_trade", "event_se")
                screen = "fold screen" if context["manifest"]["venue"] == "EUREX" else "gradient screen"
                for passes, subset in group.groupby("reliable"):
                    ax.errorbar(subset.K, subset[score], yerr=subset[error], fmt="o" if passes else "x",
                                color=TRAIN_COLOR if passes else "#777777", capsize=3,
                                label=("Passed " if passes else "Missed ") + screen)
                ax.axvline(context["frozen"]["selected_k"], color=MODEL_COLOR, linestyle=":", label="Final K")
                if relative:
                    ax.axhline(0, color="#777777", linewidth=0.8)
                ax.set(title=f"{TITLES[period]} · reference K={group.reference_k.iloc[0]}",
                       xlabel="Number of phases (K)", xticks=group.K,
                       ylabel="Timing score difference (bits per trade)" if relative else "Timing score (bits per trade)")
                ax.legend(fontsize=8)
            for ax in list(axes.flat)[len(contexts):]:
                ax.set_visible(False)
            finish_figure(fig, contexts, "cv_paired_scores" if relative else "cv_absolute_scores")


        def timing_pair_table(contexts, events, filename):
            cells = read_cells(run.PROJECT / "HPT_Model_vs_Benchmarks_Tests.ipynb")
            nodes = [node for _, code in cells for node in ast.parse(code).body
                     if isinstance(node, ast.FunctionDef) and node.name == "dm_test"]
            namespace = {"np": np, "stats": stats}
            execute(ast.Module(body=nodes, type_ignores=[]), namespace, "<paired timing comparison>")
            holm = next(iter(contexts.values()))["ns"]["holm"]
            return save_table(contexts, filename, timing_metrics.paired_timing(events, namespace["dm_test"], holm))


        def phase_tables(contexts):
            tables, boundaries = [], []
            for period, context in contexts.items():
                ns, fit = context["ns"], context["fit"]
                weights = ns["gamma_predictive_shape"](fit["x"], fit["spec"], phase_shares=True)
                spec = ns["spec_of"](fit)
                phases, crossings = ns["final_linear_phase_summary"](
                    ns["decode"](fit["x"], spec), weights, 1, np.exp(spec.log_lo), np.exp(spec.log_hi),
                )
                phases = phases[["phase", "linear_peak_in_window_us", "expected_trade_share"]].copy()
                for table in (phases, crossings):
                    table.insert(0, "timeframe", TITLES[period])
                tables.append(phases)
                boundaries.append(crossings)
            return (save_table(contexts, "conditional_phase_contributions", pd.concat(tables, ignore_index=True)),
                    save_table(contexts, "phase_boundaries", pd.concat(boundaries, ignore_index=True)))


        def plot_phase_components(contexts):
            fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
            for ax, (period, context) in zip(axes.flat, contexts.items()):
                ns, fit = context["ns"], context["fit"]
                edges = ns["EDGES"]
                spec = ns["spec_of"](fit)
                d = ns["decode"](fit["x"], spec)
                q = ns["phase_q"](d["ell"], d["shape"], d["power"], ns["LN_EDGES"])[0]
                shares = ns["gamma_predictive_shape"](fit["x"], fit["spec"], phase_shares=True)
                widths = np.diff(edges)
                densities = shares[:, None] * q / widths
                observed = density_points(ax, context, "test", np.sqrt(edges[:-1] * edges[1:]), widths)
                fitted = densities.sum(axis=0)
                ax.stairs(fitted, edges, color=MODEL_COLOR, linewidth=1.8, label="Total fitted density")
                for k, density in enumerate(densities, 1):
                    ax.stairs(density, edges, linestyle="--", linewidth=0.9, label=f"Phase {k}")
                ax.set(title=TITLES[period], xlabel="Time after announcement (µs)", xscale="log", yscale="log",
                       xlim=(edges[0], edges[-1]), ylabel="Timing density (1/µs)")
                log_density_limits(ax, observed, fitted)
                ax.legend(fontsize=7, ncol=2)
            for ax in list(axes.flat)[len(contexts):]:
                ax.set_visible(False)
            finish_figure(fig, contexts, "conditional_phase_components")


        def plot_benchmark_shapes(contexts):
            fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
            for ax, (period, context) in zip(axes.flat, contexts.items()):
                edges = context["ns"]["EDGES"]
                widths = np.diff(edges)
                observed = density_points(ax, context, "test", np.sqrt(edges[:-1] * edges[1:]), widths)
                colors = plt.get_cmap("tab10").colors
                densities = {name: profile / widths for name, profile in timing_profiles(context).items()}
                for index, (name, density) in enumerate(densities.items()):
                    ax.stairs(density, edges, color=MODEL_COLOR if name == MODEL_NAME else colors[index],
                              linewidth=1.8 if name == MODEL_NAME else 0.8, label=LABELS[name])
                ax.set(xscale="log", yscale="log", title=TITLES[period], xlabel="Time after announcement (µs)",
                       xlim=(edges[0], edges[-1]), ylabel="Timing density (1/µs)")
                log_density_limits(ax, observed, np.stack(list(densities.values())))
                ax.legend(fontsize=7, ncol=2)
            for ax in list(axes.flat)[len(contexts):]:
                ax.set_visible(False)
            finish_figure(fig, contexts, "conditional_test_benchmark_shapes")


        def write_timing_summary(contexts, report, timing):
            rows = []
            for period, context in contexts.items():
                group = timing.loc[timing.timeframe.eq(TITLES[period])]
                main = group.query("model == @MODEL_NAME").iloc[0]
                best = group.query("model != @MODEL_NAME").sort_values("timing_rank").iloc[0]
                rows.append({
                    "timeframe": TITLES[period], "selected_K": context["frozen"]["selected_k"],
                    "test_events": int(main.test_events), "gengamma_timing_bits_per_trade": main.pooled_bits_per_trade,
                    "gengamma_timing_rank": int(main.timing_rank), "best_benchmark": LABELS[best.model],
                    "benchmark_timing_bits_per_trade": best.pooled_bits_per_trade,
                    "gengamma_timing_gain_bits_per_trade": main.pooled_bits_per_trade - best.pooled_bits_per_trade,
                    "gengamma_pooled_density_tv": main.pooled_density_tv,
                    "benchmark_pooled_density_tv": best.pooled_density_tv,
                })
            table = save_table(contexts, "headline_results", pd.DataFrame(rows))
            atomic_json(report / "summary.json", {"timeframes": rows, "report_directory": str(report)})
            return table


        def compare_baseline_timing(contexts):
            rows = []
            fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
            for ax, (period, context) in zip(axes.flat, contexts.items()):
                manifest, ns = context["manifest"], context["ns"]
                settings = manifest.get("amplitude_regularization", {})
                source_key = manifest["selection"].get("cv_source_run_key", manifest["run_key"])
                if "product_universe" in manifest:
                    baseline = run.PROJECT.parent / "inputs" / "original_model" / period
                    label = "Original Eurex instrument fit"
                else:
                    baseline = run.DEFAULT_OUTPUT / period / settings.get("baseline_run_key", source_key)
                    label = "Original CME reference fit"
                frozen = json.loads((baseline / "frozen_training.json").read_text())
                if (not set(context["frozen"]["train_events"]).issubset(frozen["train_events"]) or
                        set(frozen["train_events"]) & set(context["samples"]["test"]["names"]) or
                        sha256_file(baseline / "final_fits.pkl") != frozen["fit_sha256"]):
                    raise ValueError(f"{period} baseline fit provenance differs")
                with (baseline / "final_fits.pkl").open("rb") as stream:
                    fit = pickle.load(stream)["all"]
                base = ns["gamma_predictive_shape"](fit["x"], fit["spec"])
                final = timing_profiles(context)[MODEL_NAME]
                counts = context["samples"]["test"]["Y"]
                edges = ns["EDGES"]
                widths = np.diff(edges)
                old = timing_metrics.timing_scores(counts, base, widths)
                new = timing_metrics.timing_scores(counts, final, widths)
                diff = new.bits_per_trade - old.bits_per_trade
                total = counts.sum()
                observed = observed_density(context, "test")
                base_density, final_density = base / widths, final / widths
                rows.append({"timeframe": TITLES[period], "reference_fit": label, "baseline_K": frozen["selected_k"],
                             "final_K": context["frozen"]["selected_k"], "test_events": len(counts),
                             "baseline_bits_per_trade": old.timing_bits.sum() / total,
                             "final_bits_per_trade": new.timing_bits.sum() / total,
                             "baseline_pooled_density_tv": timing_metrics.density_tv(observed, base_density, widths),
                             "final_pooled_density_tv": timing_metrics.density_tv(observed, final_density, widths),
                             "mean_paired_gain_bits_per_trade": diff.mean(), "paired_se": diff.sem()})
                for label, values, color, style in (
                    ("Observed test", observed, TEST_COLOR, "-"),
                    (label, base_density, "#777777", ":"),
                    ("Final", final_density, MODEL_COLOR, "--"),
                ):
                    ax.stairs(values, edges, color=color, linestyle=style, label=label)
                ax.set(title=TITLES[period], xscale="log", yscale="log", xlim=(edges[0], edges[-1]),
                       xlabel="Time after announcement (µs)", ylabel="Timing density (1/µs)")
                log_density_limits(ax, observed, np.stack([base_density, final_density]))
                ax.legend(fontsize=8)
            for ax in list(axes.flat)[len(contexts):]:
                ax.set_visible(False)
            finish_figure(fig, contexts, "conditional_baseline_timing_comparison")
            return save_table(contexts, "conditional_baseline_timing_comparison", pd.DataFrame(rows))
    ''').strip() + "\n"
