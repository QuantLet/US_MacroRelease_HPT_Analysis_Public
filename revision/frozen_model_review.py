"""Audit saved timeframe fits without refitting or changing their reported K."""

import ast
import json
import logging
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

from reaction_data import NATIVE
from release_surprise_settings import PMI
from surprise_estimates import estimate
from timing_review import paired_ci


def read_json(path):
    return json.loads(path.read_text())


def selected_directory(root):
    return root / read_json(root / "latest.json")["run_key"]


def source_shape(root, read_cells, source_cell):
    code = source_cell(read_cells(root / "HPT_Model_vs_Benchmarks_Tests.ipynb"), "Scale aggregation")
    code = code.replace('phase_q(d["ell"], d["shape"], LN_EDGES)',
                        'phase_q(d["ell"], d["shape"], d["power"], LN_EDGES)')
    code = code.replace('R=R_SHAPE_MC, seed=0):', 'R=R_SHAPE_MC, seed=0, phase_shares=False):')
    code = code.replace('    return sh.mean(0)',
                        '    return (A / A.sum(1, keepdims=True)).mean(0) if phase_shares else sh.mean(0)')
    nodes = [node for node in ast.parse(code).body
             if isinstance(node, ast.FunctionDef) and node.name == "gamma_predictive_shape"]
    if len(nodes) != 1:
        raise ValueError("Timing profile source unavailable")
    return ast.Module(body=nodes, type_ignores=[])


def component_responsibilities(ns, fit):
    spec = ns["spec_of"](fit)
    decoded = ns["decode"](fit["x"], spec)
    q = ns["phase_q"](decoded["ell"], decoded["shape"], decoded["power"], ns["LN_EDGES"])[0]
    prior = ns["gamma_predictive_shape"](fit["x"], spec, phase_shares=True)
    weighted = q * prior[:, None]
    responsibilities = np.divide(weighted, weighted.sum(axis=0),
                                 out=np.zeros_like(weighted), where=weighted.sum(axis=0) > 0)
    return responsibilities


def run_frozen_checks(workflow, events, trades, rng):
    sys.path.insert(0, str(workflow))
    from hpt_timeframes import run
    from hpt_timeframes.benchmarks import MODEL_NAME
    from hpt_timeframes_regularized import regularization
    from hpt_train_validation import execute, read_cells, sha256_file, source_cell

    root = Path(workflow) / "hpt_timeframes_regularized"
    pointer = Path(read_json(root / "analysis" / "latest.json")["report_directory"]).name
    report = root / "analysis" / pointer / "tables"
    audit = pd.read_csv(report / "cross_validation.csv")
    phases = pd.read_csv(report / "conditional_phase_contributions.csv")
    headline = pd.read_csv(report / "headline_results.csv")
    shape = source_shape(workflow, read_cells, source_cell)
    venues = {}
    candidates, stability, phase_rows, final_starts, previous_k = [], [], [], [], []
    for period, title in zip(run.PERIODS, headline.timeframe, strict=True):
        model_run = selected_directory(root / "runs" / period.name)
        manifest = read_json(model_run / "manifest.json")
        frozen = read_json(model_run / "frozen_training.json")
        if manifest["name"] != period.name or frozen["selected_k"] != manifest["selection"]["fixed_k"]:
            raise ValueError("Final model pointer does not match the fixed-K run")
        if period.venue not in venues:
            venues[period.venue] = run.load_venue(period.venue)
        source_ns, source, provenance = venues[period.venue]
        if provenance["input_sha256"] != manifest["input_sha256"]:
            raise ValueError(f"Input changed for {period.name}")
        ns = dict(source_ns, RUN_DIR=model_run, WORKERS=1, R_SHAPE_MC=4096,
                  logger=logging.getLogger(f"revision.{period.name}"))
        for prefix in ("Engine 1", "Engine 2"):
            if provenance["source_cells_sha256"][prefix] != manifest["source_cells_sha256"][prefix]:
                raise ValueError(f"Source changed for {period.name}/{prefix}")
            execute(source[prefix], ns, f"<{period.name} {prefix}>")
        if settings := manifest.get("amplitude_regularization"):
            if sha256_file(Path(regularization.__file__)) != settings["objective_source_sha256"]:
                raise ValueError("Regularization source changed")
            regularization.install_objective(ns, settings["strength"])
        execute(shape, ns, "<existing predictive timing shape>")
        members = pd.read_csv(model_run / "split_events.csv", parse_dates=["date"])
        test = members.loc[members.partition.eq("test")]
        names = test.event.tolist()
        counts = ns["Y_ALL"][[ns["EVENT_NAMES"].index(name) for name in names]]
        totals = counts.sum(axis=1)
        if not np.array_equal(totals, test.trades.to_numpy()) or set(names).intersection(frozen["train_events"]):
            raise ValueError(f"Test membership or counts disagree for {period.name}")
        uniform = np.diff(ns["EDGES"])
        uniform /= uniform.sum()
        if sha256_file(model_run / "final_fits.pkl") != frozen["fit_sha256"]:
            raise ValueError("Final fit hash disagrees")
        with (model_run / "final_fits.pkl").open("rb") as stream:
            fit = pickle.load(stream)["all"]
        final = ns["gamma_predictive_shape"](fit["x"], fit["spec"])
        final_scores = counts @ np.log2(np.maximum(final, 1e-300) / uniform)
        if period.venue == "EUREX":
            source_key = manifest["selection"].get("cv_source_run_key")
            if source_key:
                previous = model_run.parent / source_key
                previous_frozen = read_json(previous / "frozen_training.json")
                previous_manifest = read_json(previous / "manifest.json")
                path = previous / "final_fits.pkl"
                if (previous_manifest["input_sha256"] != manifest["input_sha256"]
                        or previous_frozen["train_events"] != frozen["train_events"]
                        or sha256_file(path) != previous_frozen["fit_sha256"]):
                    raise ValueError("The previous top-15 fit has different training provenance")
                with path.open("rb") as stream:
                    prior_fit = pickle.load(stream)["all"]
                prior = ns["gamma_predictive_shape"](prior_fit["x"], prior_fit["spec"])
                prior_scores = counts @ np.log2(np.maximum(prior, 1e-300) / uniform)
                prior_native = pd.read_csv(previous / "test_scores.csv").set_index("event")
                final_native = pd.read_csv(model_run / "test_scores.csv").set_index("event")
                for native in (prior_native, final_native):
                    if set(native.index) != set(names) or not np.array_equal(native.loc[names, "trades"], totals):
                        raise ValueError("Top-15 fits have different held-out inputs")
                diff = (final_scores - prior_scores) / totals
                previous_k.append(dict(
                    timeframe=title, prior_k=prior_fit["spec"]["K"], final_k=fit["spec"]["K"],
                    test_events=len(names), test_trades=totals.sum(),
                    prior_pooled_timing_bits=prior_scores.sum() / totals.sum(),
                    final_pooled_timing_bits=final_scores.sum() / totals.sum(),
                    mean_paired_timing_gain=diff.mean(), paired_se=diff.std(ddof=1) / np.sqrt(len(diff)),
                    prior_timing_tv=.5 * np.abs(counts.sum(axis=0) / totals.sum() - prior).sum(),
                    final_timing_tv=.5 * np.abs(counts.sum(axis=0) / totals.sum() - final).sum(),
                    prior_joint_log_score=prior_native.log_score.sum(),
                    final_joint_log_score=final_native.log_score.sum(),
                ))
            for path in sorted((model_run / "cache").glob(f"*final_all_K{frozen['selected_k']}_*_R2048_*.pkl")):
                with path.open("rb") as stream:
                    candidate = pickle.load(stream)
                if candidate["names"] != frozen["train_events"] or candidate["spec"] != fit["spec"]:
                    raise ValueError("Final starts differ in training membership or model specification")
                p = ns["gamma_predictive_shape"](candidate["x"], candidate["spec"])
                scores = counts @ np.log2(np.maximum(p, 1e-300) / uniform)
                final_starts.append(dict(
                    timeframe=title, start=candidate["start"],
                    selected=np.array_equal(candidate["x"], fit["x"]),
                    objective=candidate["objective"], projected_gradient=candidate["grad_norm"],
                    minimum_ess=candidate["min_ess"], refresh_converged=candidate["refresh_converged"],
                    strict_converged=candidate["converged"], test_events=len(totals),
                    test_pooled_bits=scores.sum() / totals.sum(),
                    mean_event_timing_difference_vs_selected=((scores - final_scores) / totals).mean(),
                ))
        cv_table = audit.loc[audit.timeframe.eq(title)].set_index("K")
        cv_choice = cv_table.index[cv_table.reliable & cv_table.timing_diff_vs_ref.ge(-cv_table.paired_se)].min()
        cv_best = int(cv_table.reference_k.iloc[0])
        cv_dir, = [d for d in model_run.glob("cv_*") if d.is_dir()]
        observed = counts.sum(axis=0) / totals.sum()
        for candidate in [*range(1, 11), "production final"]:
            if isinstance(candidate, int):
                with (cv_dir / f"whole_set_all_K{candidate}.pkl").open("rb") as stream:
                    model = pickle.load(stream)["fit"]
                if model["names"] != frozen["train_events"]:
                    raise ValueError("Candidate fitted on different events")
                predicted = ns["gamma_predictive_shape"](model["x"], model["spec"])
            else:
                predicted = final
            q = np.maximum(predicted, 1e-300)
            score = counts @ np.log2(q / uniform)
            diff = (score - final_scores) / totals
            lo, hi = paired_ci(diff, rng)
            candidates.append(dict(timeframe=title, candidate=candidate,
                                   final_k=frozen["selected_k"], training_cv_best_k=cv_best,
                                   training_cv_one_se_k=cv_choice, test_events=len(totals),
                                   test_event_mean_bits=(score / totals).mean(),
                                   test_pooled_bits=score.sum() / totals.sum(),
                                   pooled_density_tv=.5 * np.abs(observed - predicted).sum(),
                                   event_mean_diff_vs_final=diff.mean(), ci_low=lo, ci_high=hi))

        benchmark_dir = selected_directory(model_run / "benchmarks")
        benchmarks = read_json(benchmark_dir / "frozen_training.json")
        profiles = {MODEL_NAME: final}
        for name, record in benchmarks["benchmarks"].items():
            path = benchmark_dir / "cache" / Path(record["path"]).name
            if sha256_file(path) != record["sha256"]:
                raise ValueError(f"Benchmark hash disagrees for {period.name}/{name}")
            with path.open("rb") as stream:
                model = pickle.load(stream)
            if model["training_names"] != frozen["train_events"]:
                raise ValueError("Benchmark training membership differs")
            profiles[name] = model["model"]["q"]
        for fraction in (0., .001, .01):
            for name, profile in profiles.items():
                p = profile / profile.sum()
                zero = p <= 0
                q = (1 - fraction) * p + fraction * uniform
                scores = counts @ np.log2(np.maximum(q, 1e-300) / uniform)
                stability.append(dict(timeframe=title, model=name, uniform_mass=fraction,
                                      zero_probability_bins=zero.sum(), test_trades_in_zero_bins=counts[:, zero].sum(),
                                      min_positive_bin_mass=p[~zero].min(),
                                      test_events=len(totals), test_pooled_bits=scores.sum()/totals.sum(),
                                      test_event_mean_bits=np.mean(scores/totals)))

        phase_info = phases.loc[phases.timeframe.eq(title)].sort_values("linear_peak_in_window_us").iloc[0]
        phase = int(phase_info.phase)
        responsibilities = component_responsibilities(ns, fit)[phase - 1]
        marks = trades.loc[
            trades.venue.eq(period.venue) & trades.event.isin(names) & trades.delay_ns.gt(0)
            & trades.delay_ns.le(100_000_000) & trades.currency.eq(NATIVE[period.venue])
            & trades.gross_pnl.notna()
        ].copy()
        # Reuse the native bin edges. Delays are strictly positive and in the capture window.
        edges = ns["EDGES"]
        idx = np.searchsorted(edges, marks.delay_ns.to_numpy() / 1000, side="right") - 1
        weights = responsibilities[np.clip(idx, 0, len(responsibilities) - 1)]
        marks["phase_gross_pnl"] = weights * marks.gross_pnl
        marks["phase_mark_notional"] = weights * marks.mark_notional
        sums = marks.groupby("event")[["phase_gross_pnl", "phase_mark_notional"]].sum()
        phase_mark = 1e4 * sums.phase_gross_pnl / sums.phase_mark_notional.where(
            sums.phase_mark_notional.gt(0)
        )
        for event, y in zip(names, counts, strict=True):
            phase_rows.append(dict(venue=period.venue, timeframe=title, event=event, phase=phase,
                                   phase_peak_us=phase_info.linear_peak_in_window_us,
                                   prior_share_pct=100 * phase_info.expected_trade_share,
                                   observed_trade_count=int(y.sum()), assigned_count=y @ responsibilities,
                                   assigned_share_pct=100 * (y @ responsibilities) / y.sum(),
                                   assigned_markout_bps=phase_mark.get(event, np.nan),
                                   first_phase_is_early=bool(phase_info.linear_peak_in_window_us <= 200)))

    phase_events = pd.DataFrame(phase_rows).merge(
        events[["venue", "event", "release_date", "release", "abs_surprise_sd", "merge_status", "year"]],
        on=["venue", "event"], how="left", validate="one_to_one",
    )
    marked = trades.loc[trades.gross_pnl.notna() & trades.delay_ns.gt(0) & trades.delay_ns.le(200_000)]
    phase_events = phase_events.merge(
        marked.groupby(["venue", "event"]).size().rename("observed_marked_rows_200us"),
        on=["venue", "event"], how="left", validate="one_to_one",
    )
    phase_events["observed_marked_rows_200us"] = phase_events.observed_marked_rows_200us.fillna(0).astype(int)
    phase_usable = phase_events.loc[phase_events.first_phase_is_early & phase_events.release.isin(PMI)
                                   & phase_events.merge_status.eq("matched")].assign(scope="all")
    associations = [
        estimate(sample, outcome, "OLS", "frozen earliest component on held-out ISM",
                 controls="C(release) + C(timeframe)", unit=unit)
        for _, sample in phase_usable.groupby("venue")
        for outcome, unit in (("assigned_share_pct", "percentage points"),
                              ("assigned_markout_bps", "basis points"))
    ]
    return {"frozen_k_count_sensitivity": pd.DataFrame(candidates),
            "benchmark_zero_mass_sensitivity": pd.DataFrame(stability),
            "eurex_final_start_sensitivity": pd.DataFrame(final_starts),
            "eurex_previous_k_comparison": pd.DataFrame(previous_k),
            "frozen_earliest_component_events": phase_events,
            "frozen_earliest_component_surprise": pd.DataFrame(associations)}
