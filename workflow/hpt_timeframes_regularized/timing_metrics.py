"""Score timing densities conditional on each announcement's observed total."""

import pickle

import numpy as np
import pandas as pd

from hpt_timeframes.benchmarks import MODEL_NAME


def trade_density(counts, widths):
    totals = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, totals * widths, out=np.full(counts.shape, np.nan), where=totals > 0)


def density_tv(observed, fitted, widths):
    return 0.5 * (np.abs(observed - fitted) * widths).sum(axis=-1)


def timing_scores(counts, profile, widths):
    totals = counts.sum(axis=1)
    observed = trade_density(counts, widths)
    fitted = profile / widths
    uniform_density = 1 / widths.sum()
    information = counts @ np.log2(np.maximum(fitted / uniform_density, 1e-300))
    bits = np.divide(information, totals, out=np.full(len(totals), np.nan), where=totals > 0)
    gap = 100 * np.abs(((observed - fitted) * widths).cumsum(axis=1)).max(axis=1)
    return pd.DataFrame({"observed_total": totals, "timing_bits": information,
                         "bits_per_trade": bits, "max_cdf_gap_pp": gap,
                         "density_tv": density_tv(observed, fitted, widths)})


def summarize_timing(events, groups):
    summary = events.groupby([*groups, "model"], sort=False, as_index=False).agg(
        events=("bits_per_trade", "count"), total_trades=("observed_total", "sum"),
        timing_bits=("timing_bits", "sum"), event_mean_bits_per_trade=("bits_per_trade", "mean"),
        mean_max_cdf_gap_pp=("max_cdf_gap_pp", "mean"),
        mean_event_density_tv=("density_tv", "mean"),
    )
    summary["pooled_bits_per_trade"] = summary.pop("timing_bits") / summary.total_trades
    summary["timing_rank"] = summary.groupby(groups).pooled_bits_per_trade.rank(ascending=False, method="min")
    return summary.sort_values([*groups, "timing_rank"], kind="stable")


def multiscale_timing(contexts, titles, profiles_for):
    events, diagnostics = [], []
    for period, context in contexts.items():
        ns = context["ns"]
        profiles = profiles_for(context)
        widths = np.diff(ns["EDGES"])
        for scale in context["config"]["scales_us"]:
            matrix = ns["agg_matrix"](scale)
            grid_widths = widths @ matrix
            for partition, sample in context["samples"].items():
                counts = sample["Y"] @ matrix
                pooled = trade_density(counts.sum(axis=0), grid_widths)
                for name, profile in profiles.items():
                    grid_profile = profile @ matrix
                    events.append(timing_scores(counts, grid_profile, grid_widths).assign(
                        timeframe=titles[period], partition=partition, scale_us=scale,
                        model=name, event=sample["names"], date=sample["dates"],
                    ))
                    fitted = grid_profile / grid_widths
                    gap = np.abs(((pooled - fitted) * grid_widths).cumsum())[:-1]
                    diagnostics.append({"timeframe": titles[period], "partition": partition,
                                        "model": name, "scale_us": scale,
                                        "pooled_density_tv": density_tv(pooled, fitted, grid_widths),
                                        "pooled_cdf_MAD": gap.mean(), "pooled_cdf_KS": gap.max()})
    events = pd.concat(events, ignore_index=True)
    summary = summarize_timing(events, ["timeframe", "partition", "scale_us"])
    summary = summary.merge(pd.DataFrame(diagnostics), on=["timeframe", "partition", "model", "scale_us"], validate="one_to_one")
    return events, summary


def paired_timing(events, dm_test, holm):
    rows = []
    for (timeframe, scale), group in events.groupby(["timeframe", "scale_us"], sort=False):
        scores = group.pivot(index="event", columns="model", values="bits_per_trade")
        for name in scores.columns.drop(MODEL_NAME):
            diff = (scores[MODEL_NAME] - scores[name]).dropna()
            row = {"timeframe": timeframe, "scale_us": scale, "benchmark": name,
                   "events": len(diff), "mean_difference": diff.mean(), "paired_se_mean": diff.sem(),
                   "share_events_model_better": diff.gt(0).mean(), "DM_HLN": np.nan,
                   "p_one_sided": np.nan, "p_two_sided": np.nan}
            if len(diff) > 1 and diff.std(ddof=1) > 0:
                result = dm_test(diff.to_numpy())
                row.update({key: result[key] for key in ("DM_HLN", "p_one_sided", "p_two_sided")})
            rows.append(row)
    table = pd.DataFrame(rows)
    for _, family in table.groupby("timeframe"):
        for column in ("p_one_sided", "p_two_sided"):
            p = family[column].dropna()
            if len(p):
                table.loc[p.index, f"{column}_holm"] = holm(p.to_numpy())
    return table


def cross_validated_timing(context):
    """Rescore the saved validation histograms under their corresponding frozen fold fits."""
    directory, ns = context["directory"], context["ns"]
    cv_dir = next(path for path in directory.glob("cv_*") if path.is_dir())
    sample = context["samples"]["train"]
    selection = context["selection"].set_index("K")
    names, counts = pd.Index(sample["names"]), sample["Y"]
    widths = np.diff(ns["EDGES"])
    rows = []
    for k in selection.index:
        folds = pd.read_csv(cv_dir / f"fits_all_K{k}.csv").set_index("fold")
        validation = context["cv_scores"].loc[lambda x: x.K.eq(k), ["event", "fold"]]
        if validation.event.duplicated().any() or set(validation.event) != set(names):
            raise ValueError(f"Unexpected validation membership for K={k} in {directory}")
        for fold, group in validation.groupby("fold"):
            training = set(names) - set(group.event)
            candidates = []
            for path in sorted((directory / "cache").glob(f"*_cvfold{fold}_all_K{k}_*.pkl")):
                with path.open("rb") as stream:
                    fit = pickle.load(stream)
                if set(fit["names"]) == training and np.isclose(
                        fit["objective"], folds.loc[fold, "objective"], rtol=1e-12, atol=1e-10):
                    candidates.append(fit)
            if not candidates or any(not np.array_equal(candidates[0]["x"], f["x"]) for f in candidates):
                raise ValueError(f"Could not identify the saved K={k}, fold {fold} fit in {directory}")
            fit = candidates[0]
            profile = ns["gamma_predictive_shape"](fit["x"], fit["spec"])
            scored = timing_scores(counts[names.get_indexer(group.event)], profile, widths)
            rows.append(scored.assign(K=k, fold=fold, event=group.event.to_numpy()))
    events = pd.concat(rows, ignore_index=True)
    by_event = events.pivot(index="event", columns="K", values="bits_per_trade")
    means = by_event.mean()
    manifest = context["manifest"]
    passes_screen = selection.reliable
    if manifest["venue"] == "EUREX":
        passes_screen = selection.folds_converged.ge(manifest["selection"]["min_converged_folds"])
    eligible = selection.index[passes_screen]
    if eligible.empty:
        eligible = selection.index
    reference = means.loc[eligible].idxmax()
    paired = by_event.sub(by_event[reference], axis=0)
    table = selection[["folds_converged", "whole_set_grad_norm"]].assign(
        reliable=passes_screen, mean_bits_per_trade=means, event_se=by_event.sem(), reference_k=int(reference),
        timing_diff_vs_ref=paired.mean(), paired_se=paired.sem(),
    )
    return events, table.reset_index()
