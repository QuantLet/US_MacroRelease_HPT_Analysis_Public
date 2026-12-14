"""Fit a single CME timing distribution on an isolated chronological split."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parent / "workflow"
OUTPUT = HERE / "runs"
sys.path.insert(0, str(WORKFLOW))
sys.path.insert(0, str(HERE.parent / "revision"))

from hpt_timeframes import run as timeframe

PERIOD = timeframe.Period("cme_full_80_20", "CME")
SHAPE_DRAWS = 4096
CV_DRAWS = 256


def install_shape(ns):
    from frozen_model_review import source_shape
    from hpt_train_validation import execute, read_cells, source_cell

    ns["R_SHAPE_MC"] = SHAPE_DRAWS
    execute(source_shape(WORKFLOW, read_cells, source_cell), ns, "<frozen predictive shape>")


def select_by_shape(ns):
    from hpt_timeframes_regularized.timing_metrics import cross_validated_timing

    cv = ns["load_cv_results"]()
    tolerance = ns["FIT"]["grad_tol"]
    folds = cv["fits"].assign(passed=cv["fits"].grad_norm.le(tolerance))
    selection = folds.groupby("K").passed.sum().rename("folds_converged").reset_index()
    selection["whole_set_grad_norm"] = [
        cv["whole"]["all", k]["fit"]["grad_norm"] for k in selection.K
    ]
    selection["reliable"] = selection.folds_converged.ge(timeframe.MIN_CONVERGED_FOLDS)
    context = dict(
        directory=ns["RUN_DIR"], ns=ns, selection=selection,
        samples={"train": {"Y": ns["Y_ALL"], "names": ns["EVENT_NAMES"]}},
        cv_scores=cv["scores"], manifest={"venue": "CME"},
    )
    events, table = cross_validated_timing(context)
    if not ns["np"].isfinite(table.mean_bits_per_trade).all():
        raise ValueError("Nonfinite timing scores during K selection.")
    selected = int(table.reference_k.iloc[0])
    table["selected"] = table.K.eq(selected)
    if not table.reliable.any():
        ns["logger"].warning("No candidate met the two-fold gradient screen. Used the best finite timing score.")
    ns["_dump_csv"](events, ns["RUN_DIR"] / "cv_timing_by_announcement.csv")
    return table, selected


def plot_shape_cv(table, selected, plt, period, directory):
    fig, ax = plt.subplots(figsize=(7.7, 4), layout="constrained")
    ax.errorbar(table.K, table.timing_diff_vs_ref, yerr=table.paired_se, fmt="o-", capsize=3)
    ax.scatter(table.loc[~table.reliable, "K"], table.loc[~table.reliable, "timing_diff_vs_ref"],
               facecolors="white", edgecolors="#333333", zorder=3, label="Below gradient screen")
    ax.axhline(0, color="#888888", linewidth=.8)
    ax.axvline(selected, color="#536575", linestyle=":", label=f"Selected K = {selected}")
    ax.set(title="Pooled CME training validation", xlabel="Number of components", xticks=table.K,
           ylabel="Timing score difference (bits per trade ±1 paired SE)")
    ax.legend(frameon=False)
    fig.savefig(directory / "cv_scores.png", dpi=160)
    plt.close(fig)


def prepare():
    ns, code, provenance = timeframe.load_venue("CME")
    ns["FIT"] = dict(ns["FIT"], cv_maxiter=180, cv_newton_maxiter=3)
    ns["STAGES"] = dict(ns["STAGES"], cv=[("cv", CV_DRAWS, 1.0, 0)])
    ns["N_STARTS_CVFULL"] = 1
    ns["N_STARTS_FINAL"] = 2
    engine = code["Engine 2"]
    old_limit = "options=dict(maxiter=5000, maxcor=30, gtol=1e-5, ftol=1e-15)"
    old_polish = 'on_iter=lambda it, fv, gn: beat.set(phase="newton", newton_iter=it, newton_pgrad=gn)'
    assert engine.count(old_limit) == engine.count(old_polish) == 1
    engine = engine.replace(old_limit, 'options=dict(maxiter=FIT["cv_maxiter"] if name == "cv" else 5000, '
                            'maxcor=30, gtol=1e-5, ftol=1e-15)')
    code["Engine 2"] = engine.replace(
        old_polish, 'max_iter=FIT["cv_newton_maxiter"] if stages[-1][0] == "cv" else 50,\n'
        "                                 " + old_polish,
    )
    cv = code["Cross-validation"]
    old_score = 'label=f"{s}_K{K}_fold{f}"'
    assert cv.count(old_score) == 1
    code["Cross-validation"] = cv.replace(old_score, f"R={CV_DRAWS}, " + old_score)
    run = timeframe.prepare(PERIOD, (ns, code, provenance), .2, OUTPUT)
    manifest = run["manifest"]
    manifest.pop("run_key")
    manifest["selection"].update(
        objective="mean announcement-level conditional timing score",
        rule="highest score with at least two passing folds",
        fallback="highest finite score when no candidate passes",
        one_se=False, shape_draws=SHAPE_DRAWS, cv_marginal_score_draws=CV_DRAWS,
    )
    manifest["local_fit_source_sha256"] = {
        name: hashlib.sha256(code[name].encode()).hexdigest()
        for name in ("Engine 2", "Cross-validation")
    }
    manifest["isolated_runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    key = timeframe.manifest_key(manifest)
    manifest["run_key"] = key
    run.update(directory=OUTPUT / PERIOD.name / key, configure_engine=install_shape)
    return run


def report(run):
    import pandas as pd

    from hpt_timeframes.benchmarks import atomic_csv
    from hpt_timeframes_regularized.timing_metrics import timing_scores
    from hpt_train_validation import atomic_json, execute

    ns, directory = run["ns"], run["directory"]
    if "gamma_predictive_shape" not in ns:
        ns.update(RUN_DIR=directory, WORKERS=1, print=lambda *args, **kwargs: None)
        for prefix in ("Engine 1", "Engine 2"):
            execute(run["code"][prefix], ns, f"<pooled CME {prefix}>")
        install_shape(ns)
    frozen = json.loads((directory / "frozen_training.json").read_text())
    fit_path = directory / "final_fits.pkl"
    if hashlib.sha256(fit_path.read_bytes()).hexdigest() != frozen["fit_sha256"]:
        raise ValueError("Frozen model hash mismatch.")
    with fit_path.open("rb") as stream:
        fit = pickle.load(stream)["all"]
    test = run["test"]
    if set(test.event) & set(fit["names"]) or fit["names"] != frozen["train_events"]:
        raise ValueError("Invalid held-out membership.")
    edges, np = ns["EDGES"], ns["np"]
    profile = ns["gamma_predictive_shape"](fit["x"], fit["spec"])
    np.testing.assert_allclose(profile.sum(), 1)
    observed = run["test_counts"]
    scores = timing_scores(observed, profile, np.diff(edges))
    scores = scores.assign(event=test.event.to_numpy(), date=test.date.to_numpy())
    joint = pd.read_csv(directory / "test_scores.csv")
    scores = scores.merge(joint[["event", "log_score"]], on="event", validate="one_to_one")
    atomic_csv(directory / "heldout_scores.csv", scores.sort_values(["date", "event"]))
    atomic_csv(directory / "timing_profile.csv", pd.DataFrame({
        "lower_us": edges[:-1], "upper_us": edges[1:], "fitted_probability": profile,
        "training_probability": ns["Y_ALL"].sum(axis=0)/ns["Y_ALL"].sum(),
        "heldout_probability": observed.sum(axis=0)/observed.sum(),
    }))
    result = json.loads((directory / "result.json").read_text())
    result.update(
        train_dates=int(run["records"].loc[lambda f: f.partition.eq("train"), "date"].nunique()),
        test_dates=int(test.date.nunique()),
        pooled_timing_bits_per_trade=float(scores.timing_bits.sum()/observed.sum()),
        mean_announcement_timing_bits_per_trade=float(scores.bits_per_trade.mean()),
        pooled_timing_total_variation=float(.5*np.abs(observed.sum(axis=0)/observed.sum()-profile).sum()),
    )
    atomic_json(HERE / "summary.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    timeframe.configure_runtime()
    run = prepare()
    print(f"{run['info']['train_events']} training announcements, "
          f"{run['info']['test_events']} test announcements from {run['info']['test_start']}", flush=True)
    timeframe.select_k = select_by_shape
    timeframe.plot_cv = plot_shape_cv
    timeframe.run_all([run], args.workers, OUTPUT)
    report(run)


if __name__ == "__main__":
    main()
