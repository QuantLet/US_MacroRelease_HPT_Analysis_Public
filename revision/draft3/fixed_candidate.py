"""Refit the archived candidate component counts under the new constraints.

These fits support a prespecified-size sensitivity while full training selection runs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import logging
from pathlib import Path
import pickle

from fit_timing import ROOT, cme, eurex, timeframe
from hpt_train_validation import atomic_json, atomic_pickle, execute, sha256_file

REFERENCES = {
    "eurex_from_2021": ROOT / "workflow/hpt_timeframes_regularized/runs/eurex_from_2021/b3146d7cb2423be7",
    "cme_full_80_20": ROOT / "CME_Pooled_80_20/runs/cme_full_80_20/77088ce4c59d722e",
}


def fit_one(run, output, rapid):
    ns = run["ns"]
    name = run["info"]["period"]
    dest = output / name
    (dest / "cache").mkdir(parents=True, exist_ok=True)
    logger = logging.Logger(name)
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.FileHandler(dest / "run.log"))
    ns.update(RUN_DIR=dest, PROGRESS_FILE=dest / "progress.jsonl", WORKERS=2,
              logger=logger, print=logger.info)
    for prefix in ("Engine 1", "Engine 2"):
        code = run["code"][prefix]
        if rapid and prefix == "Engine 2":
            original = 'maxiter=FIT.get("cv_maxiter", 5000) if name == "cv" else 5000'
            assert code.count(original) == 1
            code = code.replace(original, "maxiter=160")
        execute(code, ns, prefix)
    if rapid:
        ns["STAGES"] = dict(ns["STAGES"], final=[("final", 2048, 0.5, 1)])
    from hpt_timeframes_regularized.regularization import install_objective
    install_objective(ns, 2.0)
    with (REFERENCES[name] / "final_fits.pkl").open("rb") as stream:
        archived = pickle.load(stream)["all"]
    k = archived["spec"]["K"]
    spec = asdict(ns["make_spec"](k, re_first=True))
    assert spec == archived["spec"] and set(archived["names"]) == set(ns["EVENT_NAMES"])
    common = dict(Y=ns["Y_ALL"], names=ns["EVENT_NAMES"], spec=spec, stage_set="final")
    tasks = [
        ns["job"]("fit", "warm final", dict(common, tag=f"warm_K{k}", start=-1, theta0=archived["x"])),
        ns["job"]("fit", "perturbed final", dict(common, tag=f"start_K{k}", start=0,
                                                 theta0=archived["x"] + .01)),
    ]
    completed = ns["run_tasks"](tasks, label="fixed-candidate")
    starts = list(completed.values())
    fit = timeframe.best_gradient_fit(starts, ns["FIT"]["grad_tol"])
    if fit.get("error"):
        raise RuntimeError(f"{name}: {fit['error']}")
    path = dest / "final_fits.pkl"
    atomic_pickle(path, {"all": fit})
    import pandas as pd
    columns = ("tag", "objective", "grad_norm", "min_ess", "n_warnings", "converged")
    pd.DataFrame([{field: start.get(field) for field in columns} for start in starts]).to_csv(
        dest / "final_starts.csv", index=False
    )
    run["records"].to_csv(dest / "split_events.csv", index=False)
    atomic_json(dest / "manifest.json", dict(run["manifest"], fixed_candidate=k, rapid=rapid,
                                              executed_stages=ns["STAGES"]["final"], initializer_sha256=sha256_file(REFERENCES[name]/"final_fits.pkl")))
    atomic_json(dest / "frozen_training.json", {
        "fit_sha256": sha256_file(path), "passes_cv_reliability_gate": None,
        "training_grad_norm": float(fit["grad_norm"]), "training_min_ess": float(fit["min_ess"]),
        "training_warnings": int(fit["n_warnings"]),
        "training_converged": bool(fit["grad_norm"] <= ns["FIT"]["grad_tol"]),
        "fixed_candidate": True, "rapid": rapid,
        "refresh_converged": bool(fit["refresh_converged"]), "engine_converged": bool(fit["converged"]),
    })
    print(name, k, fit["grad_norm"], fit["min_ess"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--venue", choices=("EUREX", "CME"))
    parser.add_argument("--rapid", action="store_true", help="use one proposal refresh and capped optimizer")
    args = parser.parse_args()
    timeframe.configure_runtime()
    runs = []
    if args.venue != "CME":
        runs.append(eurex(args.directory))
    if args.venue != "EUREX":
        runs.append(cme())
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(fit_one, run, args.directory, args.rapid) for run in runs]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
