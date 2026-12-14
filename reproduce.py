"""Build Draft 3 exhibits from aggregates or authorized execution inputs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from shorten_tables import apply

ROOT = Path(__file__).resolve().parent
SUBMISSION = Path("Final_Submission")
RESULTS = Path("revision/draft3/results")
SOURCES = ("revision", "workflow", "CME_Pooled_80_20", "prepare_inputs.py", "refit_models.py")
CORE = (
    "inputs",
    "workflow/Event_data",
    "revision/Release_surprise_data",
    "Old_analysis_code/CME_processed_individual_data.csv",
    "Old_analysis_code/EUREX_processed_individual_data.csv",
)
CHECKPOINTS = (
    "workflow/hpt_timeframes_regularized/runs",
    "CME_Pooled_80_20/summary.json",
    "CME_Pooled_80_20/runs",
    "revision/draft3/results/timing_runs",
    "revision/draft3/results/frozen_candidates",
)


def stage(output, input_sources):
    missing = [str(source) for source in input_sources.values() if not source.exists()]
    if missing:
        raise FileNotFoundError("Required authorized inputs:\n" + "\n".join(missing))
    output.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="draft3-", dir=output))
    for name in SOURCES:
        source, target = ROOT / name, run / name
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copyfile(source, target)
    historical = run / "revision/results"
    historical.mkdir()
    shutil.copyfile(ROOT / "derived/historical/final_model_k_audit.csv",
                    historical / "final_model_k_audit.csv")
    if input_sources:
        (run / RESULTS).mkdir()
        for relative, source in input_sources.items():
            target = run / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if relative.endswith("timing_runs"):
                # Model preparation writes run metadata here.
                shutil.copytree(source, target)
            else:
                target.symlink_to(source, target_is_directory=source.is_dir())
    else:
        shutil.copytree(ROOT / "derived/aggregates", run / RESULTS)
    return run


def execute(run, *command):
    env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(run / "mpl"),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", *command], cwd=run, env=env, check=True)


def analyze_transmission(run):
    source_args = (
        "--ledger", str(RESULTS / "trade_ledger.csv.gz"),
        "--event-index", str(RESULTS / "event_index.csv"),
        "--fx", "inputs/ecb_reference_rates_2019_2025.csv",
        "--output", str(RESULTS),
    )
    script = "revision/draft3/cross_venue_transmission.py"
    execute(run, script, *source_args)
    execute(run, script, *source_args, "--all-active-equity", "--permutations", "49999")
    execute(run, "revision/draft3/distributed_lag_transmission.py", *source_args)


def verify_tables(tables):
    expected = json.loads((ROOT / "table_checksums.json").read_text())
    actual = {path.name: sha256(path.read_bytes()).hexdigest() for path in tables.glob("*.tex")}
    mismatches = [name for name in sorted(expected.keys() | actual.keys())
                  if actual.get(name) != expected.get(name)]
    if mismatches:
        raise SystemExit("Generated tables differ from reference checksums: " + ", ".join(mismatches))
    print(f"Verified {len(expected)} table checksums.")


def collect_exhibits(run, full):
    submission = run / SUBMISSION
    figures = submission / "figures/draft3"
    tables = submission / "Draft3_tables"
    verify_tables(tables)
    manifest = json.loads((ROOT / "exhibits.json").read_text())
    restricted = set(manifest["figures_requiring_core_inputs"])
    expected = set(manifest["figures"]) if full else manifest["figures"].keys() - restricted
    for name in expected:
        suffix = manifest["figure_suffixes"].get(name, ".pdf")
        if not (figures / (name + suffix)).is_file():
            raise FileNotFoundError(f"Missing generated figure: {name}")
    exhibits = run / "exhibits"
    exhibits.mkdir()
    tables.rename(exhibits / "tables")
    figures.rename(exhibits / "figures")
    (submission / "figures").rmdir()
    submission.rmdir()
    print(f"Generated {len(expected)} indexed figures. Exhibits: {exhibits}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--full", action="store_true", help="Re-estimate using locally staged authorized files")
    inputs.add_argument("--private-root", type=Path, help="Re-estimate using an external authorized input tree")
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    if args.private_root:
        input_sources = {name: args.private_root.resolve() / name for name in (*CORE, *CHECKPOINTS)}
    elif args.full:
        input_sources = {name: ROOT / "core/restricted" / name for name in CORE}
        input_sources.update({name: ROOT / "derived/restricted/checkpoints" / name for name in CHECKPOINTS})
    else:
        input_sources = {}
    run = stage(args.output.resolve(), input_sources)
    print(f"Run directory: {run}", flush=True)
    submission = run / SUBMISSION
    tables = submission / "Draft3_tables"
    tables.mkdir(parents=True)
    (submission / "figures/draft3").mkdir(parents=True)
    if input_sources:
        execute(run, "revision/draft3/executions.py")
        analyze_transmission(run)
        execute(run, "revision/draft3/legacy_continuation.py")
        for stage_name in ("benchmarks", "breaks", "models"):
            execute(run, "revision/draft3/timing_evidence.py", str(RESULTS / "timing_runs"),
                    "--stage", stage_name, "--fixed-fits", str(RESULTS / "frozen_candidates"))
        execute(run, "revision/draft3/manuscript_tables.py")
        execute(run, "revision/draft3/manuscript_timing_tables.py")
    else:
        sys_path = "import sys; sys.path.insert(0, 'revision/draft3'); "
        execute(run, "revision/draft3/manuscript_tables.py")
        execute(run, "-c", sys_path + "from legacy_continuation import make_table; make_table(); "
                "from manuscript_timing_tables import timing_model, change_points; "
                "timing_model(plot=False); change_points()")
        execute(run, "revision/draft3/render_aggregate_figures.py")
    execute(run, "revision/draft3/transmission_tables.py")
    apply(tables)
    collect_exhibits(run, full=bool(input_sources))


if __name__ == "__main__":
    main()
