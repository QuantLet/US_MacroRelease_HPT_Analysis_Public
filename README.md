# Racing the News

Replication package for *Racing the News: Nanosecond Market Microstructure at Eurex and CME*, by Rahul Tak, Stefan Schlamp, Joerg Osterrieder, and Daniel Traian Pele.

The study uses nanosecond-resolution futures execution records from Eurex and CME in 2019–2025. It examines whether executions recur immediately after scheduled U.S. macroeconomic announcements, how the side taking liquidity relates to the news surprise, and how gross ten-second markouts vary with entry time. It also compares models that forecast how executions are distributed over time conditional on the observed execution count.

## Choose a workflow

| Goal | Command | Inputs | Outputs |
| --- | --- | --- | --- |
| Regenerate exhibits from the public archive | `python reproduce.py` | Saved aggregate CSVs and the historical model-selection audit | 43 LaTeX tables and Figures 2–5 |
| Rerun the analysis with authorized data | `python reproduce.py --private-root /path/to/authorized-workspace --output /path/to/private-output` | Authorized venue captures, auxiliary inputs, and frozen model fits | 43 LaTeX tables, all seven indexed figures, and intermediate results |

The archive run regenerates the exhibits from saved estimates. Re-estimating the results and regenerating Figure 1 and both price-continuation figures requires the authorized inputs.

## Get started

Clone the repository and run the remaining commands from its root.

```bash
git clone https://github.com/QuantLet/US_MacroRelease_HPT_Analysis_Public.git
cd US_MacroRelease_HPT_Analysis_Public
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

[requirements.txt](requirements.txt) lists the pinned dependencies. The full workflow uses symbolic links when staging inputs, so run it on macOS, Linux, or a WSL filesystem that supports them. Each invocation creates a fresh `draft3-*` directory under `build/` or the location passed to `--output` and prints its path.

## Find a table, figure, or result

- [Exhibit index](exhibits.json) maps manuscript tables, figures, and selected text results to the datasets behind them.
- [Data dictionary](DATA.md) describes the aggregate CSVs, fields, coverage, and intermediate datasets.
- [Reference table checksums](table_checksums.json) stores the SHA-256 checksums for all 43 LaTeX tables. The runner compares the generated tables against this file and stops if a table is missing, extra, or differs from its reference.

Inside the printed run directory, look for:

| Output path | Contents |
| --- | --- |
| `exhibits/tables/` | The generated LaTeX tables |
| `exhibits/figures/` | The generated figures. The full run also writes the auxiliary `late_eurex.pdf`. |
| `revision/draft3/results/` | Working CSVs and model outputs. In archive mode this directory begins with the saved aggregate CSVs. In full mode it also contains restricted intermediate data. |

A successful archive run prints `Verified 43 table checksums.` and `Generated 4 indexed figures.` followed by the exhibit directory. A successful full run reports seven indexed figures.

## Full replication with authorized data

```bash
python reproduce.py --private-root /path/to/authorized-workspace --output /path/to/private-output
```

Use a writable private location outside the clone for the output directory. The full workflow:

1. Screens announcement captures, ranks Eurex futures, matches releases to consensus data, and constructs the execution ledger and release-level panel.
2. Estimates execution activity, gross markouts, calendar-control comparisons, signed bond flow, and price continuation. It also runs the separate legacy 200-microsecond analysis using processed contract extracts.
3. Fits the timing benchmarks and objective breakpoint models. It verifies and scores the frozen mixture fits on the corresponding held-out releases.
4. Re-estimates the cross-venue equity sign comparison, the 139-date lag permutation, and the distributed-lag count models.
5. Regenerates the manuscript tables and figures and checks the table fingerprints.

### Cross-venue and fitted-peak exhibits

The tables `mixture_peaks.tex`, `transmission.tex`, and `transmission_timing.tex` are generated in both modes. The fitted-peak table uses the existing fitted rows of the mode CSVs. The direction table converts all Eurex notionals to EUR before comparing signs. Its primary 37–47 ms comparison gives 63/78 agreements overall, 11/11 when early Eurex flow opposed the CME move, and 12/14 when no Eurex equity trades occurred in the first 10 ms.

The timing table reports the independently reconstructed tests rather than the unverified 132-date lag statistic. The primary distributed-lag model controls for recent Eurex activity and tests the curve jointly over 1–60 ms, with inference clustered by release date. The 139-date permutation retains dates with equity trades at both venues, including dates with zero eligible lag pairs, and reports a global scan-adjusted probability. The primary model and permutation tests do not reject at 5%.

To rerun only these analyses using an existing authorized execution ledger and event index, pass `--ledger`, `--event-index`, `--fx`, and `--output` to [cross_venue_transmission.py](revision/draft3/cross_venue_transmission.py) and [distributed_lag_transmission.py](revision/draft3/distributed_lag_transmission.py). Use `--all-active-equity --permutations 49999` on a second invocation of the cross-venue script for the 139-date tests. The archive publishes only aggregate output. The private run also saves an unindexed distributed-lag curve graphic in its working results directory.

The runner recomputes intermediate results from the staged inputs. The separate [fit_timing.py](revision/draft3/fit_timing.py) and [fixed_candidate.py](revision/draft3/fixed_candidate.py) scripts contain the mixture-refitting code. The early Eurex model uses its historical training folds.

### Authorized input layout

Place the following paths directly under the external root, preserving their relative layout. The runner lists any missing inputs before starting the analysis.

| Path under the external root | Contents |
| --- | --- |
| `inputs/` | Eurex captures, five calendar-offset controls, FX rates, product rankings, and historical timing inputs |
| `workflow/Event_data/` | CME release captures and historical timing extract |
| `revision/Release_surprise_data/` | Consensus and realized values for ISM Manufacturing, ISM Services, payrolls, and FOMC decisions |
| `Old_analysis_code/CME_processed_individual_data.csv` and `Old_analysis_code/EUREX_processed_individual_data.csv` | Contract extracts for the legacy price-continuation analysis |
| `workflow/hpt_timeframes_regularized/runs/` | Historical timing runs |
| `CME_Pooled_80_20/summary.json` and `CME_Pooled_80_20/runs/` | Pooled CME fit index and fit archive |
| `revision/draft3/results/timing_runs/` and `revision/draft3/results/frozen_candidates/` | Timing checkpoints and frozen candidate fits |

For an existing private setup, `--full` also supports the first four rows under `core/restricted/` and the remaining rows under `derived/restricted/checkpoints/`.

## Repository map

| Location | Role |
| --- | --- |
| [`reproduce.py`](reproduce.py) | Entry point for archive and full replication |
| [`revision/draft3/`](revision/draft3) | Sample construction, execution analysis, estimation, scoring, and exhibit generation |
| [`revision/`](revision) | Shared surprise, calendar-control, breakpoint, and benchmark routines |
| [`workflow/`](workflow) and [`CME_Pooled_80_20/`](CME_Pooled_80_20) | Timing engines, benchmark code, and research notebooks |
| [`derived/aggregates/`](derived/aggregates) and [`derived/historical/`](derived/historical) | 76 aggregate CSVs and the historical early Eurex model-selection audit |

## Data access

The public package contains the aggregate CSVs and historical model-selection audit. Access to the venue captures, release-level and execution-level intermediates, supporting inputs, and model checkpoints is governed by the applicable data agreements. Use trusted copies of the authorized inputs and checkpoints because some files use Python pickle.
