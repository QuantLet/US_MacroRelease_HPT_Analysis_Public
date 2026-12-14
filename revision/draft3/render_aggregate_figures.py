"""Render manuscript figures for which aggregate plot data can be shared."""
import matplotlib.pyplot as plt
import pandas as pd

from illustrations import render_ranks, render_surprise
from manuscript_tables import RESULTS, read
from manuscript_timing_tables import LABELS, plot_timing_scores
from timing_evidence import finish_density_figure, plot_density_panel


def main():
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    render_ranks(read("rank_profile"))
    render_surprise(read("surprise_bins"))
    plt.rcdefaults()
    scores = read("timing_scores")
    plot_timing_scores(scores, archived=True)
    diagnostics = read("fit_diagnostics").set_index("sample")
    sensitivity = read("timing_sensitivity").iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained", sharey=True)
    for ax, (period, label) in zip(axes, LABELS.items(), strict=True):
        bench = scores.loc[scores["sample"].eq(label) & scores.key.ne("mixture")]
        best = bench.loc[bench.pooled.idxmax(), "key"]
        profile = pd.read_csv(RESULTS / f"{period}_profiles.csv", float_precision="round_trip")
        plot_density_panel(ax, profile, label, int(diagnostics.loc[label, "retained_K"]),
                           best, int(sensitivity.K))
    axes[0].set_ylabel("Density per µs")
    finish_density_figure(fig, axes)


if __name__ == "__main__":
    main()
