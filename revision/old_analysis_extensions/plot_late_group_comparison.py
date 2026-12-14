"""Compare the Eurex equity and sovereign futures profiles on common ISM dates."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from analyze import LATE_WINDOWS, load_inputs, select_window

HERE = Path(__file__).resolve().parent
EQUITY = "Equity-index futures"
BONDS = "Government-bond futures"
DIFFERENCE = "Equity minus bonds"
COLORS = {EQUITY: "#14756b", BONDS: "#435484", DIFFERENCE: "#3c4857"}
INK, MUTED, GRID = "#182a3b", "#465869", "#e2e8ed"
WINDOW_SHADE = "#f4e7c8"
PRODUCTS = {
    EQUITY: {
        "FESX": "EURO STOXX 50", "FDAX": "DAX", "FDXM": "Mini-DAX",
        "FSMI": "Swiss Market Index", "FXXP": "STOXX Europe 600", "FESB": "EURO STOXX Banks",
    },
    BONDS: {
        "FGBS": "Euro-Schatz", "FGBM": "Euro-Bobl", "FGBL": "Euro-Bund", "FGBX": "Euro-Buxl",
        "FOAT": "French OAT", "FBTS": "Short-term Italian BTP", "FBTP": "Long-term Italian BTP",
    },
}
METRICS = {
    "executions": ("Executions per release", ""),
    "eur_millions": ("Executed notional per release", " (€m)"),
}
EDGES_MS = np.arange(LATE_WINDOWS["left"][0] // 1000, LATE_WINDOWS["right"][1] // 1000 + 1)


def event_profiles(sample, event_ids):
    """Return event-by-millisecond arrays using open-left, closed-right windows."""
    dims = (len(event_ids), len(EDGES_MS) - 1)
    event = event_ids.get_indexer(sample.event_id)
    cell = np.searchsorted(EDGES_MS * 1_000_000, sample.delay_ns, side="left") - 1
    eur = sample.currency.eq("EUR").to_numpy()
    notional = sample.notional.to_numpy()[eur]
    if (event < 0).any() or (cell < 0).any() or (cell >= dims[1]).any():
        raise ValueError("An execution falls outside the common date or time window.")
    if not np.isfinite(notional).all() or (notional <= 0).any():
        raise ValueError("Missing or invalid eligible euro notional.")
    counts = np.zeros(dims)
    values = np.zeros(dims)
    np.add.at(counts, (event, cell), 1)
    np.add.at(values, (event[eur], cell[eur]), notional / 1e6)
    return {"executions": counts, "eur_millions": values}


def local_windows(values):
    windows = np.split(values, [(limits[1] // 1000) - EDGES_MS[0]
                                for limits in (LATE_WINDOWS["left"], LATE_WINDOWS["center"])], axis=1)
    return np.column_stack([window.sum(axis=1) for window in windows])


def interval(values, weights):
    return np.quantile(weights @ values, [.025, .975], axis=0)


def comparison_table(profiles, currency, weights):
    rows = []
    for key, quantities in profiles.items():
        for metric, values in quantities.items():
            if metric == "eur_millions" and currency.get(key) == "CHF":
                continue
            windows = local_windows(values)
            adjacent = windows[:, [0, 2]].mean(axis=1)
            excess = windows[:, 1] - adjacent
            lo, hi = interval(excess, weights)
            rows.append({
                "series": key, "metric": metric, "dates": len(values),
                "left_mean": windows[:, 0].mean(), "center_mean": windows[:, 1].mean(),
                "right_mean": windows[:, 2].mean(), "adjacent_mean": adjacent.mean(),
                "excess": excess.mean(), "ci_low": lo, "ci_high": hi,
            })
    return pd.DataFrame(rows).set_index(["series", "metric"])


def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#b8c3ca", "axes.titleweight": "bold",
        "savefig.facecolor": "white", "pdf.fonttype": 42,
    })


def save(figure, name):
    figure.savefig(HERE / f"{name}.png", dpi=175)
    figure.savefig(HERE / f"{name}.pdf")
    plt.close(figure)


def plot_profiles(profiles, weights):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    fig.subplots_adjust(left=.082, right=.979, top=.72, bottom=.24, wspace=.28)
    fig.text(.082, .924, "Eurex trading around the 37–47 ms window", fontsize=21, weight="bold")
    fig.text(.082, .867, "142 common ISM releases  •  Means in one-millisecond bins",
             fontsize=11.5, color=MUTED)
    handles = [Line2D([], [], lw=2.4, color=color, label=label) for label, color in COLORS.items()
               if label != DIFFERENCE]
    handles.append(Patch(facecolor=WINDOW_SHADE, edgecolor="none", label="37–47 ms window"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.078, .832),
               ncol=3, frameon=False, borderaxespad=0)
    times = (EDGES_MS[:-1] + EDGES_MS[1:]) / 2
    for ax, metric in zip(axes, METRICS, strict=True):
        title, unit = METRICS[metric]
        ax.axvspan(37, 47, color=WINDOW_SHADE, lw=0, zorder=0)
        for boundary in (37, 47):
            ax.axvline(boundary, color="#ceb482", lw=.8, zorder=1)
        max_height = 0
        for group in (EQUITY, BONDS):
            data = profiles[group][metric]
            average = data.mean(axis=0)
            low, high = interval(data, weights)
            max_height = max(max_height, high.max())
            ax.fill_between(EDGES_MS, np.r_[low, low[-1]], np.r_[high, high[-1]],
                            step="post", lw=0, color=COLORS[group], alpha=.14)
            ax.stairs(average, EDGES_MS, baseline=None, lw=1.7, color=COLORS[group], zorder=3)
            if group == EQUITY and metric == "executions":
                peak = int(average.argmax())
                ax.scatter(times[peak], average[peak], s=30, color=COLORS[group],
                           edgecolor="white", linewidth=.8, zorder=5)
                ax.annotate(f"Equity peak {EDGES_MS[peak]}–{EDGES_MS[peak + 1]} ms",
                            (times[peak], average[peak]), xytext=(-30, 43), textcoords="offset points",
                            ha="right", va="bottom", fontsize=9, color=COLORS[group],
                            arrowprops={"arrowstyle": "-", "lw": .8, "color": COLORS[group]})
        ax.set(xlim=(27, 57), ylim=(0, max_height * 1.13), xticks=(27, 32, 37, 42, 47, 52, 57),
               xlabel="Milliseconds after the recorded release", ylabel=f"Mean per 1 ms bin{unit}")
        ax.set_title(title, loc="left", pad=9, fontsize=13)
        ax.grid(axis="y", color=GRID, lw=.65)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, width=.6)
    fig.text(.082, .092, "Shaded bands show pointwise 95% intervals from resampling release dates.",
             fontsize=9.5, color=MUTED)
    fig.text(.082, .052, "Execution counts include CHF-denominated SMI futures. Notional uses euro-denominated contracts.",
             fontsize=9.5, color=MUTED)
    save(fig, "late_eurex_group_profiles")


def plot_excess_panel(ax, table, metric, rows):
    for i, (key, _, color) in enumerate(rows):
        if (key, metric) not in table.index:
            continue
        row = table.loc[(key, metric)]
        ax.errorbar(row.excess, i, xerr=[[row.excess - row.ci_low], [row.ci_high - row.excess]],
                    color=color, elinewidth=1.4, capsize=2.6, fmt="o", markersize=5, zorder=3)
    ax.set_ylim(len(rows) - .43, -.57)
    ax.set_yticks(range(len(rows)))
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=3, width=.6)
    ax.axvline(0, color="#788590", lw=1, zorder=2)
    ax.grid(axis="x", color=GRID, lw=.75)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


def plot_excess(table):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8),
                             gridspec_kw={"height_ratios": [1.15, 3.5]})
    fig.subplots_adjust(left=.237, right=.967, top=.82, bottom=.144, hspace=.37, wspace=.21)
    fig.text(.237, .957, "Excess activity by futures group and contract", fontsize=20, weight="bold")
    fig.text(.237, .921, "37–47 ms minus the average of 27–37 ms and 47–57 ms", fontsize=11.5, color=MUTED)
    group_rows = [(group, group, COLORS[group]) for group in (EQUITY, BONDS, DIFFERENCE)]
    product_rows = [(key, f"{key}  ·  {name}", COLORS[group])
                    for group, roots in PRODUCTS.items() for key, name in roots.items()]
    for col, metric in enumerate(METRICS):
        title, unit = METRICS[metric]
        groups, products = axes[:, col]
        groups.set_title(title + unit, loc="left", pad=10, fontsize=13)
        plot_excess_panel(groups, table, metric, group_rows)
        plot_excess_panel(products, table, metric, product_rows)
        products.set_title("Individual contracts", loc="left", pad=8, fontsize=10.5)
        products.axhline(len(PRODUCTS[EQUITY]) - .5, color=GRID, lw=.8)
        products.set_xlabel("Excess executions per release" if metric == "executions" else "Excess EUR millions per release")
        for ax, rows in ((groups, group_rows), (products, product_rows)):
            ax.set_yticklabels([label for _, label, _ in rows] if col == 0 else [])
            if col == 0:
                for label, (_, _, color) in zip(ax.get_yticklabels(), rows, strict=True):
                    label.set_color(color)
        if metric == "eur_millions":
            smi = [key for key, _, _ in product_rows].index("FSMI")
            products.text(.20, smi, "CHF-denominated", color=MUTED, fontsize=8.5, va="center",
                          transform=products.get_yaxis_transform())
    fig.text(.237, .073, "Points are means across 142 releases. Whiskers show pointwise 95% date-bootstrap intervals.",
             fontsize=9.5, color=MUTED)
    fig.text(.237, .043, "Equity minus bonds is paired by release. The upper and lower rows use different horizontal scales.",
             fontsize=9.5, color=MUTED)
    save(fig, "late_eurex_group_excess")


def load_eurex_profile_inputs():
    _, events, trades, _ = load_inputs()
    origins = events.pivot(index="event", columns="venue", values="release_timestamp_ns")
    events = events.loc[events.venue.eq("EUREX") & events.event.isin(origins.index[origins.EUREX.eq(origins.CME)])]
    events = events.sort_values("release_date")
    local = select_window(trades.loc[trades.event_id.isin(events.index)], EDGES_MS[0] * 1000, EDGES_MS[-1] * 1000)
    return events, local


def main():
    events, local = load_eurex_profile_inputs()
    profiles, currency = {}, {}
    for group, scope in ((EQUITY, "equity"), (BONDS, "government_bond")):
        subset = local.loc[local.product_group.eq(scope)]
        if set(subset["product"]) != PRODUCTS[group].keys():
            raise ValueError(f"The matched roots have changed for {group}.")
        profiles[group] = event_profiles(subset, events.index)
        for product, sample in subset.groupby("product"):
            if sample.currency.nunique() != 1:
                raise ValueError(f"Expected a single notional currency for {product}.")
            currency[product] = sample.currency.iloc[0]
            profiles[product] = event_profiles(sample, events.index)
    profiles[DIFFERENCE] = {metric: profiles[EQUITY][metric] - profiles[BONDS][metric] for metric in METRICS}
    draws = np.random.default_rng(20261130).integers(len(events), size=(4000, len(events)))
    weights = np.zeros(draws.shape)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1 / len(events))
    table = comparison_table(profiles, currency, weights)
    table.to_csv(HERE / "late_eurex_group_comparison.csv")
    set_style()
    plot_profiles(profiles, weights)
    plot_excess(table)
    print(table.loc[[EQUITY, BONDS, DIFFERENCE]].round(3).to_string())


if __name__ == "__main__":
    main()
