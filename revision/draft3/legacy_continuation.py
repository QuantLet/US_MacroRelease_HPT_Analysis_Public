"""Fit the 200-microsecond continuation regression in comparable price units."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress, t
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from manuscript_tables import DEST, RESULTS, bounds, make, read

ROOT = Path(__file__).resolve().parents[2]
NAME = "legacy_price_continuation"


def observations(venue, roots):
    frame = pd.read_csv(ROOT / "Old_analysis_code" / f"{venue}_processed_individual_data.csv")
    frame = frame.loc[frame.Product.isin(roots) & frame.del_price_0_200mus.ne(0)].copy()
    assert frame.Price_0.gt(0).all() and frame.ID.is_unique
    frame["early"] = 10000 * frame.del_price_0_200mus / frame.Price_0
    frame["later"] = 10000 * (frame.del_price_200mus_30ms + frame.del_price_30_100ms) / frame.Price_0
    assert np.isfinite(frame[["early", "later"]]).all().all()
    return frame


def main():
    ranks = pd.read_csv(RESULTS / "ranking.csv")
    products = {"EUREX": ranks.loc[ranks.selected, "product"],
                "CME": "ES NQ RTY YM TN UB ZB ZF ZN ZT".split()}
    records = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True, layout="constrained")
    for ax, (venue, roots), letter in zip(axes, products.items(), ("a", "b")):
        data = observations(venue, roots)
        train, hold = train_test_split(data, test_size=.4, random_state=56)
        validation, test = train_test_split(hold, test_size=.5, random_state=56)
        fit = linregress(train.early, train.later)
        critical = t.ppf(.975, len(train)-2)
        for label, part in (("Train", train), ("Validation", validation), ("Test", test)):
            predicted = fit.intercept + fit.slope * part.early
            rmse = np.sqrt(mean_squared_error(part.later, predicted))
            score = r2_score(part.later, predicted)
            result = dict(venue=venue, partition=label, observations=len(part),
                          release_dates=part.ccyymmdd.nunique(), rmse_bp=rmse, r2=score)
            for name, se in (("slope", fit.stderr), ("intercept", fit.intercept_stderr)):
                value = getattr(fit, name) if label == "Train" else np.nan
                low, high = value-critical*se, value+critical*se
                result.update({name: value, name+"_ci_low": low, name+"_ci_high": high})
            records.append(result)
        for part, color, label in ((validation, "0.68", "Validation"), (train, "blue", "Training"), (test, "red", "Test")):
            ax.scatter(part.early, part.later, color=color, s=10, label=label)
        grid = np.linspace(train.early.min(), train.early.max(), 1000)
        ax.plot(grid, fit.intercept + fit.slope*grid, color="black", label="Linear fit")
        ax.set(xscale="symlog", yscale="symlog", xlabel="Price change, 0–200 µs (bp)",
               title=f"({letter}) {'Eurex' if venue=='EUREX' else venue}")
        ax.axhline(0, color="black", lw=.65)
        ax.axvline(0, color="black", lw=.65)
        ax.grid(alpha=.4)
    axes[0].set_ylabel("Subsequent price change through 100 ms (bp)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(DEST.parent / "figures/draft3" / f"{NAME}.png", dpi=300, transparent=True)
    plt.close(fig)
    pd.DataFrame(records).to_csv(RESULTS / f"{NAME}.csv", index=False)
    make_table()


def make_table():
    rows = [
        ["Eurex" if r.venue == "EUREX" else r.venue, r.partition, r.observations,
         r.release_dates, f"{r.rmse_bp:.2f}", f"{r.r2:.3f}",
         bounds(r.slope, r.slope_ci_low, r.slope_ci_high, 3),
         bounds(r.intercept, r.intercept_ci_low, r.intercept_ci_high, 3)]
        for r in read(NAME).itertuples()
    ]
    make(NAME, r"Price continuation after a nonzero move in the first \(200\,\us\)",
         "llrrrrrr", ["Venue","Split","Rows","Dates","RMSE (bp)",r"\(R^2\)",
         "Slope [95\\% CI]", "Intercept [95\\% CI]"], rows,
         "Each row of data is one contract on one release. Dates can occur in more than one partition. "
         "Each venue uses a 60/20/20 random row split (seed 56). The training coefficients generate "
         "all predictions. The slope is later bp per early bp and the intercept is in bp. "
         "Brackets give conventional row-level OLS intervals. The denominator of each split's "
         "squared-error comparison uses its realized mean.", placement="H")


if __name__ == "__main__":
    main()
