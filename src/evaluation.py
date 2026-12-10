"""The split, the score and the alpha checks for the closing-auction model.

The split is by trading day and was fixed before any model was fit:
  days 0-399    fit the models;
  days 400-439  choose the number of trees and compare models;
  days 440-480  one final check, after every choice is made.
Kaggle's hidden test data, which comes after day 480, is the final exam.

The target and every prediction are in basis points: the stock's move over the next 60 seconds minus the
move of the index over the same 60 seconds.
"""

import numpy as np
import pandas as pd

TRAIN_DAYS = (0, 399)
CHOOSE_DAYS = (400, 439)
FINAL_DAYS = (440, 480)
SNAPSHOT = ["date_id", "seconds_in_bucket"]   # all stocks at one moment


def days(df, span):
    """Rows of `df` whose `date_id` lies in the inclusive range `span`."""
    return df[df["date_id"].between(*span)]


def mae(actual, predicted):
    """Mean absolute error in basis points - the competition's score. Rows with a missing target are left out."""
    error = (np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float))
    return float(np.nanmean(np.abs(error)))


def snapshot_ic(frame, prediction="prediction", target="target"):
    """Rank correlation between prediction and target across the stocks of each snapshot (the information
    coefficient). Returns a Series indexed by (date_id, seconds_in_bucket)."""
    data = frame[SNAPSHOT + [prediction, target]].dropna()
    ranks = data.groupby(SNAPSHOT)[[prediction, target]].rank()      # Spearman = Pearson on the ranks
    ranks[SNAPSHOT] = data[SNAPSHOT]
    return ranks.groupby(SNAPSHOT).apply(lambda group: group[prediction].corr(group[target]))


def decile_table(frame, prediction="prediction", target="target", buckets=10):
    """Mean target by prediction bucket, with the buckets formed inside each snapshot (bucket 1 holds the
    lowest predictions). A model with ranking skill shows mean targets that rise from bucket 1 to the last."""
    data = frame[SNAPSHOT + [prediction, target]].dropna().copy()
    place = data.groupby(SNAPSHOT)[prediction].rank(pct=True, method="first")
    data["bucket"] = np.ceil(place * buckets).clip(1, buckets).astype(int)
    return data.groupby("bucket").agg(mean_prediction=(prediction, "mean"), mean_target=(target, "mean"), rows=(target, "size"))


def spread_table(frame, shares=(1.0, 0.5, 0.1, 0.01), prediction="prediction", target="target"):
    """The move captured by trading in the predicted direction, against half the bid-ask spread.

    For the rows with the largest predictions in absolute size (all rows, the top half, the top 10%, the top
    1%): the average move in the predicted direction, sign(prediction) * target, and the average half spread
    a trade would pay to get in. Both in basis points. A description only: no fill model, no exit cost.
    """
    data = frame[[prediction, target, "half_spread"]].dropna()
    size = data[prediction].abs()
    rows = {}
    for share in shares:
        chosen = data[size >= size.quantile(1 - share)]
        captured = (np.sign(chosen[prediction]) * chosen[target]).mean()
        rows[f"top {share:.0%} by size of prediction"] = {
            "rows": len(chosen), "mean abs prediction": chosen[prediction].abs().mean(),
            "captured move": captured, "half spread": chosen["half_spread"].mean(),
            "captured minus half spread": captured - chosen["half_spread"].mean(),
        }
    return pd.DataFrame(rows).T
