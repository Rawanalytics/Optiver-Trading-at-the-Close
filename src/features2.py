"""The feature groups tested in version 2, built the same way for training and for live prediction.

`make_more_features` adds five groups to the 42 features of `features.py`. Like those, every feature at a
snapshot uses only that snapshot or earlier snapshots of the same day. The one exception is the index
weights, which are estimated once from past days by `estimate_index_weights` and then held fixed.

The groups (see `reports/version2_rules.md`):
  - price gaps:        more comparisons between the auction's prices and the order book's;
  - the day so far:    each stock's own history within the day beyond 60 seconds;
  - the cross-section: each stock's rank among all stocks at the same snapshot;
  - the index:         the index-weighted move of the market and each stock's move against it;
  - which stock:       the stock's number, used by the model as a category.
"""

import numpy as np
import pandas as pd

from .features import BPS, DAY, SNAPSHOT

HORIZON = 6   # the target looks 60 seconds ahead: 6 snapshots

PRICE_GAPS = ["far_minus_wap", "near_minus_wap", "ref_minus_mid", "matched_to_book"]
DAY_SO_FAR = ["wap_change_12", "ref_change_12", "imbalance_ratio_change_12", "matched_growth_6", "matched_since_start",
              "imbalance_ratio_since_start", "wap_vol_6", "wap_vol_12", "book_imbalance_mean_6", "spread_vs_mean_6",
              "wap_range_position"]
CROSS_SECTION = ["wap_change_6_rank", "since_start_rank", "spread_rank", "book_size_rank", "far_minus_ref_rank",
                 "near_minus_ref_rank", "ref_minus_wap_rank", "matched_growth_1_rank", "market_dispersion_6",
                 "market_book_imbalance", "market_since_start", "since_start_rel", "market_buy_share"]
INDEX = ["index_weight", "index_move_1", "index_move_6", "index_since_start", "wap_change_1_vs_index",
         "wap_change_6_vs_index", "since_start_vs_index", "index_imbalance_ratio"]
WHICH_STOCK = ["stock_id"]
GROUPS2 = {"price gaps": PRICE_GAPS, "the day so far": DAY_SO_FAR, "the cross-section": CROSS_SECTION,
           "the index": INDEX, "which stock": WHICH_STOCK}
MORE_FEATURES = PRICE_GAPS + DAY_SO_FAR + CROSS_SECTION + INDEX + WHICH_STOCK
CATEGORICAL = ["stock_id"]


def estimate_index_weights(df):
    """Recover the index's weights from the data.

    The target is the stock's move over the next 60 seconds minus the index's move. So the stock's own move
    minus its target is the index's move, and it must be the same number for every stock at a snapshot. The
    index is a weighted average of the stocks, so a least-squares regression of the index's move on the
    stocks' moves returns the weights.

    `df` holds the competition columns for the days to estimate from. Returns `(weights, check)`: the weights
    as a Series indexed by `stock_id` (negative estimates set to zero, then scaled to sum to one) and a dict
    with the regression's R-squared, the sum of the raw estimates and how far the stocks disagree about the
    index's move at a snapshot (it should be close to zero).
    """
    data = df[DAY + ["seconds_in_bucket", "wap", "target"]].sort_values(DAY + ["seconds_in_bucket"])
    later = data.groupby(DAY, sort=False)["wap"].shift(-HORIZON)       # the same stock 60 seconds later
    data = data.assign(stock_move=(later / data["wap"] - 1) * BPS)
    data["index_move"] = data["stock_move"] - data["target"]
    data = data.dropna(subset=["stock_move", "index_move"])
    by_snapshot = data.groupby(SNAPSHOT)["index_move"]
    index_move = by_snapshot.median()
    moves = data.pivot_table(index=SNAPSHOT, columns="stock_id", values="stock_move").fillna(0.0)
    index_move = index_move.loc[moves.index]
    raw, *_ = np.linalg.lstsq(moves.to_numpy(), index_move.to_numpy(), rcond=None)
    fitted = moves.to_numpy() @ raw
    r_squared = 1 - ((index_move - fitted) ** 2).sum() / ((index_move - index_move.mean()) ** 2).sum()
    weights = pd.Series(raw, index=moves.columns).clip(lower=0)
    check = {"snapshots": int(len(moves)), "r_squared": float(r_squared), "sum of raw estimates": float(raw.sum()),
             "negative estimates": int((raw < 0).sum()),
             "median disagreement across stocks (bps)": float(by_snapshot.std().median())}
    return weights / weights.sum(), check


def weighted_mean(values, weight, keys):
    """Index-weighted average of `values` across the stocks of each snapshot, repeated on every row. Stocks
    with a missing value are left out and the weights of the rest are scaled up."""
    total = (values * weight).groupby(keys, sort=False).transform("sum")
    used = weight.where(values.notna()).groupby(keys, sort=False).transform("sum")
    return total / used


def make_more_features(df, base, weights):
    """Build the version 2 feature groups for every row of `df`.

    `df` holds the competition columns for one or more days (a day may be incomplete), `base` the 42 features
    of `features.make_features` for the same rows, and `weights` the index weights by `stock_id`. Returns a
    float32 DataFrame with the columns in `MORE_FEATURES`, in the same row order as `df`.
    """
    rows = df.index                                                      # the caller's row order, restored at the end
    df = df.sort_values(["date_id", "stock_id", "seconds_in_bucket"])   # history needs each stock's day in time order
    base = base.loc[df.index]
    out = pd.DataFrame(index=df.index)
    since_start = (df["wap"] - 1) * BPS        # prices are relative to the stock's weighted price at the start

    # Price gaps: where the auction would clear against where the book trades now
    mid = (df["bid_price"] + df["ask_price"]) / 2
    out["far_minus_wap"] = (df["far_price"] - df["wap"]) * BPS
    out["near_minus_wap"] = (df["near_price"] - df["wap"]) * BPS
    out["ref_minus_mid"] = (df["reference_price"] - mid) * BPS
    out["matched_to_book"] = df["matched_size"] / (df["bid_size"] + df["ask_size"])

    # The day so far, per stock. Sums over the last k snapshots are differences of running sums; the first k
    # snapshots of a day have no full window and stay missing
    history = pd.concat([df[DAY + ["wap", "reference_price", "matched_size"]],
                         base[["imbalance_ratio", "book_imbalance", "spread"]],
                         base["wap_change_1"].fillna(0).rename("move"),
                         (base["wap_change_1"].fillna(0) ** 2).rename("move_squared")], axis=1)
    by_stock = history.groupby(DAY, sort=False)
    past_12, past_6 = by_stock.shift(12), by_stock.shift(6)
    out["wap_change_12"] = (df["wap"] / past_12["wap"] - 1) * BPS
    out["ref_change_12"] = (df["reference_price"] / past_12["reference_price"] - 1) * BPS
    out["imbalance_ratio_change_12"] = base["imbalance_ratio"] - past_12["imbalance_ratio"]
    out["matched_growth_6"] = df["matched_size"] / past_6["matched_size"] - 1
    # the stock's first row of the day, carried forward (if that row's value is missing, the feature is missing:
    # taking the first value that exists would look ahead)
    first = history[["matched_size", "imbalance_ratio"]].where(by_stock.cumcount() == 0)
    first = pd.concat([df[DAY], first], axis=1).groupby(DAY, sort=False).ffill()
    out["matched_since_start"] = df["matched_size"] / first["matched_size"] - 1
    out["imbalance_ratio_since_start"] = base["imbalance_ratio"] - first["imbalance_ratio"]
    running = by_stock[["move", "move_squared", "book_imbalance", "spread"]].cumsum()
    running_by_stock = pd.concat([df[DAY], running], axis=1).groupby(DAY, sort=False)
    for k in (6, 12):
        window = running - running_by_stock.shift(k)       # sums over the last k snapshots
        variance = window["move_squared"] / k - (window["move"] / k) ** 2
        out[f"wap_vol_{k}"] = np.sqrt(variance.clip(lower=0))   # volatility of the 10-second moves
        if k == 6:
            out["book_imbalance_mean_6"] = window["book_imbalance"] / k
            out["spread_vs_mean_6"] = base["spread"] - window["spread"] / k
    low, high = by_stock["wap"].cummin(), by_stock["wap"].cummax()
    out["wap_range_position"] = (df["wap"] - low) / (high - low)   # 0 at the day's low so far, 1 at its high

    # The cross-section: each stock against all stocks at the same snapshot
    snapshot_frame = pd.concat([df[SNAPSHOT], base[["wap_change_6", "spread", "book_size", "far_minus_ref", "near_minus_ref",
                                                    "ref_minus_wap", "matched_growth_1", "book_imbalance"]],
                                since_start.rename("since_start"),
                                (df["imbalance_buy_sell_flag"] > 0).astype("float64").rename("buy")], axis=1)
    by_snapshot = snapshot_frame.groupby(SNAPSHOT, sort=False)
    for name in ("wap_change_6", "since_start", "spread", "book_size", "far_minus_ref", "near_minus_ref",
                 "ref_minus_wap", "matched_growth_1"):
        out[f"{name}_rank"] = by_snapshot[name].rank(pct=True)
    out["market_dispersion_6"] = by_snapshot["wap_change_6"].transform("std")   # how far apart the stocks moved
    out["market_book_imbalance"] = by_snapshot["book_imbalance"].transform("mean")
    out["market_since_start"] = by_snapshot["since_start"].transform("mean")
    out["since_start_rel"] = since_start - out["market_since_start"]
    out["market_buy_share"] = by_snapshot["buy"].transform("mean")             # share of stocks with a buy imbalance

    # The index: the same market measures, weighted as the index weights them
    weight = df["stock_id"].map(weights).astype("float64")
    keys = [df["date_id"], df["seconds_in_bucket"]]
    out["index_weight"] = weight
    out["index_move_1"] = weighted_mean(base["wap_change_1"], weight, keys)
    out["index_move_6"] = weighted_mean(base["wap_change_6"], weight, keys)
    out["index_since_start"] = weighted_mean(since_start, weight, keys)
    out["wap_change_1_vs_index"] = base["wap_change_1"] - out["index_move_1"]
    out["wap_change_6_vs_index"] = base["wap_change_6"] - out["index_move_6"]
    out["since_start_vs_index"] = since_start - out["index_since_start"]
    out["index_imbalance_ratio"] = weighted_mean(base["imbalance_ratio"], weight, keys)

    # Which stock: the model treats the number as a category, not as a size
    out["stock_id"] = df["stock_id"]

    out = out.replace([np.inf, -np.inf], np.nan)   # a zero in a denominator gives inf: treat as missing
    return out[MORE_FEATURES].astype("float32").loc[rows]


def center(prediction, df, weights):
    """Subtract the index-weighted average of the predictions at each snapshot.

    The index-weighted average of the targets at a snapshot is zero by construction (each target is the
    stock's move minus the index's move). Predictions that do not average to zero carry an error that this
    removes. Returns a Series aligned with `prediction`.
    """
    weight = df.loc[prediction.index, "stock_id"].map(weights).astype("float64")
    keys = [df.loc[prediction.index, "date_id"], df.loc[prediction.index, "seconds_in_bucket"]]
    return prediction - weighted_mean(prediction, weight, keys)
