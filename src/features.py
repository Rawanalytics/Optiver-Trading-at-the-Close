"""Features for the closing-auction model, built the same way for training and for live prediction.

One function, `make_features`, takes rows of the competition's order-book data and returns one row of
features per input row. It is used on the whole training file at once and, inside the Kaggle entry, on the
rows of the current day as they arrive, so the model sees identical numbers in both cases (checked in
notebook 03).

Every feature at a snapshot uses only data from that snapshot or from earlier snapshots of the same day:
  - the row itself (auction imbalance, order book, prices);
  - the same stock a few snapshots earlier (changes over 10, 30 and 60 seconds);
  - the other stocks at the same snapshot (the market's average move, ranks).

Prices in the data are divided by the stock's weighted price at the start of the auction window, so a price
difference times 10,000 is a move in basis points. Sizes are in dollars.
"""

import numpy as np
import pandas as pd

BPS = 1e4                      # price differences are reported in basis points
LAGS = (1, 3, 6)               # snapshots are 10 seconds apart: changes over 10, 30 and 60 seconds
DAY = ["date_id", "stock_id"]              # one stock on one day
SNAPSHOT = ["date_id", "seconds_in_bucket"]  # all stocks at one moment

# Feature groups, used for the "which information matters" test in notebook 02
RAW = ["seconds_in_bucket", "imbalance_size", "matched_size", "bid_size", "ask_size",
       "reference_price", "far_price", "near_price", "bid_price", "ask_price", "wap"]
AUCTION = ["signed_imbalance", "imbalance_ratio", "imbalance_to_book", "far_minus_ref", "near_minus_ref",
           "far_minus_near", "ref_minus_wap", "imbalance_ratio_rank", "imbalance_ratio_market"]
BOOK = ["spread", "wap_minus_mid", "book_imbalance", "book_size", "book_imbalance_rank"]
CHANGES = ([f"wap_change_{k}" for k in LAGS] + [f"ref_change_{k}" for k in LAGS]
           + [f"imbalance_ratio_change_{k}" for k in LAGS] + [f"book_imbalance_change_{k}" for k in LAGS]
           + ["matched_growth_1", "market_move_1", "market_move_6", "wap_change_1_rel", "wap_change_6_rel"])
FEATURES = RAW + AUCTION + BOOK + CHANGES
GROUPS = {"auction imbalance": AUCTION, "order book": BOOK, "changes within the day": CHANGES}


def make_features(df):
    """Build the model's features for every row of `df`.

    `df` holds the competition columns for one or more days, in any row order and with a unique index; a day
    may be incomplete (only the snapshots seen so far). Returns a float32 DataFrame with the columns in
    `FEATURES`, in the same row order as `df`.
    Missing inputs stay missing: the tree model handles them, and the linear model fills them.
    """
    rows = df.index                                                      # the caller's row order, restored at the end
    df = df.sort_values(["date_id", "stock_id", "seconds_in_bucket"])   # lags need each stock's day in time order
    out = pd.DataFrame(index=df.index)
    for col in RAW:
        out[col] = df[col]

    # Auction imbalance: how much is unmatched at the reference price, and on which side (+ buy, - sell)
    signed = df["imbalance_size"] * df["imbalance_buy_sell_flag"]
    book_size = df["bid_size"] + df["ask_size"]
    out["signed_imbalance"] = signed
    out["imbalance_ratio"] = signed / df["matched_size"]
    out["imbalance_to_book"] = signed / book_size
    # far and near prices exist only in the last 5 minutes (from 300 seconds on)
    out["far_minus_ref"] = (df["far_price"] - df["reference_price"]) * BPS
    out["near_minus_ref"] = (df["near_price"] - df["reference_price"]) * BPS
    out["far_minus_near"] = (df["far_price"] - df["near_price"]) * BPS
    out["ref_minus_wap"] = (df["reference_price"] - df["wap"]) * BPS

    # Order book: spread, where the weighted price sits inside it, and which side is heavier
    mid = (df["bid_price"] + df["ask_price"]) / 2
    out["spread"] = (df["ask_price"] - df["bid_price"]) * BPS
    out["wap_minus_mid"] = (df["wap"] - mid) * BPS
    out["book_imbalance"] = (df["bid_size"] - df["ask_size"]) / book_size
    out["book_size"] = book_size

    # Changes within the day, per stock: shift() inside (day, stock) never reaches into another day
    by_stock = pd.concat([df[DAY + ["wap", "reference_price", "matched_size"]],
                          out[["imbalance_ratio", "book_imbalance"]]], axis=1).groupby(DAY, sort=False)
    for k in LAGS:
        past = by_stock.shift(k)
        out[f"wap_change_{k}"] = (df["wap"] / past["wap"] - 1) * BPS
        out[f"ref_change_{k}"] = (df["reference_price"] / past["reference_price"] - 1) * BPS
        out[f"imbalance_ratio_change_{k}"] = out["imbalance_ratio"] - past["imbalance_ratio"]
        out[f"book_imbalance_change_{k}"] = out["book_imbalance"] - past["book_imbalance"]
    out["matched_growth_1"] = df["matched_size"] / by_stock["matched_size"].shift(1) - 1

    # The other stocks at the same snapshot: the target is a move relative to an index, so the market's own
    # move and each stock's place in the cross-section carry information
    by_snapshot = pd.concat([df[SNAPSHOT], out[["wap_change_1", "wap_change_6", "imbalance_ratio", "book_imbalance"]]],
                            axis=1).groupby(SNAPSHOT, sort=False)
    out["market_move_1"] = by_snapshot["wap_change_1"].transform("mean")
    out["market_move_6"] = by_snapshot["wap_change_6"].transform("mean")
    out["wap_change_1_rel"] = out["wap_change_1"] - out["market_move_1"]
    out["wap_change_6_rel"] = out["wap_change_6"] - out["market_move_6"]
    out["imbalance_ratio_market"] = by_snapshot["imbalance_ratio"].transform("mean")
    out["imbalance_ratio_rank"] = by_snapshot["imbalance_ratio"].rank(pct=True)
    out["book_imbalance_rank"] = by_snapshot["book_imbalance"].rank(pct=True)

    out = out.replace([np.inf, -np.inf], np.nan)   # a zero size in a denominator gives inf: treat as missing
    return out[FEATURES].astype("float32").loc[rows]
