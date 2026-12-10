"""Create notebooks/03_kaggle_entry.ipynb: the notebook that is submitted to the competition.

A Kaggle entry is one notebook, and we keep it self-contained: the feature code of `src/features.py` is copied
into it word for word (the notebook writes it to a file and imports it). The number of trees comes from notebook 02.
Usage, from the project root:  python tools/build_entry.py <number of trees>
"""
import json
import sys
from pathlib import Path

root, trees = Path(__file__).resolve().parents[1], int(sys.argv[1])
features_py = (root / "src" / "features.py").read_text(encoding="utf-8")
assert "'''" not in features_py   # it is embedded in a triple-quoted string below


def to_lines(text):
    """Split a cell's text into the list of lines the notebook format stores."""
    parts = text.strip("\n").split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def md(cell_id, text):
    """A text cell."""
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": to_lines(text)}


def code(cell_id, text):
    """A code cell with no output yet."""
    return {"cell_type": "code", "execution_count": None, "id": cell_id, "metadata": {}, "outputs": [], "source": to_lines(text)}


cells = [
md("intro", r"""
# 03 — Kaggle Entry

**Sample:** all 481 training days to fit the model; Kaggle's hidden test data, which comes after day 480, to score it.

This is the notebook submitted to the competition. It fits the boosted model of notebook 02 on every training day, with the settings and the number of trees fixed there, and then predicts through the competition's API, which hands over one snapshot at a time and accepts the next one only after the predictions for the current one are in. The features are built by the same code as in notebook 02, and Part 3 checks on the last training day that building them one snapshot at a time gives the same numbers as building them for the whole file.
"""),
code("setup", r'''
import os
import time

import numpy as np
import pandas as pd
import lightgbm as lgb

def find_data():
    """Folder that holds the competition files. Kaggle has used two mount points over time."""
    for folder in ("/kaggle/input/competitions/optiver-trading-at-the-close", "/kaggle/input/optiver-trading-at-the-close"):
        if os.path.exists(f"{folder}/train.csv"):
            return folder
    raise FileNotFoundError("train.csv not found - attach the competition data")

DATA = find_data()

# Fixed in notebook 02: the boosting settings, and the number of trees chosen there on days 400-439
PARAMS = dict(objective="regression_l1", learning_rate=0.1, num_leaves=127, min_child_samples=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              num_threads=4, seed=0, deterministic=True, force_row_wise=True, verbosity=-1)
TREES = __TREES__
'''.replace("__TREES__", str(trees))),
md("features-explainer", r"""
## 1. The Feature Code

A Kaggle entry is a single notebook, and we keep it self-contained instead of attaching the project's `src/` folder as a dataset. The cell below holds `src/features.py` word for word, writes it to a file and imports it. Nothing in it is changed for the entry.
"""),
code("features-code", "# src/features.py, copied word for word - edit it there, not here\nFEATURES_PY = r'''" + features_py + "'''\n\nwith open(\"features.py\", \"w\") as f:\n    f.write(FEATURES_PY)\nimport features as ft\nprint(len(ft.FEATURES), \"features\")"),
md("fit-explainer", r"""
## 2. Fit on All Training Days

The model is fit once on all 481 days. Notebook 02 chose the number of trees with days 400–439 held out; here those days and days 440–480 are training data too, because the test that counts now is Kaggle's.
"""),
code("fit-code", r'''
# The whole training file, without the rows that have no target
train = pd.read_csv(f"{DATA}/train.csv")
train = train[train["target"].notna()].reset_index(drop=True)

# Features for every row, then one fit with the fixed number of trees
started = time.time()
X = ft.make_features(train)
model = lgb.train(PARAMS, lgb.Dataset(X[ft.FEATURES], train["target"]), num_boost_round=TREES)
print(f"{len(train):,} rows, {X.shape[1]} features, {TREES} trees | features and fit in {(time.time() - started) / 60:.1f} min")
'''),
md("check-explainer", r"""
## 3. Check: Live Features Equal Training Features

In the competition the data arrive one snapshot at a time, so the features are built from the day's rows seen so far. If that gave different numbers from the ones the model was trained on, the model would be reading inputs it has never seen. The check replays the last training day snapshot by snapshot, the way the API delivers it, and compares the result with the features built for the whole file.
"""),
code("check-code", r'''
# Replay day 480 one snapshot at a time and compare with the features built for the whole file
last_day = train[train["date_id"] == train["date_id"].max()].sort_values(["seconds_in_bucket", "stock_id"])
cache, worst = [], 0.0
for _, snapshot in last_day.groupby("seconds_in_bucket"):
    cache.append(snapshot)
    live = ft.make_features(pd.concat(cache)).loc[snapshot.index]   # built from the day so far
    batch = X.loc[snapshot.index]                                   # built from the whole file
    assert (live.isna().to_numpy() == batch.isna().to_numpy()).all()
    worst = max(worst, float(np.nanmax(np.abs(live.to_numpy(dtype=float) - batch.to_numpy(dtype=float)))))
print(f"{last_day['seconds_in_bucket'].nunique()} snapshots replayed; largest difference between live and training features: {worst:.2e}")
assert worst < 1e-6
del X
'''),
md("predict-explainer", r"""
## 4. Predict Through the Competition's API

The API hands over the rows of one snapshot (`test`) and a frame to fill in (`sample_prediction`). The loop keeps the rows of the current day, builds the features from them, predicts the rows of the current snapshot and hands the predictions back. A new day starts with an empty store, so nothing carries over from one day to the next, as in training.
"""),
code("predict-code", r'''
# The competition's module: it serves the test data one snapshot at a time and collects the predictions
import optiver2023
env = optiver2023.make_env()
iter_test = env.iter_test()

cache, today, snapshots, started = [], None, 0, time.time()
for test, revealed_targets, sample_prediction in iter_test:
    day = int(test["date_id"].iloc[0])
    if day != today:                      # new day: yesterday's rows are not needed any more
        cache, today = [], day
    cache.append(test)
    so_far = pd.concat(cache, ignore_index=True)
    live = ft.make_features(so_far).iloc[-len(test):]            # the current snapshot is the last block of rows
    predicted = pd.Series(model.predict(live[ft.FEATURES]), index=test["row_id"].to_numpy())
    sample_prediction["target"] = sample_prediction["row_id"].map(predicted).fillna(0.0).to_numpy()   # matched by row id
    env.predict(sample_prediction)
    snapshots += 1
print(f"{snapshots} snapshots predicted in {(time.time() - started) / 60:.1f} min")
'''),
md("result", r"""
## 5. Result

The score Kaggle returned for this notebook is reported in the README and in `reports/report.md`.
"""),
]

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = root / "notebooks" / "03_kaggle_entry.ipynb"
out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("written:", out.name, "-", len(cells), "cells, trees =", trees)
