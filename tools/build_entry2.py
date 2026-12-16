"""Create the Kaggle entry notebook of version 2 from what the walk-forward validation fixed.

A Kaggle entry is one notebook, and I keep it self-contained: the project's modules in `src/` are copied into
it word for word (the notebook writes them to files and imports them). What an entry uses is read from
`reports/version2_entries.json`, which holds one record per entry: the settings changed from version 1, the
feature groups, the number of trees, the seeds, whether the predictions are centered, and after how many new
days of test data the model is fit again ("refit every"; left out or 0 when it is fit once).

Usage, from the project root:  python tools/build_entry2.py "<name of the entry>" <notebook number>
"""
import json
import sys
from pathlib import Path

root, entry_name, number = Path(__file__).resolve().parents[1], sys.argv[1], sys.argv[2]
entry = json.loads((root / "reports" / "version2_entries.json").read_text(encoding="utf-8"))[entry_name]
modules = {name: (root / "src" / name).read_text(encoding="utf-8") for name in ("features.py", "features2.py", "walkforward.py")}
assert all("'''" not in text for text in modules.values())   # they are embedded in triple-quoted strings below

# Version 1's settings; an entry changes only what its record lists
PARAMS = dict(objective="regression_l1", learning_rate=0.1, num_leaves=127, min_child_samples=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              num_threads=4, seed=0, deterministic=True, force_row_wise=True, verbosity=-1)
assert set(entry["settings"]) <= set(PARAMS)
params = {**PARAMS, **entry["settings"]}
refit = int(entry.get("refit every", 0))          # days of test data between two fits; 0: the model is fit once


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


def described():
    """One sentence per thing in which this entry differs from the entry of version 1 (notebook 03)."""
    lines = []
    if entry["settings"]:
        changed = ", ".join(f"`{name}` from {PARAMS[name]} to {value}" for name, value in entry["settings"].items())
        lines.append(f"- **Settings:** {changed}. The other settings are version 1's.")
    else:
        lines.append("- **Settings:** version 1's.")
    if entry["groups"]:
        lines.append(f"- **Features:** the 42 of version 1 and {len(entry['groups'])} added group{'s' if len(entry['groups']) > 1 else ''}: "
                     + ", ".join(entry["groups"]) + ".")
    else:
        lines.append("- **Features:** the 42 of version 1.")
    lines.append(f"- **Trees:** {entry['trees']:,}, the count chosen by the walk-forward validation.")
    if len(entry["seeds"]) > 1:
        lines.append(f"- **Seeds:** the average of {len(entry['seeds'])} fits that differ only in their random seed.")
    if entry["center"]:
        lines.append("- **Centering:** at each snapshot the index-weighted average of the predictions is subtracted.")
    if refit:
        lines.append(f"- **Refitting:** after every {refit} new days of test data the model is fit again on all days seen so far, "
                     "with the same settings, features and number of trees.")
    return "\n".join(lines)


module_cell = ("# The project's modules, copied word for word - edit them in src/, not here\nMODULES = {}\n"
               + "".join(f"MODULES[{name!r}] = r'''{text}'''\n\n" for name, text in modules.items())
               + 'os.makedirs("src", exist_ok=True)\n'
               + 'open("src/__init__.py", "w").close()\n'
               + "for name, text in MODULES.items():\n"
               + '    with open(f"src/{name}", "w") as f:\n'
               + "        f.write(text)\n"
               + "from src import features as ft, features2 as f2, walkforward as wf\n\n"
               + "# The model's columns: the 42 features of version 1, then the added groups in the order of the research notebooks\n"
               + "COLUMNS = ft.FEATURES + [name for group in GROUPS for name in f2.GROUPS2[group]]\n"
               + "CATEGORICAL = [name for name in f2.CATEGORICAL if name in COLUMNS]\n"
               + 'print(len(COLUMNS), "features |", len(CATEGORICAL), "of them a category")')

cells = [
md("intro", f"""
# {number} - Kaggle Entry, Version 2

**Sample:** all 481 training days to fit the model; Kaggle's hidden test data, which comes after day 480, to score it.

This is the notebook submitted to the competition for version 2 ({entry_name}). Everything it uses was fixed by the walk-forward validation of the research notebooks before its Kaggle score was known, under the rules in `reports/version2_rules.md`:

{described()}

As in notebook 03, the model is fit on every training day and then predicts through the competition's API, which hands over one snapshot at a time. Part 3 checks on the last training day that building the features one snapshot at a time gives the same numbers as building them for the whole file.
"""),
code("setup", f'''
import os
import time

import numpy as np
import pandas as pd
import lightgbm as lgb

def find_data():
    """Folder that holds the competition files. Kaggle has used two mount points over time."""
    for folder in ("/kaggle/input/competitions/optiver-trading-at-the-close", "/kaggle/input/optiver-trading-at-the-close"):
        if os.path.exists(f"{{folder}}/train.csv"):
            return folder
    raise FileNotFoundError("train.csv not found - attach the competition data")

DATA = find_data()

# Fixed by the walk-forward validation: the boosting settings, the feature groups added to version 1's 42
# features, the number of trees, the seeds of the fits that are averaged, and whether predictions are centered
PARAMS = dict({", ".join(f"{name}={value!r}" for name, value in params.items())})
GROUPS = {entry["groups"]!r}
TREES = {entry["trees"]}
SEEDS = {tuple(entry["seeds"])!r}
CENTER = {bool(entry["center"])!r}
'''),
md("modules-explainer", """
## 1. The Project's Code

A Kaggle entry is a single notebook, and I keep it self-contained instead of attaching the project's `src/` folder as a dataset. The cell below holds three of its modules word for word, writes them to files and imports them: the features of version 1 (`features.py`), the feature groups of version 2 (`features2.py`) and the fitting code of the walk-forward validation (`walkforward.py`). Nothing in them is changed for the entry.
"""),
code("modules-code", module_cell),
md("fit-explainer", """
## 2. Fit on All Training Days

The model is fit on all 481 days with the fixed number of trees. Where the index weights are used, they are estimated from all 481 days too. In the research notebooks they came from days 0-239 only, to keep the validation days unseen; here every training day is training data, because the test that counts now is Kaggle's.
"""),
code("fit-code", r'''
# The whole training file, without the rows that have no target
train = pd.read_csv(f"{DATA}/train.csv")
train = train[train["target"].notna()].reset_index(drop=True)

# The index weights, from all training days. Only the feature groups and the centering use them
WEIGHTS = None
if GROUPS or CENTER:
    WEIGHTS, check = f2.estimate_index_weights(train)
    print(f"index weights: R-squared {check['r_squared']:.4f}, {int((WEIGHTS > 0).sum())} stocks with a weight above zero")

def features_for(rows):
    """The model's columns for `rows`: the 42 features of version 1 and the groups added in version 2."""
    base = ft.make_features(rows)
    if not GROUPS:
        return base[COLUMNS]
    return pd.concat([base, f2.make_more_features(rows, base, WEIGHTS)], axis=1)[COLUMNS]

# Features for every row, then one fit per seed with the fixed number of trees
started = time.time()
X = features_for(train)
data = lgb.Dataset(X, train["target"], categorical_feature=CATEGORICAL or "auto", params=dict(PARAMS))
models = []
for seed in SEEDS:
    fitted = wf.grow({**PARAMS, "seed": seed}, data, TREES)
    models.append(lgb.Booster(model_str=fitted.model_to_string()))   # a copy that only predicts: frees the fit's memory
del data, fitted
print(f"{len(train):,} rows, {X.shape[1]} features, {TREES} trees, {len(models)} fit(s) | features and fits in {(time.time() - started) / 60:.1f} min")
'''),
md("check-explainer", """
## 3. Check: Live Features Equal Training Features

In the competition the data arrive one snapshot at a time, so the features are built from the day's rows seen so far. If that gave different numbers from the ones the model was trained on, the model would be reading inputs it has never seen. The check replays the last training day snapshot by snapshot, the way the API delivers it, and compares the result with the features built for the whole file.
"""),
code("check-code", r'''
# Replay day 480 one snapshot at a time and compare with the features built for the whole file
last_day = train[train["date_id"] == train["date_id"].max()].sort_values(["seconds_in_bucket", "stock_id"])
cache, worst = [], 0.0
for _, snapshot in last_day.groupby("seconds_in_bucket"):
    cache.append(snapshot)
    live = features_for(pd.concat(cache)).loc[snapshot.index]      # built from the day so far
    batch = X.loc[snapshot.index]                                   # built from the whole file
    assert (live.isna().to_numpy() == batch.isna().to_numpy()).all()
    worst = max(worst, float(np.nanmax(np.abs(live.to_numpy(dtype=float) - batch.to_numpy(dtype=float)))))
print(f"{last_day['seconds_in_bucket'].nunique()} snapshots replayed; largest difference between live and training features: {worst:.2e}")
assert worst < 1e-6
del X
'''),
md("predict-explainer", """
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
    live = features_for(so_far).iloc[-len(test):]                # the current snapshot is the last block of rows
    predicted = pd.Series(np.mean([model.predict(live) for model in models], axis=0), index=live.index)
    if CENTER:                            # subtract the index-weighted average of the snapshot's predictions
        predicted = f2.center(predicted, so_far, WEIGHTS)
    predicted.index = test["row_id"].to_numpy()
    sample_prediction["target"] = sample_prediction["row_id"].map(predicted).fillna(0.0).to_numpy()   # matched by row id
    env.predict(sample_prediction)
    snapshots += 1
print(f"{snapshots} snapshots predicted in {(time.time() - started) / 60:.1f} min")
'''),
md("result", """
## 5. Result

The score Kaggle returned for this notebook is reported in the README and in `reports/report.md`, next to version 1's.
"""),
]

# ---------------------------------------------------------------------------------------------------------
# An entry that fits its model again as test days arrive: the cells that differ, and a rehearsal at the end
# ---------------------------------------------------------------------------------------------------------
if refit:
    by_id = {cell["id"]: cell for cell in cells}

    def retext(cell_id, old, new):
        """Swap one piece of a cell's text."""
        text = "".join(by_id[cell_id]["source"])
        assert text.count(old) == 1, (cell_id, old)
        by_id[cell_id]["source"] = to_lines(text.replace(old, new))

    retext("intro", "**Sample:** all 481 training days to fit the model; Kaggle's hidden test data, which comes after day 480, to score it.",
           "**Sample:** all 481 training days to fit the model, then the days of the test data as their targets arrive; "
           "Kaggle's hidden test data, which comes after day 480, to score it.")
    retext("intro", "gives the same numbers as building them for the whole file.",
           "gives the same numbers as building them for the whole file. Part 4 also fits the model again as new days arrive, "
           "and Part 5 is a rehearsal of that code.")
    retext("setup", f"CENTER = {bool(entry['center'])!r}", f'''CENTER = {bool(entry['center'])!r}

# Refitting: the model is fit again after this many new days of test data. Kaggle stops a notebook after 9 hours
REFIT_EVERY = {refit}
LIMIT_MINUTES = 9 * 60
STARTED = time.time()

# True: a dry run of the refitting code on the three example days (Part 5). The entry is submitted with False
REHEARSAL = False
if REHEARSAL:
    REFIT_EVERY, TREES = 1, 100''')
    retext("fit-explainer", "because the test that counts now is Kaggle's.",
           "because the test that counts now is Kaggle's. The weights stay fixed afterwards. The fit is a function, "
           "because Part 4 calls it again when new days have arrived.")
    by_id["fit-code"]["source"] = to_lines(r'''
# The whole training file, without the rows that have no target
train = pd.read_csv(f"{DATA}/train.csv")
train = train[train["target"].notna()].reset_index(drop=True)
if REHEARSAL:                             # the last three days are held back: they arrive through the API, as new days do
    train = train[train["date_id"] <= train["date_id"].max() - 3].reset_index(drop=True)

# The index weights, from all training days. Only the feature groups and the centering use them
WEIGHTS = None
if GROUPS or CENTER:
    WEIGHTS, check = f2.estimate_index_weights(train)
    print(f"index weights: R-squared {check['r_squared']:.4f}, {int((WEIGHTS > 0).sum())} stocks with a weight above zero")

def features_for(rows):
    """The model's columns for `rows`: the 42 features of version 1 and the groups added in version 2."""
    base = ft.make_features(rows)
    if not GROUPS:
        return base[COLUMNS]
    return pd.concat([base, f2.make_more_features(rows, base, WEIGHTS)], axis=1)[COLUMNS]

def fit(rows):
    """One fit per seed on `rows`, with the fixed number of trees. Returns the models and the features of `rows`."""
    X = features_for(rows)
    data = lgb.Dataset(X, rows["target"], categorical_feature=CATEGORICAL or "auto", params=dict(PARAMS))
    fitted = []
    for seed in SEEDS:
        booster = wf.grow({**PARAMS, "seed": seed}, data, TREES)
        fitted.append(lgb.Booster(model_str=booster.model_to_string()))   # a copy that only predicts: frees the fit's memory
    return fitted, X

# Features for every row, then one fit per seed
started = time.time()
models, X = fit(train)
FIT_MINUTES = [(time.time() - started) / 60]          # how long each fit took: a refit is planned with the last one
print(f"{len(train):,} rows, {X.shape[1]} features, {TREES} trees, {len(models)} fit(s) | features and fits in {FIT_MINUTES[0]:.1f} min")
''')
    by_id["predict-explainer"]["source"] = to_lines(f'''
## 4. Predict Through the Competition's API, and Fit Again as Days Arrive

The API hands over the rows of one snapshot (`test`) and a frame to fill in (`sample_prediction`). The loop keeps the rows of the current day, builds the features from them, predicts the rows of the current snapshot and hands the predictions back. A new day starts with an empty store, so nothing carries over from one day to the next, as in training.

**Refitting.** With the first snapshot of a day the API also hands over the true targets of the day before (`revealed_targets`). The loop keeps the rows of each test day that has ended and joins them with their targets when these arrive. After every {refit} new days the model is fit again on all days seen so far, the training days and the new ones, with the same settings, features and number of trees. The research did the same in its walk-forward folds (notebook 07).

Two safeguards keep a refit from losing the entry. Kaggle stops a notebook after 9 hours, so a refit starts only if the time used so far plus one and a half times the last fit leaves an hour to spare. And if anything fails while a refit is prepared, the loop goes on with the last model.
''')
    by_id["predict-code"]["source"] = to_lines(r'''
# The competition's module: it serves the test data one snapshot at a time and collects the predictions
import optiver2023
env = optiver2023.make_env()
iter_test = env.iter_test()

def with_targets(rows, revealed):
    """The rows of a test day that has ended, with the targets the API reveals a day later. Rows without a
    target are left out, and the rows are put in the order of the training file (by second, then by stock).
    The API's rows do not have every column of the training file (`time_id` is missing). No feature uses
    such a column, so the new rows go without it. The API's frames also come with their own column types,
    so the result is given the types of the training file."""
    targets = revealed.set_index([revealed["stock_id"].astype(int), revealed["seconds_in_bucket"].astype(int)])["revealed_target"].astype("float64")
    targets = targets[~targets.index.duplicated()]
    rows = rows.assign(target=targets.reindex(pd.MultiIndex.from_arrays([rows["stock_id"].astype(int), rows["seconds_in_bucket"].astype(int)])).to_numpy())
    columns = [column for column in train.columns if column in rows.columns]
    rows = rows[rows["target"].notna()].sort_values(["seconds_in_bucket", "stock_id"])[columns]
    return rows.astype({column: train[column].dtype for column in columns})

def time_for_a_fit():
    """A refit starts only if the time used so far plus one and a half times the last fit leaves an hour of
    Kaggle's limit to spare."""
    return (time.time() - STARTED) / 60 + 1.5 * FIT_MINUTES[-1] <= LIMIT_MINUTES - 60

cache, today, snapshots, started = [], None, 0, time.time()
ended, arrived = {}, []                   # test days that have ended: their rows, and the days whose targets have arrived
known_until = int(train["date_id"].max())     # the last day whose targets are in `train` or in `arrived`
refitting, refits = REFIT_EVERY > 0, []
for test, revealed_targets, sample_prediction in iter_test:
    day = int(test["date_id"].iloc[0])
    if REHEARSAL and (day != today or len(cache) == 1):     # what the API hands over at the first two snapshots of a day
        print(f"day {day}, snapshot {1 if day != today else 2}: revealed_targets has {len(revealed_targets):,} rows, "
              f"{int(revealed_targets['revealed_target'].notna().sum()):,} of them with a target | columns {list(revealed_targets.columns)}")
        if snapshots == 0:                # once: the columns of the other two frames, and the column types the API uses
            print(f"columns of test: {list(test.columns)} | columns of sample_prediction: {list(sample_prediction.columns)}")
            print(f"types of test: {dict(test.dtypes.astype(str))} | types of revealed_targets: {dict(revealed_targets.dtypes.astype(str))}")
    if day != today:                      # new day: yesterday's rows are kept only until their targets arrive
        if refitting and cache:
            ended[today] = pd.concat(cache, ignore_index=True)
        cache, today = [], day
        if refitting:
            try:
                revealed = revealed_targets[revealed_targets["revealed_target"].notna()]
                if len(revealed):
                    was = int(revealed["revealed_date_id"].iloc[0])
                    rows = ended.pop(was, None)
                    if rows is not None and was > known_until:      # a new day (the example days repeat training days)
                        arrived.append(with_targets(rows, revealed))
                        known_until = was
                if len(arrived) >= REFIT_EVERY:
                    if time_for_a_fit():
                        fit_started = time.time()
                        train = pd.concat([train] + arrived, ignore_index=True)
                        arrived = []
                        models, _ = fit(train)
                        FIT_MINUTES.append((time.time() - fit_started) / 60)
                        refits.append(day)
                        print(f"day {day}: fit again on {len(train):,} rows, up to day {known_until}, in {FIT_MINUTES[-1]:.1f} min", flush=True)
                    else:
                        refitting = False     # no time for another fit: the last model predicts the rest
                        print(f"day {day}: no time for another fit; the last model predicts the rest", flush=True)
            except Exception as error:        # a problem in the refitting must not lose the entry
                refitting = False
                print(f"day {day}: refitting stopped ({error!r}); the last model predicts the rest", flush=True)
    cache.append(test)
    so_far = pd.concat(cache, ignore_index=True)
    live = features_for(so_far).iloc[-len(test):]                # the current snapshot is the last block of rows
    predicted = pd.Series(np.mean([model.predict(live) for model in models], axis=0), index=live.index)
    if CENTER:                            # subtract the index-weighted average of the snapshot's predictions
        predicted = f2.center(predicted, so_far, WEIGHTS)
    predicted.index = test["row_id"].to_numpy()
    sample_prediction["target"] = sample_prediction["row_id"].map(predicted).fillna(0.0).to_numpy()   # matched by row id
    env.predict(sample_prediction)
    snapshots += 1
print(f"{snapshots} snapshots predicted in {(time.time() - started) / 60:.1f} min | fits after the first: {len(refits)}")
''')
    rehearsal = [
        md("rehearsal-explainer", """
## 5. Rehearsal of the Refitting Code

Kaggle returns only a score for the hidden test data, so a mistake in the refitting code would not show there. This part is a dry run for it. With `REHEARSAL = True` in the first cell, the last three training days are held back from the fit, the model has 100 trees, and it is fit again after each new day. The three example days of the API are those same three days, so the loop above meets them as new days: it receives their targets, joins them to the rows it kept, and fits again twice. The cell below makes two checks.

- **The rows the loop added** must be the rows of the training file, in the same order and with the same numbers. The API delivers prices and targets in single precision, so the numbers agree to about seven digits and not to the last one.
- **The loop's predictions for the last day** must be the predictions of the model fit on those rows. The cell fits the model again in one batch on the rows the loop ended with, predicts the last day in one batch, and compares.

The second check does not use a fit from the training file itself. Prices rounded to single precision are enough to change which splits the trees choose, so that fit is a different model in its details. The entry is submitted with `REHEARSAL = False`, and then this cell does nothing.
"""),
        code("rehearsal-code", r'''
if REHEARSAL:
    print(f"fits after the first: {len(refits)}, at the first snapshot of days {refits} | minutes per fit: {[round(minutes, 2) for minutes in FIT_MINUTES]}")

    # 1. The rows the loop added against the training file: the same rows in the same order (by second, then by stock)
    full = pd.read_csv(f"{DATA}/train.csv")
    last = int(full["date_id"].max())
    new = train[train["date_id"] > last - 3].set_index("row_id")
    on_file = full[full["target"].notna() & full["date_id"].between(last - 2, last - 1)].sort_values(["date_id", "seconds_in_bucket", "stock_id"]).set_index("row_id")
    assert list(new.index) == list(on_file.index)

    # The same numbers, up to single precision: the targets in basis points, the other columns as a share of the value on file
    target_difference = (new["target"] - on_file["target"]).abs().max()
    others = [column for column in new.columns if column != "target" and pd.api.types.is_numeric_dtype(new[column])]
    relative = ((new[others] - on_file[others]).abs() / on_file[others].abs().clip(lower=1e-12)).max()
    print(f"rows added by the loop: {len(new):,}, of days {sorted(new['date_id'].unique())}, the rows of the training file in the same order | "
          f"largest difference in the targets {target_difference:.2e} | in the other {len(others)} columns {relative.max():.2e} of the value on file ({relative.idxmax()})")
    assert target_difference < 1e-4 and relative.max() < 1e-6

    # 2. The same model in one batch: fit on the rows the loop ended with, predicting the last day as the API delivered it
    batch_models, _ = fit(train)
    served = pd.concat(cache, ignore_index=True)
    live = features_for(served)
    batch = pd.Series(np.mean([model.predict(live) for model in batch_models], axis=0), index=served.index)
    if CENTER:
        batch = f2.center(batch, served, WEIGHTS)
    batch.index = served["row_id"].to_numpy()
    submitted = pd.read_csv("submission.csv").set_index("row_id")["target"]
    difference = (submitted.reindex(batch.index) - batch).abs()
    print(f"day {last}: {len(batch):,} rows | largest difference between the loop's predictions and the batch fit's: {difference.max():.2e}")
    assert difference.max() < 1e-6
'''),
    ]
    position = [cell["id"] for cell in cells].index("result")
    cells = cells[:position] + rehearsal + cells[position:]
    retext("result", "## 5. Result", "## 6. Result")

notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = root / "notebooks" / f"{number}_kaggle_entry_version_2.ipynb"
out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
for cell in cells:
    if cell["cell_type"] == "code":
        compile("".join(cell["source"]), cell["id"], "exec")     # syntax check only
print("written:", out.name, "-", len(cells), "cells |", entry_name, "|", entry)
