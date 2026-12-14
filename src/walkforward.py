"""Walk-forward validation for version 2: every choice is judged on days the model has not seen.

Each fold fits the model on all days before a date and scores it on the 40 days that follow. The score of a
model is the mean of its five fold errors. A change is adopted only if it passes the rule in `judge`.
The folds and the rule were fixed in `reports/version2_rules.md` before the first run.

Days 440-480 are not part of any fold: no choice uses them.
"""

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

FOLDS = ((240, 279), (280, 319), (320, 359), (360, 399), (400, 439))   # days scored; the fit uses all earlier days
MIN_FOLDS = 4          # the rule: lower error in at least 4 of the 5 folds ...
MIN_DAY_SHARE = 0.60   # ... and on at least 60% of the 200 validation days


def fold_table(day, y, folds=FOLDS):
    """Rows per fold and the error of predicting zero on each fold's scored days."""
    rows = {}
    for number, (first, last) in enumerate(folds, start=1):
        scored = day.between(first, last)
        rows[number] = {"fit on days": f"0-{first - 1}", "scored on days": f"{first}-{last}",
                        "rows to fit": int((day < first).sum()), "rows scored": int(scored.sum()),
                        "zero": float(y[scored].abs().mean())}
    return pd.DataFrame(rows).T


def grow(params, data, trees):
    """A boosted model with a fixed number of trees, fit on the LightGBM dataset `data`."""
    booster = lgb.Booster(dict(params), data)
    for _ in range(trees):
        booster.update()
    return booster


def walk_forward(X, y, day, params, columns, max_trees=None, patience=None, trees=None, seeds=(0,),
                 categorical=(), folds=FOLDS):
    """Fit one model per fold on the days before it and score it on the fold's days.

    Two ways to set the number of trees:
      - `max_trees` and `patience`: the models of all folds grow together, one tree at a time. After each tree
        the validation errors of the folds are averaged, and growing stops when that average has not improved
        for `patience` trees. The count kept is ONE number for all folds: the count at which the average is
        lowest.
      - `trees`: a fixed count, no stopping. With several `seeds` the fits of a fold are averaged.

    Returns a dict: `trees`, `fold_mae` (one error per fold), `day_mae` (one error per validation day),
    `prediction` (out-of-fold predictions for the validation rows), `curve` (the average validation error
    after each tree), `fold_curves` (the same per fold: one row per tree, one column per fold) and `minutes`.
    The two curves are None for a fixed count.
    """
    started = time.time()
    columns = list(columns)
    categorical = [name for name in categorical if name in columns] or "auto"
    scored_rows = [day.between(first, last).to_numpy() for first, last in folds]

    def fit_set(first):
        """The rows of all days before `first`, in LightGBM's format."""
        rows = (day < first).to_numpy()
        return lgb.Dataset(X.loc[rows, columns], y[rows], categorical_feature=categorical, params=dict(params))

    curve = fold_curves = None
    prediction = pd.Series(np.nan, index=X.index, dtype="float64")
    if trees is not None:                                       # fixed count: one fit per fold and seed
        for (first, _), scored in zip(folds, scored_rows):
            data, block = fit_set(first), X.loc[scored, columns]
            prediction[scored] = np.mean([grow({**params, "seed": seed}, data, trees).predict(block, num_iteration=trees)
                                          for seed in seeds], axis=0)
    else:                                                       # the folds' models grow together
        boosters = []
        for (first, _), scored in zip(folds, scored_rows):
            data = fit_set(first)
            booster = lgb.Booster(dict(params), data)
            # the scored days are cut into the same bins as the fit days (`data.params`: the fit set's settings).
            # LightGBM notes that a category column's settings come from the fit set: intended, so not shown
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                booster.add_valid(data.create_valid(X.loc[scored, columns], y[scored], params=data.params), "scored")
            boosters.append(booster)
        fold_curves, curve, best = [], [], 0
        for tree in range(max_trees):
            no_split_left = [booster.update() for booster in boosters]          # one more tree in every fold
            fold_curves.append([booster.eval_valid()[0][2] for booster in boosters])   # each fold's error now
            curve.append(float(np.mean(fold_curves[-1])))
            if curve[-1] < curve[best]:
                best = tree
            if tree - best >= patience or any(no_split_left):
                break
        trees, curve, fold_curves = best + 1, np.asarray(curve), np.asarray(fold_curves)
        for scored, booster in zip(scored_rows, boosters):
            prediction[scored] = booster.predict(X.loc[scored, columns], num_iteration=trees)
    return score_prediction(prediction, y, day, folds) | {"trees": trees, "curve": curve, "fold_curves": fold_curves,
                                                           "minutes": (time.time() - started) / 60}


def score_prediction(prediction, y, day, folds=FOLDS):
    """Fold errors and daily errors of out-of-fold predictions (rows outside the folds are ignored), and the
    number of rows scored."""
    inside = day.between(folds[0][0], folds[-1][1]) & prediction.notna() & y.notna()
    error = (y[inside] - prediction[inside]).abs()
    fold_of = pd.Series(0, index=error.index)
    for number, (first, last) in enumerate(folds, start=1):
        fold_of[day[inside].between(first, last)] = number
    return {"fold_mae": error.groupby(fold_of).mean(), "day_mae": error.groupby(day[inside]).mean(),
            "prediction": prediction[inside], "rows": int(inside.sum())}


def judge(candidate, current):
    """The rule for adopting a change, fixed in advance: the candidate's mean walk-forward error is lower, it
    is lower in at least `MIN_FOLDS` of the folds, and it is lower on at least `MIN_DAY_SHARE` of the
    validation days. Both arguments are results of `walk_forward` or `score_prediction`. Returns the three
    measures and `passed`, which is True when all three conditions hold."""
    assert candidate["rows"] == current["rows"], "the two models were not scored on the same rows"
    gain = float(current["fold_mae"].mean() - candidate["fold_mae"].mean())
    folds_better = int((candidate["fold_mae"] < current["fold_mae"]).sum())
    days_better = float((candidate["day_mae"] < current["day_mae"]).mean())
    return {"walk-forward MAE": float(candidate["fold_mae"].mean()), "gain": gain, "folds better": folds_better,
            "share of days better": days_better,
            "passed": bool(gain > 0 and folds_better >= MIN_FOLDS and days_better >= MIN_DAY_SHARE)}
