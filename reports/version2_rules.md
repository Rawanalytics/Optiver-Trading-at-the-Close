# Version 2: Rules Fixed Before the Runs

Written on 2026-12-14 and committed before the first run of version 2. Later changes are dated notes at the end of this page, never edits.

## Why a Version 2

Version 1 fixed the model's settings in advance and did not tune them. It answered one question: is the signal there. The competition's own goal is the lowest error. Version 2 asks how much lower the error gets when the settings, the features and the way the predictions are combined are chosen with care. The data, the target and the score stay the same.

## What We Already Know

- **Version 1 stays as the baseline.** Its numbers are 5.7970 on days 440–480 and 5.4868 on Kaggle's hidden test data, against 5.9095 and 5.6036 for predicting zero. Nothing in version 1 is changed.
- **We have seen those results.** For version 1, days 440–480 were untouched by every choice. For version 2 they are not as clean, because we decided to build version 2 after seeing them. The same holds for the Kaggle score. We say so wherever we report them.
- **The competition's best solutions are public.** It ended in March 2024. Version 2 may use ideas that are public knowledge from the competition. The report names the source of every such idea. All code is our own.

## How a Change Is Judged: Walk-Forward Validation

Each fold fits the model on all days before a date and scores it on the 40 days that follow.

| Fold | Fit on days | Scored on days |
|---|---|---|
| 1 | 0–239 | 240–279 |
| 2 | 0–279 | 280–319 |
| 3 | 0–319 | 320–359 |
| 4 | 0–359 | 360–399 |
| 5 | 0–399 | 400–439 |

- **The score of a model** is the mean of its five fold errors (mean absolute error, in basis points).
- **The number of trees** is one number for all five folds: the count at which the average of the five validation curves is lowest. The five models grow together, one tree at a time, and stop when that average has not improved for 50 trees. The limit is 1,500 trees.
- **Days 440–480 are not used for any choice.** The final model of version 2 is scored on them once, at the end.

## The Rule for Adopting a Change

A change is a setting, a group of features or a way of combining predictions. It is adopted only if, against the model it would replace,

1. its mean walk-forward error is lower,
2. its error is lower in at least 4 of the 5 folds, and
3. its error is lower on at least 60% of the 200 validation days.

Otherwise the current model stays. If two candidates for the same choice both pass, we take the one with the lower mean error.

## What May Change, in Three Stages

**Stage 1: settings.** The 42 features of version 1. One setting is changed at a time from version 1's values:

| Setting | Version 1 | Values tried |
|---|---|---|
| Leaves per tree | 127 | 31, 63, 255, 511 |
| Minimum rows per leaf | 200 | 50, 1,000, 5,000 |
| Share of features per tree | 0.8 | 0.5, 1.0 |
| Share of rows per tree | 0.8 | 0.6, 1.0 |
| L2 penalty | 1 | 0, 10, 100 |

Then the adopted values are tried together. The combination is kept if it passes the rule against version 1's settings and its error is lower than every single change's. Otherwise we keep the single adopted change with the lowest error.

Last, the learning rate is lowered from 0.1 to 0.05 and then to 0.02, with more trees: a limit of 3,000 trees and a stop after 100 trees without improvement at 0.05, and 7,500 and 250 at 0.02. Each rate is judged by the rule against the model kept so far. The loss stays the absolute error.

**Stage 2: features.** Five groups. Each is added alone to the 42 features, with version 1's settings, and judged by the rule. Then the adopted groups are tried together, as in stage 1: the combination is kept if it passes the rule and its error is lower than every single group's, otherwise we keep the single adopted group with the lowest error. Last, the kept groups with the settings of stage 1 have to pass the rule against the model of stage 1.

| Group | What it adds |
|---|---|
| Price gaps | The far and near prices against the weighted price, the reference price against the mid price, the matched size against the book |
| The day so far | Each stock's own history within the day beyond 60 seconds: changes over 120 seconds, recent volatility, the position in the day's range, averages over the last minute, growth since the first snapshot |
| The cross-section | Each stock's rank among all stocks at the same snapshot on the main features, and how spread out the market is |
| The index | The index's weights, estimated from days 0–239, the index-weighted move of the market, and each stock's move against it |
| Which stock | The stock's number, as a category |

Every feature uses only the current snapshot or earlier snapshots of the same day, plus the index weights. Each one has to give the same numbers when it is built one snapshot at a time, as in live prediction.

**Stage 3: combining.** Three candidates, in this order. Each is judged by the rule against the model kept so far, with the number of trees held at that model's count:

- the average of five fits that differ only in their random seed;
- centering: at each snapshot, subtract the index-weighted average of the predictions, because the index-weighted average of the targets is zero by construction;
- refitting every 10 days as new days arrive, against fitting once, if it fits within Kaggle's run-time limit for an entry. This comparison uses one seed on both sides, because five would take too long.

**Not in version 2:** neural networks and other model families. The model stays gradient-boosted trees.

## Kaggle Entries

- **At most three new entries,** one per stage, and only for a stage in which a change was adopted.
- **Each entry is decided by the walk-forward rule alone,** before its Kaggle score is known. No choice is made from a Kaggle score.
- **Every entry is reported** with its score, whatever it is. The headline score of version 2 is the last entry's.
- **An entry fits its model on all 481 training days,** with the settings, the features and the number of trees fixed by the walk-forward. The index weights are then estimated from all 481 days too.
- The entries go to a private Kaggle notebook until the project is finished.

## What Is Reported

- Every run, in the record of runs, including quick checks and failed runs.
- Every candidate that was tried, adopted or not.
- Version 1's numbers next to version 2's.
- The final check on days 440–480: the final model of version 2, fit on days 0–439. Next to it, version 1's model fit on the same days, so that the gain from 40 more days of data is not counted as a gain of version 2.

## Stopping

Three stages, then the final check on days 440–480 and the write-up. There is no fourth stage, and no tuning after the final check or after a Kaggle score, whatever they show.

## Notes Added Later

**2026-12-14, 02:10 Pacific time.** Written while the first two full runs were on Kaggle and before any of their results had been seen. In stages 1 and 2 the page says that a combination is kept if "its error is lower than every single change's" (or "every single group's"). This means every single change that passed the rule, because those are the ones that could be kept in its place. The notebooks were written that way before the runs. The record of the stage says whether a change that did not pass had a lower error than the combination.

**2026-12-14, 05:18 Pacific time.** Written after stages 1 and 2 were finished and before the first full run of stage 3. The quick check of notebook 06 (20 of the 200 stocks, at most 200 trees) had ended and we had not read its output. Stage 3 says that refitting is a candidate "if it fits within Kaggle's run-time limit for an entry", and that its comparison uses one seed. It does not say what the entry is when the five-seed average has been adopted too. Five fits, refit every 10 days, may not fit in the limit, while fewer would. We settle this now. The numbers are from the competition's own pages, which we read today. The first-place write-up reports that retraining during the test period lowered its error, so we do not want the entry to lose refitting to a point this page left open.

- **The limit** is 9 hours for a notebook (the competition's Code Requirements page). The hidden test data is about 64 days: 3 days repeated from the training file and, by our count from the competition's timeline, about 61 new ones. So an entry that refits every 10 days fits its model about 7 times.
- **If refitting passes the rule and the five-seed average was not adopted,** the entry refits every 10 days with one seed.
- **If both pass,** we plan the run time of five seeds refit every 10 days from the fit times measured in the earlier entries. If the plan is at most 6.5 hours, that is the entry. If it is longer, refitting with one seed has to pass the rule a second time, against the kept model with its five seeds fit once. If it passes, the entry refits every 10 days with the largest number of seeds, from one to four, whose planned run time is at most 6.5 hours. If it does not pass, the entry is the kept model, fit once.
- **The entry protects itself against the limit.** It skips a refit when the run has already taken too long to finish one safely, and goes on predicting with the last model.
- **The final check on days 440–480** scores the model the way the entry uses it. If the entry refits, the final check refits every 10 days too, with the same number of seeds.
