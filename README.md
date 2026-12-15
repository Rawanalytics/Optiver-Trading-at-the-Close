# Trading at the Close: Can Order-Book Data Predict the Next 60 Seconds?

**Research question:** In the last 10 minutes of the trading day, can the state of the closing auction and of the order book predict how a Nasdaq stock will move over the next 60 seconds relative to the market, and is the predicted move large enough to pay for crossing the bid-ask spread?

The data and the score come from the Kaggle competition [Optiver - Trading at the Close](https://www.kaggle.com/competitions/optiver-trading-at-the-close). Every trading day on Nasdaq ends with a closing auction that sets the official closing price. In the last 10 minutes the exchange publishes how the auction is building, and a market maker has to combine that with the regular order book to price each stock into the close. The competition asks for one prediction per stock every 10 seconds. It ended in March 2024, so the entries here are late ones with no official rank. We use the competition as a research problem with an outside judge: Kaggle scores each entry on data that we never see.

The project has two versions. **Version 1** asks whether the signal is there. Its split and its model settings were fixed in advance and not tuned. **Version 2** asks how much lower the error gets when the settings, the features and the way the predictions are combined are chosen with care. Every choice of version 2 was made by walk-forward validation under a rule fixed before its first run ([`reports/version2_rules.md`](reports/version2_rules.md)). Version 1 is the baseline, and nothing in it was changed.

## Result in brief

| | Walk-forward MAE, days 240–439 | MAE, days 440–480 | Kaggle's hidden test data |
|---|---|---|---|
| Predicting zero | 6.2568 | 5.9095 | 5.6036 |
| Version 1 | 6.1266 | 5.7970 | 5.4868 |
| Version 2 | 6.1088 | 5.7732 | 5.4740 |

Lower is better, in basis points. Version 1's walk-forward error is that of its settings and its 42 features on the five folds of version 2. On days 440–480 version 1 is shown as reported, fit on days 0–399. Fit on days 0–439 like version 2, it scores 5.7898. For version 2 the last two columns are not as clean a test as they were for version 1, because we had seen version 1's results on both before we built version 2.

**Version 1: is the signal there?**

- **The model beats predicting zero by a small and steady margin.** Gradient boosting on 42 features has a mean absolute error of 5.7970 basis points on 41 days that no choice had touched, against 5.9095 for predicting zero (1.90% lower). Its error is lower on every one of the 41 days.
- **Kaggle's hidden test data agree.** The entry scores 5.4868 against 5.6036 for predicting zero (2.08% lower). It is a late entry, so it has no rank. On the final leaderboard of 3,225 teams that score would have placed 1,355th or 1,356th, at about the 42% mark. The scored notebook is [public on Kaggle](https://www.kaggle.com/code/rawibaransy/optiver-close-entry).
- **The model has ranking skill.** Across the stocks at one snapshot, the rank correlation between prediction and outcome averages 0.18, and its daily average is positive on all 41 days. The tenth of the stocks with the highest predictions moved 5.55 basis points more over the next minute than the tenth with the lowest.
- **On average the signal is smaller than half the spread.** The move captured in the predicted direction averages 1.02 basis points against a half spread of 2.53, and 8.27 against 10.22 for the top 1% of predictions. On this evidence the signal does not pay for a trade made only to capture it.
- **None of the three feature groups we removed carries the signal by itself.** Removing the auction features, the order book features or the changes within the day costs at most about a sixth of the model's gain.

**Version 2: how much lower does the error get?**

- **Every change was judged by one rule, fixed before the first run.** Five walk-forward folds on days 0–439. A change is adopted only if its mean error over the folds is lower, it is lower in at least 4 of the 5 folds, and it is lower on at least 60% of the 200 validation days. We judged 24 candidate changes and adopted 6.
- **What passed.** A lower learning rate (0.02 in place of 0.1, with 1,615 trees), two groups of new features (15 features), the average of five fits with different seeds, and centering the predictions with index weights estimated from the data. The walk-forward error falls from 6.1266 to 6.1088 basis points, against 6.2568 for predicting zero. Each step is small: between 0.0016 and 0.0065.
- **What did not pass.** None of 14 single changes of a setting, three of the five feature groups, and fitting the model again every 10 days. Refitting lowered the error in all five folds, but it was lower on 118 of the 200 validation days, and the rule asks for 120. On 50 of the 200 days the two sides are the same model and cannot differ. We applied the rule as it was written.
- **Kaggle's hidden test data.** Three entries, one per stage, each fixed before its score was known: 5.4845, 5.4794 and 5.4740, against 5.4868 for version 1 and 5.6036 for predicting zero. Each is lower than the one before. The last is 2.31% below predicting zero. Its gain over version 1 is 0.23% of version 1's score, smaller than the 0.29% of the walk-forward. They are late entries with no rank, and we had seen version 1's score before we built version 2. On the final leaderboard of 3,225 teams 5.4740 would have placed between 908th and 918th, at about the 28% mark. A quarter of all teams have a score between 5.4732 and 5.4755, so a small gain moves many places there.
- **The final check on days 440–480.** No choice of version 2 used these days, but we had seen version 1's results on them before we built it. Version 2 scores 5.7732 against 5.7898 for version 1 fit on the same days, 0.29% lower, and it is lower on 40 of the 41 days. The walk-forward gain was 0.29% too.
- **The trading answer does not change.** Against version 1 fit on the same days, version 2 ranks a little better (an average rank correlation of 0.192 against 0.184) and captures a little more (1.14 basis points against 1.08). The captured move is still below the half spread of 2.53, and for the top 1% of predictions it is 8.73 against 9.79.

The full write-up is in [`reports/report.md`](reports/report.md).

## Data

The competition's training file: 5,237,980 rows for 200 Nasdaq stocks over 481 trading days, with one snapshot every 10 seconds over the last 10 minutes of the day. Each row holds the state of the closing auction (matched size, unmatched imbalance and its side, reference, far and near prices) and of the regular order book (best bid and ask, their sizes, the weighted average price). The target is the stock's move over the next 60 seconds minus the move of an index over the same 60 seconds, in basis points. The score is the mean absolute error, and lower is better.

The file is not in this repository. It belongs to the competition and can be downloaded from Kaggle after accepting its rules.

## How the comparison is set up

The split is by trading day and was fixed before any model was fit.

| Days | Rows | Used for |
|---|---|---|
| 0–399 | 4,346,980 | Fitting the models |
| 400–439 | 440,000 | Choosing the number of trees and comparing models |
| 440–480 | 451,000 | One final check, after every choice is made |
| Kaggle's hidden test data (after day 480) | not seen | The final exam, scored by Kaggle |

Rows as in the file. 87 rows of days 0–399 and 1 row of days 400–439 have no target and are dropped.

The boosting settings were fixed in advance and not tuned. For the second run we added two settings that only make the fit repeatable, and no number changed. Every feature at a snapshot uses only that snapshot or earlier snapshots of the same day. The Kaggle entry checks on the last training day that building the features one snapshot at a time gives the same numbers as building them for the whole file.

**Version 2** judges every change by walk-forward validation on days 0–439. Each of five folds fits the model on all days before a date and scores it on the 40 days that follow (days 240–279, 280–319, 320–359, 360–399 and 400–439). A change is adopted only if its mean error over the five folds is lower, it is lower in at least 4 of the 5 folds, and it is lower on at least 60% of the 200 validation days. The folds, the rule and the list of candidates were committed before the first run. Days 440–480 are used for no choice and score the finished model once. They are not as clean as they were for version 1, because we decided to build version 2 after seeing version 1's results on them. The same holds for the Kaggle score.

## Notebooks

| Notebook | What it does |
|---|---|
| [`01_data_and_features.ipynb`](notebooks/01_data_and_features.ipynb) | The data on days 0–399, the split and the 42 features |
| [`02_models_and_validation.ipynb`](notebooks/02_models_and_validation.ipynb) | Predicting zero, a simple linear model and gradient boosting; the final check on days 440–480; ranking skill; the signal against the spread; which information matters |
| [`03_kaggle_entry.ipynb`](notebooks/03_kaggle_entry.ipynb) | Version 1's entry as submitted to Kaggle: the model fit on all 481 days, predicting through the competition's API. It runs on Kaggle, so it is stored here without outputs. The executed copy is [public on Kaggle](https://www.kaggle.com/code/rawibaransy/optiver-close-entry) |
| [`04_walk_forward_and_settings.ipynb`](notebooks/04_walk_forward_and_settings.ipynb) | Version 2, stage 1: the five folds, version 1's settings on them, 14 single changes of a setting and two lower learning rates |
| [`05_feature_groups.ipynb`](notebooks/05_feature_groups.ipynb) | Stage 2: the index weights estimated from the data, and five groups of new features, each judged alone and the kept ones together |
| [`06_together_seeds_and_centering.ipynb`](notebooks/06_together_seeds_and_centering.ipynb) | The kept feature groups with the settings of stage 1. Stage 3: the average of five seeds, and centering |
| [`07_refitting.ipynb`](notebooks/07_refitting.ipynb) | Stage 3: fitting again every 10 days against fitting once, and what the entry does within Kaggle's 9 hours |
| [`08_final_check.ipynb`](notebooks/08_final_check.ipynb) | The finished model of version 2 on days 440–480, next to version 1 |
| [`09_kaggle_entry_version_2.ipynb`](notebooks/09_kaggle_entry_version_2.ipynb) | The last entry of version 2 as submitted to Kaggle. It runs on Kaggle, so it is stored here without outputs |

Each research notebook ends with an Observations section that states what the results show and where the evidence is.

## Repository structure

```
notebooks/   numbered notebooks (read in order): 01 to 03 are version 1, 04 to 09 are version 2
src/         features.py (the 42 features of version 1, shared by the research notebooks and the entries)
             features2.py (the feature groups of version 2, the index weights, centering)
             walkforward.py (the five folds and the rule for adopting a change)
             evaluation.py (the split of version 1, the score, the ranking checks), plotting.py (shared figure style)
tools/       run the notebooks on Kaggle, build and submit the entries, save the figures
reports/     the write-up and its figures; for version 2 the rules fixed in advance (version2_rules.md),
             the record of every run (version2_runs.md), what each entry used (version2_entries.json)
             and the numbers the notebooks saved (results/)
```

## Setup

The notebooks run on Kaggle, where the data and the scoring are. The tools need the Kaggle command-line tool, a Kaggle account that has accepted the competition's rules, and one login.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
kaggle auth login

python tools/kaggle_run.py push 01_data_and_features.ipynb 02_models_and_validation.ipynb
python tools/kaggle_run.py status
python tools/kaggle_run.py fetch <folder>          # the executed notebooks and the saved numbers

python tools/build_entry.py 202                    # the number of trees notebook 02 chose
python tools/kaggle_entry.py push
python tools/kaggle_entry.py submit <version> "<message>"
python tools/kaggle_entry.py scores

python tools/build_entry2.py "stage 3" 09          # an entry of version 2, from reports/version2_entries.json
python tools/kaggle_entry.py push --version2
```
