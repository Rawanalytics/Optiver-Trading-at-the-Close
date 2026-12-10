# Trading at the Close: Can Order-Book Data Predict the Next 60 Seconds?

**Research question:** In the last 10 minutes of the trading day, can the state of the closing auction and of the order book predict how a Nasdaq stock will move over the next 60 seconds relative to the market, and is the predicted move large enough to pay for crossing the bid-ask spread?

The data and the score come from the Kaggle competition [Optiver - Trading at the Close](https://www.kaggle.com/competitions/optiver-trading-at-the-close). Every trading day on Nasdaq ends with a closing auction that sets the official closing price. In the last 10 minutes the exchange publishes how the auction is building, and a market maker has to combine that with the regular order book to price each stock into the close. The competition asks for one prediction per stock every 10 seconds. It ended in March 2024, so the entry here is a late one with no official rank. We use the competition as a research problem with an outside judge: Kaggle scores the entry on data that we never see.

## Result in brief

- **The model beats predicting zero by a small and steady margin.** Gradient boosting on 42 features has a mean absolute error of 5.7970 basis points on 41 days that no choice had touched, against 5.9095 for predicting zero (1.90% lower). Its error is lower on every one of the 41 days.
- **Kaggle's hidden test data agree.** The entry scores 5.4868 against 5.6036 for predicting zero (2.08% lower). It is a late entry, so it has no rank. On the final leaderboard of 3,225 teams that score would have placed 1,355th or 1,356th, at about the 42% mark. The scored notebook is [public on Kaggle](https://www.kaggle.com/code/rawibaransy/optiver-close-entry).
- **The model has ranking skill.** Across the stocks at one snapshot, the rank correlation between prediction and outcome averages 0.18, and its daily average is positive on all 41 days. The tenth of the stocks with the highest predictions moved 5.55 basis points more over the next minute than the tenth with the lowest.
- **On average the signal is smaller than half the spread.** The move captured in the predicted direction averages 1.02 basis points against a half spread of 2.53, and 8.27 against 10.22 for the top 1% of predictions. On this evidence the signal does not pay for a trade made only to capture it.
- **None of the three feature groups we removed carries the signal by itself.** Removing the auction features, the order book features or the changes within the day costs at most about a sixth of the model's gain.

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

## Notebooks

| Notebook | What it does |
|---|---|
| [`01_data_and_features.ipynb`](notebooks/01_data_and_features.ipynb) | The data on days 0–399, the split and the 42 features |
| [`02_models_and_validation.ipynb`](notebooks/02_models_and_validation.ipynb) | Predicting zero, a simple linear model and gradient boosting; the final check on days 440–480; ranking skill; the signal against the spread; which information matters |
| [`03_kaggle_entry.ipynb`](notebooks/03_kaggle_entry.ipynb) | The entry submitted to Kaggle: the model fit on all 481 days, predicting through the competition's API. It runs on Kaggle, so it is stored here without outputs. The executed copy is [public on Kaggle](https://www.kaggle.com/code/rawibaransy/optiver-close-entry) |

Each research notebook ends with an Observations section that states what the results show and where the evidence is.

## Repository structure

```
notebooks/   numbered notebooks (read in order)
src/         features.py (the 42 features, shared by the research notebooks and the entry), evaluation.py (the split, the score, the ranking checks), plotting.py (shared figure style)
tools/       run the notebooks on Kaggle, build and submit the entry, save the figures
reports/     the write-up and its figures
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
```
