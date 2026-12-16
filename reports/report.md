# Trading at the Close: Can Order-Book Data Predict the Next 60 Seconds?

## Summary

In this project I ask whether the state of the closing auction and of the order book can predict how a Nasdaq stock moves over the next 60 seconds, relative to the market, in the last 10 minutes of the trading day. The data and the score come from a Kaggle competition, Optiver - Trading at the Close. I fixed the split and the model's settings before I fit anything, chose one thing (the number of trees) on a block of days set aside for it, and then scored the model on 41 later days that no choice had touched.

On those 41 days a gradient boosting model on 42 features has a mean absolute error of 5.7970 basis points. Predicting zero, which says that every stock moves with the index, has 5.9095. So the model's error is 1.90% lower, and it is lower on every one of the 41 days. Kaggle's hidden test data, which I never see, give the same answer: 5.4868 against 5.6036 for predicting zero, 2.08% lower.

The model also has ranking skill at almost every moment. Across the stocks at one snapshot, the rank correlation between its prediction and the move that followed averages 0.18, and its daily average is positive on all 41 days. The tenth of the stocks with the highest predictions moved 5.55 basis points more over the next minute than the tenth with the lowest.

The signal is there, and it is small. The move the model captures is 1.02 basis points on average, and half the bid-ask spread is 2.53. Even for the top 1% of predictions it is 8.27 against 10.22. So on this evidence the signal does not pay for a trade made only to capture it. It could still help someone who is trading anyway, and I do not test that here.

**Version 2** asks how much lower the error gets when the model's settings, its features and the way the predictions are combined are chosen with care. Every change was judged by walk-forward validation on five folds, under a rule I committed before the first run. Of 24 candidate changes 6 were adopted: a lower learning rate (two steps), two groups of new features, the average of five seeds, and centering the predictions with index weights estimated from the data. The walk-forward error falls from 6.1266 to 6.1088 basis points. On days 440–480, which no choice of version 2 used, version 2 scores 5.7732 against 5.7898 for version 1 fit on the same days. On Kaggle's hidden test data it scores 5.4740 against 5.4868, which is 2.31% below predicting zero where version 1 was 2.08% below. The gain over version 1 is 0.29% of version 1's error in the walk-forward and on days 440–480, and 0.23% on the hidden test data. I had seen version 1's results on days 440–480 and on the hidden test data before I built version 2, so neither is as clean a test as it was for version 1. Fitting the model again every 10 days lowered the error in all five folds, but it missed one condition of the rule by two days, so it was not adopted. The gains are small, and the answer of version 1 does not change: the signal is there, and on average it is smaller than half the spread.

## 1. The Question

**Research question.** In the last 10 minutes of the trading day, can the state of the closing auction and of the order book predict how a Nasdaq stock will move over the next 60 seconds relative to the market, and is the predicted move large enough to pay for crossing the bid-ask spread?

Every trading day on Nasdaq ends with a closing auction, which sets the official closing price. In the last 10 minutes the exchange publishes how the auction is building: how much is already matched, how much is left unmatched and on which side. A market maker has to combine that with the regular order book to price each stock into the close. The competition asks for this, one prediction per stock every 10 seconds.

The competition ended in March 2024, so my entries are late ones and have no official rank. I use the competition as a research problem with an outside judge. Kaggle scores each entry on data that I never see, and I did not tune toward that score.

## 2. Data

The training file has 5,237,980 rows and 17 columns: 200 stocks, 481 trading days and 55 snapshots a day, one every 10 seconds from 0 to 540 seconds into the last 10 minutes. Not every stock is in the file on every day. Stocks and days are numbered and not named. The file is not in the repository. It belongs to the competition and can be downloaded from Kaggle after accepting its rules.

| Columns | What they describe |
|---|---|
| `matched_size`, `imbalance_size`, `imbalance_buy_sell_flag` | The closing auction: the amount that can already be matched at the reference price, the amount left unmatched, and its side |
| `reference_price`, `far_price`, `near_price` | The auction's prices: the price the matching is quoted at, the price at which the auction orders alone would cross, and the same price when the orders in the regular book are counted too |
| `bid_price`, `ask_price`, `bid_size`, `ask_size`, `wap` | The regular order book: the best bid and ask, their sizes, and the weighted average price |
| `target` | What is predicted (Section 3) |

Prices are scaled so that each stock's weighted price is 1 at the start of the window. This means a price difference times 10,000 is a move in basis points (one basis point is 0.01%). Sizes are in dollars. 88 rows have no target and I drop them. The far and near prices are published only in the last five minutes, so they are missing in the first half of the window.

## 3. What Is Predicted and How It Is Scored

The target is the move of the stock's weighted price over the next 60 seconds minus the move of an index over the same 60 seconds, in basis points. The index is a weighted index of Nasdaq stocks built by the competition's host. The weighted price (`wap`) is the average of the best bid and the best ask, each weighted by the size on the other side, so it sits closer to the side with less size.

The score is the mean absolute error (MAE) over all rows, in basis points, and lower is better. Predicting zero for every row is the benchmark. It says that every stock will move with the index, and it scores the mean absolute target.

## 4. Rules Fixed in Advance

This project has no formal protocol. It has three rules, which I fixed before any model was fit.

1. **The split is by trading day and is never shuffled.** Rows of the same day are not independent.

| Days | Rows | Used for |
|---|---|---|
| 0–399 | 4,346,980 | Fitting the models |
| 400–439 | 440,000 | Choosing the number of trees and comparing models |
| 440–480 | 451,000 | One final check, after every choice is made |
| Kaggle's hidden test data (after day 480) | not seen | The final exam, scored by Kaggle |

Rows as in the file. 87 rows of days 0–399 and 1 row of days 400–439 have no target and are dropped.

2. **The boosting settings are fixed before the fits and are not tuned.** The one thing I choose is the number of trees, on days 400–439. For the second run I added two settings that only make the fit repeatable, and no number changed (Section 20).
3. **Every feature at a snapshot uses only that snapshot or earlier snapshots of the same day.** The Kaggle entry runs the same feature code, and it checks on the last training day (day 480) that building the features one snapshot at a time gives the same numbers as building them for the whole file.

## 5. A First Look at the Data (Notebook 01)

Everything in this section uses days 0–399 only.

**The target is centered on zero and has fat tails.** Its mean is −0.05 and its standard deviation is 9.55. Half of the targets lie between −4.62 and 4.47, and one in a hundred is above 26.36. The excess kurtosis is 21.94 (a normal distribution has 0). Predicting zero scores 6.4927 on these days.

**The auction changes at the 300-second mark.** The far and near prices appear there. At the same moment the unmatched imbalance, as a share of the size already matched, falls from 0.16 to 0.06 (medians at 290 and 300 seconds). Also the size of the moves changes through the window. The mean absolute target is largest at 270 seconds (9.5 basis points) and smallest at 490 seconds (5.1).

![The bid-ask spread, the unmatched imbalance and the share of rows with a far price, by time in the auction](figures/01_auction_through_the_day.png)

*Top: the mean bid-ask spread. Middle: the median unmatched imbalance as a share of the matched size. Bottom: the share of rows that have a far price. All by time in the last 10 minutes, on days 0–399.*

**No single feature relates strongly to the target.** The largest rank correlation in absolute size is −0.14, for the gap between the weighted price and the middle of the spread. The signs say that when the weighted price sits above the middle of the spread, which happens when more size is on the bid, the move that follows tends to be down. Also the changes of the weighted price over the last 10 to 60 seconds have negative signs (−0.05 to −0.08), so after a recent move the move that follows tends to go the other way.

![Rank correlation of the 15 strongest features with the target](figures/01_feature_rank_correlations.png)

*Rank correlation with the target, one feature at a time, on a sample of 500,000 rows of days 0–399. The colors are the four feature groups.*

## 6. Features and Models

`src/features.py` builds 42 features in four groups.

| Group | Features | What they hold |
|---|---|---|
| Raw columns | 11 | Time in the auction, sizes and prices as given |
| Auction imbalance | 9 | The signed imbalance, its size next to the matched size and next to the book, the gaps between the far, near, reference and weighted prices, where the stock's imbalance ranks among all stocks at that moment, and the average imbalance of all stocks |
| Order book | 5 | The spread, where the weighted price sits inside it, the size at the best bid and ask together, and which side of the book is heavier (also as a rank among all stocks) |
| Changes within the day | 17 | Moves of the weighted price, the reference price, the imbalance and the tilt of the book over the last 10, 30 and 60 seconds, the growth of the matched size over the last 10 seconds, the average move of all stocks (my stand-in for the index), and the stock's move relative to that average |

I compare three forecasts.

- **Zero.** The benchmark.
- **A simple linear model.** A least-squares regression on six of the features: the imbalance next to the matched size, the tilt of the order book, three price gaps and the stock's move against the average move of all stocks over the last minute. Each feature is cut at its 1st and 99th percentile on days 0–399, and missing values are set to zero.
- **Gradient boosting.** Many decision trees, each one built to reduce the errors left by the trees before it, on all 42 features (LightGBM). It is fit on the absolute error, which is the score itself. The main settings are a learning rate of 0.1, up to 127 leaves per tree, at least 200 rows per leaf, and 80% of the features and of the rows per tree. Fitting stops when the error on days 400–439 has not improved for 50 trees. That rule kept 202 trees of a possible 1,500.

## 7. Results on Days 440–480 (Notebook 02)

### 7.1 Accuracy

| Forecast | MAE, days 400–439 | MAE, days 440–480 | Below zero, days 440–480 |
|---|---|---|---|
| Zero | 6.0799 | 5.9095 | |
| Linear model | 6.0312 | 5.8709 | 0.65% |
| Gradient boosting | 5.9398 | 5.7970 | 1.90% |

Both models beat predicting zero on the days that no choice had touched, and boosting beats it by more. Boosting has a lower error than zero on all 41 days, by 0.04 to 0.19 basis points a day, and a lower error than the linear model on all 41 days. The linear model beats zero on 34 of the 41 days. The gain is steady but small: the boosted model removes about 2% of the error.

![Boosting's gain over predicting zero on each of the 41 days](figures/02_gain_by_day.png)

*The mean absolute error of predicting zero minus the boosted model's, by day. Every bar is above zero.*

### 7.2 Ranking Skill

The score measures the size of the errors. A trader also asks whether the stocks with the higher predictions go on to move up more than the others. The information coefficient (IC) is the rank correlation, across the stocks at one snapshot, between the prediction and the move that followed. An IC of zero means no ranking skill.

Over the 2,255 snapshots of days 440–480 the mean IC is 0.179, and it is positive at 97.4% of them. Snapshots of the same day are not independent, so I also take one mean IC per day. It is positive on all 41 days, with a standard deviation of 0.019 across days. This gives a t-score of about 60 if I treat the 41 days as independent. By time in the auction the mean IC is lowest at 330 seconds (0.11) and highest at the last snapshot (0.40).

I also sort the stocks at each snapshot into ten buckets by prediction. The mean move that followed rises from −3.02 basis points in the lowest bucket to 2.53 in the highest, and no bucket is out of order. The gap between the two is 5.55 basis points over 60 seconds.

![Mean move by prediction bucket, and mean IC by time in the auction](figures/02_alpha_checks.png)

*Top: the mean move that followed, for ten buckets of stocks sorted by prediction at each snapshot. Bottom: the mean IC at each snapshot time. Days 440–480.*

### 7.3 Signal Against the Spread

A trade that buys at the ask or sells at the bid pays about half the spread to get in. I take the rows with the largest predictions in absolute size and compare the average move in the predicted direction with the average half spread on those rows.

| Rows, by size of prediction | Captured move | Half spread | Difference |
|---|---|---|---|
| All | 1.02 | 2.53 | −1.50 |
| Top 50% | 1.76 | 3.16 | −1.40 |
| Top 10% | 3.83 | 5.23 | −1.40 |
| Top 1% | 8.27 | 10.22 | −1.95 |

All numbers are in basis points, and the differences are taken before rounding. The captured move is smaller than half the spread in every row. The larger predictions come with wider spreads, so the shortfall does not close. This is a description and not a trading test. It has no model of fills, no cost of getting out and no cost of trading the index side, and I expect each of these to add to the cost.

### 7.4 Which Information Matters

I look at this in two ways. The model's own gain adds up, for each feature, how much the splits made on it improved the fit on days 0–399, as LightGBM measures it. In the direct test I fit the model again without one group at a time, with the same settings and the same number of trees (202).

| Group | Share of the model's gain | Rise in MAE without the group |
|---|---|---|
| Order book | 31.6% | 0.0039 |
| Auction imbalance | 24.0% | 0.0112 |
| Changes within the day | 23.2% | 0.0196 |
| Raw columns | 21.1% | not tested |

The model's whole gain over zero is 0.1125, so the largest loss is about a sixth of it. None of the three groups I removed carries the signal by itself. The two views disagree about the order book: it has the largest share of the gain and the smallest loss when I remove it. A likely reason is that the raw sizes and prices stay in the model, and the trees can rebuild most of the order book features from them. I ran each fit with one seed, and I did not test whether these differences are larger than the variation between seeds.

## 8. Kaggle's Hidden Test Data (Notebook 03)

The entry fits the same model on all 481 days, with the settings and the number of trees (202) of notebook 02, and predicts through the competition's API. The API hands over one snapshot at a time and accepts the next one only after the predictions for the current one are in. Before predicting, the notebook replays day 480 one snapshot at a time and compares the features with the ones built for the whole file. The largest difference is zero.

| Entry | Score on the hidden test data |
|---|---|
| Predicting zero | 5.6036 |
| Gradient boosting (the entry) | 5.4868 |

Lower is better. The entry's error is 2.08% below zero's, against 1.90% on days 440–480. So the gain I measured did not shrink on data I could not see. The scored notebook is public on Kaggle, with its output: https://www.kaggle.com/code/rawibaransy/optiver-close-entry

The competition ended in March 2024, so the entry has no rank. For scale, the final leaderboard lists 3,225 teams with a score. The best score is 5.4030 and the median is 5.4955. 397 teams have exactly the score of predicting zero. 1,354 teams have a lower score than 5.4868 and one has the same score, so the entry would have placed 1,355th or 1,356th, at about the 42% mark. I fixed the model's settings in advance and did not tune them toward the leaderboard.

## 9. Conclusion of Version 1

**Can order-book data predict the next 60 seconds of the close? Yes, by a small and steady margin, and on average not by enough to pay half the spread.**

- **The signal is there.** The boosted model's error is 1.90% below zero's on 41 days that no choice had touched and 2.08% below on Kaggle's hidden test data. It is lower on every one of the 41 days.
- **The model has ranking skill.** The mean IC is 0.18, its daily average is positive on all 41 days, and the mean move rises from the lowest prediction bucket to the highest without a step out of order.
- **On average the signal is smaller than half the spread.** The captured move is below half the spread for all rows and for the top 50%, 10% and 1% of predictions. On this evidence the signal does not pay for a trade made only to capture it. It could still help someone who is trading anyway, for example in choosing when to trade or which way to lean a quote. I do not test that here.
- **None of the three feature groups I removed carries the signal by itself.** Removing any one of them costs at most about a sixth of the gain.

## 10. Limitations of Version 1

- **One period.** The final check is 41 consecutive days. Kaggle's hidden test data are a second check on later days, but I see only one score per entry from them.
- **The model is not tuned.** I fixed its settings in advance and chose only the number of trees. A lower learning rate, more features or several models averaged would probably score better. The best score on the leaderboard is 5.4030.
- **The spread comparison is a description.** It has no fills, no cost of getting out and no index side. Also the weighted price is not a price anyone trades at, so a move in it is not the same as a move in the bid or the ask.
- **The feature tests rest on one seed.** I did not test whether the differences between feature groups are larger than the variation between seeds, and I did not test the raw columns as a group.
- **Rows without a target are dropped before the features are built.** A separate count on the training file shows that the 88 rows lie on four stock-days whose prices are missing in every row, all before day 440. Dropping them first can change two things, and only where a dropped row has sizes at the best bid and ask. The changes of the book's tilt on later rows of that stock-day can be missing where they would have had a value. And the rank of the book's tilt at that snapshot is taken over one stock fewer. In notebook 01, where no row is dropped, the tilt is missing in about 87 rows of days 0–399, and 87 rows of those days have no target. So I expect that most of the dropped rows have no sizes and change nothing. I did not count the exceptions.
- **The index is treated as unknown.** The target is a move relative to an index whose weights are not given. I use the average move of the stocks in its place.
- **The model does not learn during the test.** The API reveals the previous day's targets each day, and the entry does not use them.
- **A late entry.** The score is real and checked by Kaggle, but it was made after the competition closed and has no rank.

## 11. Version 2: Why, and Under Which Rules

Version 1 answered one question: is the signal there. I fixed its settings in advance and did not tune them (Section 4), and Section 10 lists what that left out: the model is not tuned, the index is treated as unknown, and the model does not learn during the test. The competition's own goal is the lowest error. Version 2 asks how much lower the error gets when the settings, the features and the way the predictions are combined are chosen with care. The data, the target and the score are the same. Version 1 stays as the baseline, and nothing in it was changed.

I wrote the rules of version 2 in `reports/version2_rules.md` and committed them before its first run. The commit is at 01:14:28 Pacific time on 2026-12-14. The first runs were the quick checks of notebooks 04 and 05. By Kaggle's record of the two notebooks they started at 01:14:37 and 01:14:41, and the first full runs started at 01:25. Later clarifications are dated notes at the end of that page, never edits. The branch was published only when version 2 was finished, so the time of that commit in the repository's history is my record of the order.

**Walk-forward validation.** Version 1 compared its models on one period of 40 days. Version 2 uses five. Each fold fits the model on all days before a date and scores it on the 40 days that follow.

| Fold | Fit on days | Scored on days | MAE of predicting zero |
|---|---|---|---|
| 1 | 0–239 | 240–279 | 5.8804 |
| 2 | 0–279 | 280–319 | 6.4262 |
| 3 | 0–319 | 320–359 | 6.4222 |
| 4 | 0–359 | 360–399 | 6.4755 |
| 5 | 0–399 | 400–439 | 6.0799 |

The score of a model is the mean of its five fold errors. I call it the walk-forward error, and the tables show it as the walk-forward MAE. The number of trees is one number for all five folds. The five models grow together, one tree at a time, and I take the count at which the average of the five validation curves is lowest. Fold 5 is the split of version 1. Days 440–480 are used for no choice.

**The rule for adopting a change.** A change is a setting, a group of features or a way of combining predictions. It is adopted only if, against the model it would replace,

1. its walk-forward error is lower,
2. its error is lower in at least 4 of the 5 folds, and
3. its error is lower on at least 60% of the 200 validation days.

Otherwise the current model stays. The rule has three conditions so that a change is adopted only when its gain is steady. That turned out to matter. The differences between candidates are a few thousandths of a basis point, while the error of a fold moves by 0.6 basis points with the period (5.88 to 6.48 for predicting zero). A lower mean alone could come from a few days.

**Gains.** A gain is the error of the model a candidate is judged against minus the candidate's own error, so a positive gain is better. Every gain in Sections 12 to 18 is computed before rounding, so it can differ by 0.0001 from the difference of two rounded errors. The gains on Kaggle's hidden test data are the exception, because Kaggle gives each score with four decimals (Section 17).

**Three stages.** Stage 1 changes the model's settings, stage 2 adds groups of features, and stage 3 changes how predictions are combined: averaging fits with different seeds, centering, and fitting again as new days arrive. The candidates of each stage were listed on the rules page before the first run. The model stays gradient-boosted trees.

**Kaggle entries.** At most three new entries, one per stage in which a change was adopted. Each entry is decided by the walk-forward rule alone, before its Kaggle score is known, and every entry is reported with its score.

**What I had already seen.** For version 1, days 440–480 were untouched by every choice. For version 2 they are not as clean, because I decided to build version 2 after seeing version 1's result on them and its Kaggle score. Also the competition ended in March 2024 and its best solutions are public. Version 2 uses three ideas that are public knowledge from the competition, and I name the source of each where it appears. No code is copied from those sources.

## 12. Stage 1: Settings (Notebook 04)

**The starting point.** Version 1's settings on the five folds have a walk-forward error of 6.1266 with 210 trees, against 6.2568 for predicting zero. That is 2.08% lower, and the model is below zero in every fold (by 1.79% to 2.30%) and on all 200 validation days. Fold 5 checks the new code: its curve is lowest at 202 trees, the count version 1 chose, and its error there is 5.9398, version 1's number.

**One setting at a time.** I changed five settings one at a time from version 1's values: the leaves per tree (31, 63, 255, 511 in place of 127), the minimum rows per leaf (50, 1,000, 5,000 in place of 200), the share of features per tree (0.5, 1.0 in place of 0.8), the share of rows per tree (0.6, 1.0 in place of 0.8) and the L2 penalty (0, 10, 100 in place of 1). None of the 14 candidates passed the rule. Their gains over version 1's settings lie between −0.0024 and +0.0005 basis points. The best one, giving every tree all the rows, is lower in 3 of the 5 folds and on 55% of the days. So in the range I tried, the error hardly depends on these five settings, and their fixed values cost version 1 nothing I can measure. For the leaves per tree the number of trees adjusts: with 31 leaves the model takes 504 trees, and with 511 leaves it takes 75.

![The gain of every candidate of stage 1 over the model it was judged against](figures/04_stage1_gains.png)

*The gain in walk-forward error of each candidate of stage 1 over the model it was judged against, in basis points. The 14 single changes of a setting are judged against version 1's settings, a learning rate of 0.05 against 0.1, and 0.02 against 0.05. Orange bars passed the rule. The labels are LightGBM's names for the settings: `num_leaves` is the leaves per tree, `min_child_samples` the minimum rows per leaf, `feature_fraction` the share of features per tree, `bagging_fraction` the share of rows per tree and `lambda_l2` the L2 penalty.*

**The learning rate.** A lower learning rate passed the rule twice.

| Learning rate | Trees | Walk-forward MAE | Gain | Folds lower | Days lower | Judged against |
|---|---|---|---|---|---|---|
| 0.1 (version 1) | 210 | 6.1266 | | | | |
| 0.05 | 364 | 6.1243 | 0.0023 | 5 of 5 | 66.0% | 0.1 |
| 0.02 | 1,674 | 6.1218 | 0.0025 | 5 of 5 | 71.0% | 0.05 |

Stage 1 keeps a learning rate of 0.02 with 1,674 trees. Against version 1's settings it gains 0.0048 basis points. It is lower in all five folds, by 0.0039 to 0.0054, and on 159 of the 200 validation days (79.5%). The gain is steady but small: the model's gain over predicting zero goes from 0.1302 to 0.1350. It also costs time, 61.5 minutes for the five folds against 9.7. The second step gained about as much as the first, so a still lower rate might gain more. My rules stop at 0.02.

## 13. Stage 2: Features (Notebook 05)

**The index weights.** The target is a stock's move minus the index's move, and the competition does not give the index's weights. They can be estimated from the data. A stock's own move over the next 60 seconds minus its target is the index's move, and a least-squares regression of that move on the stocks' moves returns the weights. This is public knowledge from the competition (Pims, "Weights of the Synthetic Index", Section 21). The code is not copied from that source. On days 0–239 the regression has an R² of 1.0000 and no negative estimate. One stock, number 102, has no row on these days that the regression can use. So 199 stocks get a weight, and stock 102 is left out of the weighted averages. The largest weight is 0.0406 against 0.0050 for an equal weight, and the ten largest stocks have 30.2% of the index. A check on days the estimate has not seen: with the right weights the index-weighted average of the targets at a snapshot is zero. On days 240–439 its mean absolute size is 0.0491 basis points, against 0.8780 for the plain average. So the weighted average as a whole fits. The single weights are estimates, and some of them are not close (Section 19).

![The estimated index weights, largest first](figures/05_index_weights.png)

*The 199 estimated index weights, sorted from the largest. They come from a least-squares regression on days 0–239.*

**Five groups, one at a time.** Each group was added alone to the 42 features of version 1, with version 1's settings, and judged against the 42 features alone.

| Group | Features added | Walk-forward MAE | Gain | Folds lower | Days lower | Passed |
|---|---|---|---|---|---|---|
| The 42 features alone | | 6.1266 | | | | |
| Price gaps | 4 | 6.1248 | 0.0018 | 5 of 5 | 65.0% | Yes |
| The day so far | 11 | 6.1225 | 0.0042 | 5 of 5 | 64.5% | Yes |
| The cross-section | 13 | 6.1282 | −0.0016 | 3 of 5 | 44.5% | No |
| The index | 8 | 6.1263 | 0.0003 | 3 of 5 | 52.5% | No |
| Which stock | 1 | 6.1343 | −0.0077 | 0 of 5 | 29.0% | No |

Two groups passed: price gaps (the far and near prices against the weighted price, the reference price against the mid price, the matched size against the book) and the day so far (each stock's own history within the day beyond 60 seconds). The index weights fit the index's move, and the features built from them still did not pass the rule. A likely reason is that the 42 features already hold the plain average move of the market and each stock's move against it. The stock's number as a category makes the model worse in every fold. A likely reason is that the model learns how each stock behaved on the days it was fit on, and this does not carry over. I did not test either reason.

![The gain of each feature group over the 42 features alone](figures/05_stage2_gains.png)

*The gain in walk-forward error of each feature group, added alone to the 42 features of version 1, and of the two adopted groups together, in basis points. Orange bars passed the rule.*

**The two groups together.** With both groups the model has 57 features and a walk-forward error of 6.1206, a gain of 0.0060 over the 42 features alone. It is lower in all five folds, by 0.0038 to 0.0090, and on 72% of the days. On the mean of the five folds the gain is about the sum of the two single gains. Fold by fold it is not: the two groups together gain 54% of that sum in fold 1 and 164% of it in fold 5. So these runs do not say how much the two groups overlap.

**The groups with the settings of stage 1.** Notebook 05 used version 1's settings. Before the groups are adopted they have to pass the rule with the settings of stage 1 too (notebook 06, Part 2). With a learning rate of 0.02 and both groups the model takes 1,615 trees. Its walk-forward error is 6.1153 against 6.1218 for the model of stage 1, a gain of 0.0065. It is lower in all five folds, by 0.0050 to 0.0093, and on 78% of the days. So the features gain about as much at the lower learning rate as at version 1's (0.0060), and the two stages add up. Against version 1 the model of stage 2 gains 0.0113.

## 14. Stage 3: Five Seeds and Centering (Notebook 06)

Stage 3 tests ways of using the model of stage 2. The tests run in a fixed order, each against the model kept so far, with the number of trees held at 1,615.

| Step | Walk-forward MAE | Gain | Folds lower | Days lower | Passed |
|---|---|---|---|---|---|
| The model of stage 2, one fit | 6.1153 | | | | |
| The average of five seeds | 6.1136 | 0.0016 | 5 of 5 | 77.0% | Yes |
| Centering | 6.1088 | 0.0049 | 5 of 5 | 67.0% | Yes |

![The gain of each test of notebook 06 over the model it was judged against](figures/06_stage3_gains.png)

*The gain in walk-forward error of the three tests of notebook 06, each over the model it was judged against, in basis points. The first bar is the last test of stage 2 (Section 13). All three passed the rule.*

**Five seeds.** Each tree is built from a random 80% of the rows and of the features, so a fit depends on its random seed. The candidate is the average of five fits with seeds 0 to 4. It gains 0.0016, the smallest gain among the adopted changes and the most even one: 0.0015 to 0.0018 in the five folds. That is what I expect from averaging. It adds no information. It reduces the part of the error that comes from the random draw, and that part should be there in every fold. I did not measure the spread between the seeds directly. The cost is run time, five fits where there was one.

**Centering.** Each target is the stock's move minus the index's move, so the index-weighted average of the targets at a snapshot is zero. The predictions are not built to obey this. At a snapshot their index-weighted average has a mean absolute size of 0.2594 basis points, where the predictions themselves have 1.2374. With the right weights that common part can only be an error, and centering subtracts it. The step is public knowledge from the competition (hyd, "1st place solution", Section 21). The code is not copied from that source, and the weights are the ones of Section 13. Centering gains 0.0049 and costs no fit. It is lower in all five folds, by 0.0027 to 0.0089, and on 67% of the days. That is the lowest share of days among the three tests of notebook 06, against the 60% the rule asks for. The two feature groups alone passed with 64.5% and 65.0% (Section 13). The features built from the index weights did not pass the rule (Section 13). The same weights pass here, as a correction after the model.

**The kept model.** After notebook 06 the model has a learning rate of 0.02, 57 features, 1,615 trees, the average of five seeds and centered predictions. I call it the kept model.

| Fold | Zero | Version 1 | Stage 1 | With the groups | Five seeds | Centered |
|---|---|---|---|---|---|---|
| 1 | 5.8804 | 5.7750 | 5.7696 | 5.7646 | 5.7630 | 5.7573 |
| 2 | 6.4262 | 6.2979 | 6.2932 | 6.2879 | 6.2863 | 6.2775 |
| 3 | 6.4222 | 6.2800 | 6.2753 | 6.2661 | 6.2643 | 6.2615 |
| 4 | 6.4755 | 6.3402 | 6.3349 | 6.3289 | 6.3273 | 6.3246 |
| 5 | 6.0799 | 5.9399 | 5.9360 | 5.9289 | 5.9274 | 5.9229 |
| Mean | 6.2568 | 6.1266 | 6.1218 | 6.1153 | 6.1136 | 6.1088 |

Version 1's column is with the 210 trees the five folds chose, so its error in fold 5 is 5.9399, where Section 7.1 has 5.9398 with 202 trees. The kept model's walk-forward error is 6.1088 against 6.1266 for version 1, a gain of 0.0179. It is lower in all five folds, by 0.0156 to 0.0205, and on 179 of the 200 validation days (89.5%). Version 1's gain over predicting zero is 0.1302. The kept model's is 0.1481, about 14% more.

## 15. Stage 3: Refitting Every 10 Days (Notebook 07)

**What is tested.** In the competition new days keep arriving, and the API reveals each day's targets on the next day. So an entry can add the new days to its rows and fit the model again. The first-place write-up reports that retraining during the test period lowered its error (Section 21). For its gradient-boosting model alone it gives 5.4523 on the hidden test data without retraining, 5.4291 with one retraining and 5.4165 with five. I test refitting inside the walk-forward. The 40 days of a fold are cut into four blocks of 10 days. Fitting once uses one model for the whole fold, as in every notebook so far. Refitting fits the model again before the second, third and fourth block, each time on all days before the block. Both sides use the kept settings, features and number of trees, with one seed, as the rules page says.

**Two checks.** Before centering, fitting once has a walk-forward error of 6.1153, the number notebook 06 reported for the same fit. And in the first block of every fold the predictions of the two sides are identical, as they must be, because there they are the same fit. Both sides are then centered, like the kept model. Centering takes the single fit from 6.1153 to 6.1103, a gain of 0.0050. On the average of five seeds it gained 0.0049 (Section 14). So each of the two steps of Section 14 gains about the same whichever comes first.

| Fold | Fit once | Refit every 10 days | Gain |
|---|---|---|---|
| 1 | 5.7590 | 5.7550 | 0.0040 |
| 2 | 6.2791 | 6.2748 | 0.0043 |
| 3 | 6.2630 | 6.2585 | 0.0045 |
| 4 | 6.3262 | 6.3225 | 0.0037 |
| 5 | 5.9241 | 5.9221 | 0.0020 |
| Mean | 6.1103 | 6.1066 | 0.0037 |

**The verdict.** Refitting lowers the walk-forward error by 0.0037 basis points, and it is lower in all five folds. That is about the size of the other steps of version 2. The third condition fails. Refitting is lower on 118 of the 200 validation days, 59%, and the rule asks for 60%, which is 120 days. So refitting does not pass the rule, and it is not adopted.

**A quarter of the days cannot count.** In the first block of a fold the two sides are the same model, so their errors there are equal. These are 50 of the 200 validation days, and a day with equal errors does not count as lower. So refitting had to be lower on at least 120 of the other 150 days, which is 80% of them. It was lower on 118 (79%) and higher on 32. The other changes I tested can differ on every day. Refitting cannot, and I did not think of that when I fixed the rule. I apply the rule as it was written, because a rule that is changed after its result is no longer fixed in advance. So this is a narrow result: refitting lowered the error on these days, and it missed the third condition by two days.

**Does a model get worse as it ages?** The gain from refitting grows as the model that was fit once gets older, which is what I would expect if it does. The table shows the error in each block of 10 days within the fold, over all five folds.

| Block of the fold | Age of the model that is fit once | Fit once | Refit every 10 days | Gain |
|---|---|---|---|---|
| 1 | up to 10 days | 6.3948 | 6.3948 | 0.0000 |
| 2 | 11 to 20 days | 6.0657 | 6.0624 | 0.0033 |
| 3 | 21 to 30 days | 5.9627 | 5.9576 | 0.0051 |
| 4 | 31 to 40 days | 6.0192 | 6.0128 | 0.0065 |

![The gain from refitting every 10 days, by block of the fold](figures/07_refit_by_block.png)

*The gain in mean absolute error from refitting every 10 days, by block of 10 days within the fold, in basis points. In block 1 the two sides are the same model.*

In the average of the five folds the gain grows block after block. Fold by fold it rises at each step in four of the five folds, clearly in folds 2 and 3 (0.0015 to 0.0103 and 0.0030 to 0.0084) and by 0.0011 or less in folds 1 and 5. In fold 4 it stays about the same (0.0047, 0.0053 and 0.0047). The size is small: 0.0065 on an error of about 6.02 is one part in a thousand. The level of the error says nothing about age. It is highest in block 1, where the model is newest, because each block is a different set of days. And a model that is fit again has newer days and also more days, between 2.5% and 12.5% more than the first fit of its fold. I did not separate the two, so these runs do not show that age is the reason.

**The second comparison.** The note of 2026-12-14, 05:18, on the rules page was written after the full runs of notebooks 04 and 05 and before the full run of notebook 06. The note says "after stages 1 and 2 were finished". More exactly, the last test of stage 2 is in notebook 06 with the first two tests of stage 3 (Section 13), so it ran after the note. The note settles what the entry does when refitting and the five-seed average have both passed and five seeds, refit every 10 days, do not fit in my plan of 6.5 hours. Then refitting with one seed has to pass the rule a second time, against the kept model with its five seeds fit once. Refitting did not pass the first time, so this comparison decides nothing. It ran, so I report it. One seed, refit, has a walk-forward error of 6.1066 against 6.1088 for the kept model, a gain of 0.0022. It is lower in all five folds, by 0.0008 to 0.0030, and on 125 of the 200 days (62.5%). So the second comparison passes where the first did not, with the same refit predictions. The reason is again the first block. Against the five-seed model those 50 days are not ties. One seed is lower than five on 13 of them, where refitting has changed nothing yet, and those 13 days carry the count over 120. On the other 150 days it is lower on 112 (75%). So in this notebook the third condition turns on days where refitting does nothing. Without those 50 days both comparisons would be above 60% (118 and 112 of 150 days). With them the first ends two days under 120 and the second five days over. The order fixed in advance uses the first comparison, and I keep to it.

**What the entry does.** The entry of stage 3 is the kept model, fit once: a learning rate of 0.02, 57 features, 1,615 trees, the average of five seeds, centered. From the times measured with the entry of stage 2, five fits on all 481 days are planned at about 1.6 hours and predicting the hidden days with five seeds at no more than 2.3 hours, so the plan is under 4 of the 9 hours Kaggle allows. By my count from the competition's timeline the entry then predicts about 61 new days with one fit, more than the 40 days of any fold. The model may be older than that count says. The competition's data page says the hidden data was gathered after the submission period closed, which the timeline puts on 20 December 2023, and the training file was public in September 2023. So months may lie between day 480 and the first new day. I could not check this. The code for an entry that refits every 10 days was written before notebook 07 ran and rehearsed four times on Kaggle's example days while it ran (runs 13 to 16 of the record of runs). The rehearsals found two errors in that code and one in the rehearsal's own last check, and all three were fixed. With two seeds the entry was planned at 5.79 hours, within my plan of 6.5. It was not used.

## 16. The Final Check on Days 440–480 (Notebook 08)

Every choice of version 2 was made on days 0–439. The kept model is fit on those days and scored once on days 440–480, next to version 1. In this section it is called version 2. Its index weights are estimated from days 0–439 too. No choice follows from this section. The entry of stage 3 was fixed before the notebook ran. These 41 days are not as clean a test as they were for version 1: I decided to build version 2 after seeing version 1's results on them (Section 11).

| Model | Fit on days | MAE, days 440–480 | Below zero |
|---|---|---|---|
| Predicting zero | | 5.9095 | |
| Version 1 as reported | 0–399 | 5.7970 | 1.90% |
| Version 1 | 0–439 | 5.7898 | 2.02% |
| Version 2 | 0–439 | 5.7732 | 2.31% |

**A check on the code.** The second row of the table is version 1 as Section 7 reports it, fit again in this notebook on days 0–399. It scores 5.7970, the same number.

**The comparison the rules fixed.** Version 2 is fit on days 0–439, which is 40 days more than version 1 had. So the rules page asks for version 1 fit on those days next to it, so that the gain from more data is not counted as a gain of version 2. With 40 more days version 1 gains 0.0071 basis points. Against that model version 2 gains 0.0166, which is 0.29% of version 1's error. Version 2 is lower on 40 of the 41 days. The daily gain runs from −0.0046 to 0.0832, and on several days it is close to zero. Without the largest day the gain is 0.0150. I did not compute a standard error for the gain. Each fit of version 1 is one seed, where version 2 is the average of five. All three models are lower than predicting zero on all 41 days.

![The gain of version 2 over version 1 on each of the 41 days](figures/08_gain_by_day.png)

*The mean absolute error of version 1 minus that of version 2, by day, both fit on days 0–439. One bar is below zero.*

**About the same size as on the validation days.** On days 240–439 the walk-forward gain over version 1 was 0.0179, which is also 0.29% of version 1's error there (Section 14). So the gain found on the validation days is there, at about the same size, on days that were used for no choice. The two numbers are not measured in exactly the same way. The walk-forward gain is the one the choices were made on. And there version 1 had 210 trees, the count the walk-forward chose for it, where here it has its 202, which changes its walk-forward error by 0.0001. And here the centering uses index weights estimated from days 0–439, where the walk-forward used days 0–239. Version 2's gain over predicting zero is 0.1362, against 0.1196 for version 1 fit on the same days, about 14% more.

**More data, or newer data.** Of the step from the reported 5.7970 to 5.7732, about 30% comes from the 40 added days and the rest from the changes of version 2. So all the changes of version 2 together gain a little more than twice what 40 more days of data gain. The added days are also the newest days, so I cannot say whether more data or newer data is the reason. Section 15 points the same way. I split the step in one order only: version 2 was not fit on days 0–399. And version 1's number of trees was held at 202.

**Ranking skill.** Both models are fit on days 0–439.

| | Version 1 | Version 2 |
|---|---|---|
| Mean IC | 0.1841 | 0.1920 |
| Snapshots with a positive IC | 98.0% | 98.2% |
| Days with a positive daily mean IC | 41 of 41 | 41 of 41 |
| Mean move in the lowest bucket | −3.10 | −3.23 |
| Mean move in the highest bucket | 2.59 | 2.71 |
| Highest minus lowest | 5.69 | 5.94 |

The moves are in basis points. Version 2 ranks a little better, and no bucket is out of order for either model. Version 1's numbers here are not those of Section 7 (a mean IC of 0.179 and a gap of 5.55), because here it is fit on 40 more days. Centering has no part in the ranking: it subtracts the same number from every prediction of a snapshot, so it cannot change the order of the stocks at a snapshot. So the difference in ranking comes from the other changes taken together: the learning rate with its 1,615 trees, the two feature groups and the five seeds. I did not separate them, and I did not test whether the differences in ranking are larger than chance.

![Mean move by prediction bucket for version 1 and version 2](figures/08_prediction_buckets.png)

*The mean move that followed, for ten buckets of stocks sorted by prediction at each snapshot, days 440–480. Both models are fit on days 0–439.*

**Signal against the spread.**

| Rows, by size of prediction | Version 1: captured move | Half spread | Difference | Version 2: captured move | Half spread | Difference |
|---|---|---|---|---|---|---|
| All | 1.08 | 2.53 | −1.45 | 1.14 | 2.53 | −1.38 |
| Top 50% | 1.82 | 3.17 | −1.34 | 1.93 | 3.18 | −1.25 |
| Top 10% | 3.94 | 5.19 | −1.25 | 4.13 | 5.15 | −1.02 |
| Top 1% | 8.44 | 10.10 | −1.65 | 8.73 | 9.79 | −1.06 |

All numbers are in basis points, and the differences are taken before rounding. Version 2 captures more than version 1 in all four rows, and its captured move is still smaller than half the spread in every row. Except in the first row, the rows are not the same for the two models. Version 2's largest predictions sit on rows with a narrower spread, 9.79 against 10.10 in the top 1%. There about half of the smaller shortfall is the narrower spread and half is the larger captured move. Centering changes the size and the sign of a prediction, so it has a part in this table, and I did not separate it. So version 2 does not change the conclusion of version 1. As in Section 7.3, this is a description and not a trading test, and I expect fills, the cost of getting out and the index side to add to the cost.

## 17. The Kaggle Entries of Version 2

Version 2 has three entries, one per stage. Each was fixed by the walk-forward rule before its Kaggle score was known, and each fits its model on all 481 training days.

| Entry | What it adds | Walk-forward MAE | Kaggle's hidden test data | Below zero, hidden test data | Place among 3,225 |
|---|---|---|---|---|---|
| Predicting zero | | 6.2568 | 5.6036 | | |
| Version 1 | 42 features, learning rate 0.1, 202 trees | 6.1266 | 5.4868 | 2.08% | 1,355 |
| Stage 1 | Learning rate 0.02, 1,674 trees | 6.1218 | 5.4845 | 2.13% | 1,335 |
| Stage 2 | The two feature groups, 1,615 trees | 6.1153 | 5.4794 | 2.22% | 1,260 |
| Stage 3 | The average of five seeds, centering | 6.1088 | 5.4740 | 2.31% | 908 |

Lower is better. The walk-forward error of version 1 is with 210 trees, the count the five folds chose, and its entry has 202. The place is the number of teams on the final leaderboard with a lower score, plus one. The entries are late, so none has a rank.

**The score of version 2 is 5.4740.** The rules page fixed in advance that the headline score is the last entry's. It is 2.31% below the score of predicting zero, where version 1 was 2.08% below.

**The order holds.** Each entry scores lower than the one before it. So on data I could not see, the four models come in the order of their walk-forward errors.

**The gains are smaller than in the walk-forward.**

| Step | Walk-forward gain | Gain on the hidden test data |
|---|---|---|
| Version 1 to stage 1 | 0.0048 | 0.0023 |
| Stage 1 to stage 2 | 0.0065 | 0.0051 |
| Stage 2 to stage 3 | 0.0065 | 0.0054 |
| All three steps | 0.0179 | 0.0128 |

Kaggle prints a score with four decimals, so a gain on the hidden test data is known to about 0.0001. The step of stage 1 gains about half of what it gained in the walk-forward, and the steps of stages 2 and 3 about four fifths. The errors themselves are lower on the hidden test data: predicting zero scores 5.6036 there, against 6.2568 in the walk-forward. So I also compare the gains as a share of version 1's error. The three steps together gain 0.0128 basis points, which is 0.23% of version 1's score. In the walk-forward they gained 0.29% of version 1's error, and on days 440–480 the gain was 0.29% too (Section 16). The step of stage 3 holds two changes, the five seeds and centering. They went into one entry, so the hidden test data cannot separate them.

**One period against the mean of five.** The hidden test data is one period, and the walk-forward gain is the mean of five. Fold by fold the three steps gained 0.0039 to 0.0054, 0.0050 to 0.0093 and 0.0043 to 0.0104 basis points. The gains of stages 2 and 3 on the hidden test data, 0.0051 and 0.0054, lie inside these ranges, in their lower part. The gain of stage 1, 0.0023, is below every fold. So is the gain of the three steps together: 0.0128 against 0.0156 to 0.0205 in the folds, or 0.23% of version 1's error against 0.25% to 0.32%.

**Why they are smaller I cannot say.** I have one score per entry. Several things differ between the hidden test data and a fold, and there I could test none of them. It is a later period. The entries are fit once and then predict about 61 new days, where a model in the walk-forward is at most 40 days old (Section 19). They are fit on all 481 days with the number of trees that the folds chose on 240 to 400 days, and the entry of stage 3 estimates its index weights from all 481 days (Section 19). And the walk-forward gains were measured on the days that chose the changes, so I expect them to be a little optimistic (Section 19). On days 440–480, which chose nothing but which I had seen for version 1, the gain kept about its size (Section 16).

**The place.** 907 teams have a lower score than 5.4740 and 10 have the same score. So the entry would have placed between 908th and 918th, at about the 28% mark, where version 1 stood at about the 42% mark. The entry sits inside a dense part of the leaderboard. A quarter of all teams (812 of 3,225) have a score between 5.4732 and 5.4755, and 311 of them have exactly 5.4737. 588 of the 812 are still ahead of the entry. In such a block a small gain moves many places: the 0.0054 of stage 3 moved the entry 352 places, and a score 0.0003 lower would tie with those 311 teams. So the score says more than the place. The best score on the leaderboard is 5.4030, which is 3.58% below zero's.

**No choice was made from a Kaggle score,** as the rules page says. The candidates of stage 3, their order and the rule were fixed before the first run, and the note of 05:18 on the rules page was written before the first of these entries was submitted. The scores did come back while stage 3 was being tested. The score of stage 1 came back while notebook 06 was running, which holds the last test of stage 2 and the first two tests of stage 3. That run had started before the entry was submitted. The score of stage 2 came back shortly before the full run of notebook 07 started. That run waited for it, because its plan for the entry's run time uses the time Kaggle took to return the score (notebook 07, Part 5). The test itself did not change. Its code is the code of its quick check, apart from the two lines that make a run a quick check and the two run times of the plan, and the quick check ran before the entry of stage 2 was submitted (runs 10 to 12 of the record of runs).

**Not as clean as for version 1.** I had seen version 1's Kaggle score before I built version 2 (Section 11), so these scores are not as clean a test as version 1's score was. And centering, one of the adopted changes, comes from a solution that had already been scored on this data (Section 14).

## 18. Conclusion of Version 2

**How much lower does the error get when the settings, the features and the way the predictions are combined are chosen with care? A little, and steadily. The answer of version 1 does not change.**

- **The walk-forward error falls from 6.1266 to 6.1088.** That is 0.0179 basis points, 0.29% of version 1's error. The kept model differs from version 1 in four steps: a learning rate of 0.02 in place of 0.1 (0.0048), two groups of new features (0.0065), the average of five seeds (0.0016) and centering with the estimated index weights (0.0049).
- **Most candidates did not pass.** The rules page lists 24 candidates: 14 single changes of a setting, 2 learning rates, 5 feature groups and 3 ways of combining predictions. Six of them passed the rule: both learning rates, two feature groups, the five seeds and centering. None of the 14 single changes of a setting passed, and three of the five feature groups did not. Refitting every 10 days lowered the error in all five folds and missed the third condition of the rule by two days (Section 15).
- **The gain is there on days used for no choice.** On days 440–480 version 2 scores 5.7732 against 5.7898 for version 1 fit on the same days. That is again 0.29% lower, and version 2 is lower on 40 of the 41 days. I had seen version 1's results on these days before I built version 2 (Section 11).
- **Kaggle's hidden test data give the same order, with smaller gains.** The three entries score 5.4845, 5.4794 and 5.4740 against 5.4868 for version 1, each lower than the one before. The last is 2.31% below predicting zero, where version 1 was 2.08% below. Its gain over version 1 is 0.0128 basis points, 0.23% of version 1's score, against 0.29% in the walk-forward and on days 440–480. One score per entry cannot say why (Section 17). I had seen version 1's Kaggle score before I built version 2 (Section 11).
- **The trading answer is the same.** Version 2 ranks a little better (a mean IC of 0.192 against 0.184) and captures a little more, and the captured move is still below half the spread in every row of the spread table (Section 16).

## 19. Limitations of Version 2

- **The choices were made on the days that score them.** Every candidate was judged on days 240–439, and I kept the ones that passed the rule there. So the walk-forward error of the kept model is a little optimistic. The comparisons between candidates are fair, because all were judged alike.
- **Days 440–480 and Kaggle's score had been seen.** No choice of version 2 used them. But before I wrote the rules of version 2 I had seen version 1's results on these days: its score, its ranking checks, its spread table and its test of the feature groups (Section 7), and its Kaggle score. In that test the changes within the day mattered most, and the adopted group "the day so far" extends them. I cannot rule out that this shaped the list of candidates. And centering comes from the first-place write-up, a solution that had already been scored on the hidden test data (Section 14), so that data is not a clean test of this step.
- **The gains are small.** The four steps of the kept model gain between 0.0016 and 0.0065 basis points each and 0.0179 together, which is 0.29% of version 1's error. Each step is steady across the folds and the days, which is what the rule asks for. None is large.
- **The final check is one period, scored once.** It is 41 consecutive days. Version 2 is lower than version 1 on 40 of them, by 0.0166 basis points on the mean, and its largest daily gain is five times that (0.0832). I did not test whether the differences in ranking between the two models are larger than chance. Each fit of version 1 there is one seed, and I did not measure how much its error varies with the seed. The index weights of the final check are estimated from days 0–439, where the walk-forward used days 0–239.
- **On the hidden test data the model is older than anything I tested.** The entry is fit once and then predicts about 61 new days, by my count from the competition's timeline. In the walk-forward validation a model is at most 40 days old, and the gain from refitting grew with the model's age (Section 15). Months may also lie between day 480 and the first new day (Section 15). The walk-forward has no such gap. The gains on the hidden test data are smaller than in the walk-forward (Section 17), and I cannot say whether the model's age is a reason.
- **One seed per candidate in stages 1 and 2.** I did not measure how much the error of a single fit varies with its seed. So I cannot say how much of a small difference between two single fits comes from the seed. The 14 single changes of a setting lie between −0.0024 and +0.0005.
- **Settings were changed one at a time,** and the learning rate stops at 0.02, where the second step gained about as much as the first.
- **The number of trees is chosen on the same folds that give the score.** For the kept model it was chosen with one seed and before centering, and then held at 1,615.
- **The content of each feature group was fixed in advance.** I did not select features inside a group.
- **The index weights are estimates, and some are not close.** The regression reproduces the index's move (R² 1.0000). That does not make every single weight right. The public thread posts the weights as seven round values from 0.001 to 0.04 (Section 21). Against that list, half of my 199 estimates are within 2.9% of the posted weight, 22 differ by more than 10% and 6 by more than 20%. If my weights are first scaled to the posted total of the same 199 stocks, the counts are 23 and 8. The largest gap in absolute size is stock 135, with 0.0023 against 0.004. In percent it is stock 30, with 0.0015 against 0.001. Stock 102 has no row on days 0–239 that the regression can use, so it has no weight in notebooks 05 to 07, and its posted weight is 0.006. For the walk-forward I estimated the weights from days 0–239 only, and I set the move of a stock that is missing at a snapshot to zero. I did not change this after the comparison. Centering uses these weights, so its gain may be smaller than better weights would give. A cleaner estimate is future work. The final check estimates the weights from days 0–439. The entry of stage 3 estimates them from all 481 days, and there all 200 stocks get a weight.
- **Lags count rows, not seconds.** A change over 60 seconds is the change over 6 rows of the same stock and day. The two are the same when a stock has all 55 snapshots of a day. The second short script of Section 20 counted this on the training file: all 95,236 stock-days have 55 rows from 0 to 540 seconds. The exception is the four stock-days of Section 10, where the rows without a target are dropped before the features are built. Whether the hidden test data has gaps I do not know.
- **A missing value inside a window counts as zero.** The volatility over the last 6 or 12 snapshots sets a missing 10-second move to zero. By the same count the weighted price is missing on the four stock-days of Section 10 and nowhere else: 220 rows, of which 132 have a target and stay in the data. So this touches those 132 rows. The two averages over the last minute skip a missing value in the same way, and I did not count the windows this touches.
- **One market feature of version 1 can be missing for a whole snapshot.** It is the average over the stocks of the imbalance divided by the matched size. If one stock had a matched size of zero with an imbalance, the average would be missing for every stock at that snapshot. I did not check whether the data has such a row.
- **The rule's third condition did not fit the refitting test.** The condition counts the days on which a change is lower, out of all 200. In the refitting test the two sides are the same model on 50 of those days. So the condition asked refitting for 80% of the days that could differ, where it asks every other change for 60%. Refitting was lower on 79% of them and did not pass (Section 15). I did not see this when I fixed the rule, and I did not change the rule after the result. So refitting is not in the model, although it lowered the error in all five folds. What it would do on Kaggle's hidden test data I do not know. The first-place write-up reports a much larger gain there than my walk-forward shows (Section 15). A later rule should count only the days on which the change can act, here the days after the first refit. That is for future work, not for version 2.
- **Refitting was tested at one interval and with one seed.** I did not try other intervals, and I did not test five seeds refit together.
- **Model family.** The model stays gradient-boosted trees. The first-place solution blends gradient-boosted trees with two neural networks (Section 21).
- **A late entry.** The scores are real and checked by Kaggle, but they were made after the competition closed and have no rank.

## 20. Record of Runs

### Version 1

Everything ran on Kaggle on the evening of 2026-12-08 (Pacific time), except version 4 of the entry, which ran a day later. This section lists the runs that looked at days 440–480 and the entries I submitted.

**A first look at the file.** Before the notebooks existed, a short script printed a description of the file, including the mean absolute target of each of the three day ranges. The split was already fixed. So the score of predicting zero on days 440–480 was known before any model was fit.

**Quick checks.** Before each full run the same two notebooks ran on 20 of the 200 stocks with at most 40 trees, to catch coding errors. A quick check executes every cell, so it also scores days 440–480 on that part of the data. Nothing was edited between a quick check and the full run that followed it. What changed between the two full runs is in the table below.

**Two full runs of the research notebooks.**

| Run | What changed | Trees | MAE, days 440–480 |
|---|---|---|---|
| 1 | First full run | 202 | 5.7970 |
| 2 | Figure titles and bar charts corrected, printed lines added, two settings added that make the fit repeatable (`deterministic`, `force_row_wise`) | 202 | 5.7970 |

Every number that the first run saved came out the same in the second run, to the last digit. The notebooks in the repository are the second run.

**The Kaggle entries.** Before the model's entry I submitted one that predicts zero for every row, to confirm that late entries are scored. It gives the 5.6036 of Section 8. The model's entry has four versions. The code that builds the features is the same in all four, and the fit differs only by the two settings added in the entry's second version. The entry notebook also had one quick check with 20 trees on Kaggle's example data, which I did not submit.

| Version of the entry | What changed | Score |
|---|---|---|
| 1 | Built after run 1 | 5.4868 |
| 2 | The two settings that make the fit repeatable | 5.4868 |
| 3 | Text only: two text cells and one docstring sentence reworded | 5.4868 |
| 4 | No change to the file. The notebook was made public | 5.4868 |

`notebooks/03_kaggle_entry.ipynb` is the file submitted as versions 3 and 4.

**Text edits after the runs.** After a fact-check of the write-up I reworded sentences in the text cells of the notebooks and one docstring sentence each in `src/evaluation.py`, `src/features.py` and `tools/build_entry.py`. No statement of code and no output changed. After the runs of version 2 I changed the voice of the text from "we" to "I", and reworded a few sentences with it, in this write-up, the README, the text cells of the notebooks, one comment line in notebook 07 and five sentences in `tools/`. Again no statement of code and no output changed. The rules page was not edited and still says "we", and the entry notebooks on Kaggle keep the text they ran with. A second short script counted where the rows without a target are (Section 10).

### Version 2

Every run of version 2 is listed in [`version2_runs.md`](version2_runs.md), in the order in which the runs started, including quick checks, rehearsals and failed runs. What each entry used is in `version2_entries.json`, and the numbers the notebooks saved are in `results/`.

## 21. References

- Optiver - Trading at the Close. Kaggle competition, 2023–2024. https://www.kaggle.com/competitions/optiver-trading-at-the-close
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q. and Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems* 30.
- Pims (2023). Weights of the Synthetic Index. Discussion in the Kaggle competition Optiver - Trading at the Close, 24 September 2023. https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/442851
- hyd (2024). 1st place solution. Discussion in the same competition, 29 March 2024. https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/487446
- The competition's pages Code Requirements, Timeline and Data, read on 2026-12-14.
