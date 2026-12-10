# Trading at the Close: Can Order-Book Data Predict the Next 60 Seconds?

## Summary

In this project we ask whether the state of the closing auction and of the order book can predict how a Nasdaq stock moves over the next 60 seconds, relative to the market, in the last 10 minutes of the trading day. The data and the score come from a Kaggle competition, Optiver - Trading at the Close. We fixed the split and the model's settings before we fit anything, chose one thing (the number of trees) on a block of days set aside for it, and then scored the model on 41 later days that no choice had touched.

On those 41 days a gradient boosting model on 42 features has a mean absolute error of 5.7970 basis points. Predicting zero, which says that every stock moves with the index, has 5.9095. So the model's error is 1.90% lower, and it is lower on every one of the 41 days. Kaggle's hidden test data, which we never see, give the same answer: 5.4868 against 5.6036 for predicting zero, 2.08% lower.

The model also has ranking skill at almost every moment. Across the stocks at one snapshot, the rank correlation between its prediction and the move that followed averages 0.18, and its daily average is positive on all 41 days. The tenth of the stocks with the highest predictions moved 5.55 basis points more over the next minute than the tenth with the lowest.

The signal is there, and it is small. The move the model captures is 1.02 basis points on average, and half the bid-ask spread is 2.53. Even for the top 1% of predictions it is 8.27 against 10.22. So on this evidence the signal does not pay for a trade made only to capture it. It could still help someone who is trading anyway, and we do not test that here.

## 1. The Question

**Research question.** In the last 10 minutes of the trading day, can the state of the closing auction and of the order book predict how a Nasdaq stock will move over the next 60 seconds relative to the market, and is the predicted move large enough to pay for crossing the bid-ask spread?

Every trading day on Nasdaq ends with a closing auction, which sets the official closing price. In the last 10 minutes the exchange publishes how the auction is building: how much is already matched, how much is left unmatched and on which side. A market maker has to combine that with the regular order book to price each stock into the close. The competition asks for this, one prediction per stock every 10 seconds.

The competition ended in March 2024, so our entry is a late one and has no official rank. We use the competition as a research problem with an outside judge. Kaggle scores the entry on data that we never see, and we did not tune toward that score.

## 2. Data

The training file has 5,237,980 rows and 17 columns: 200 stocks, 481 trading days and 55 snapshots a day, one every 10 seconds from 0 to 540 seconds into the last 10 minutes. Not every stock is in the file on every day. Stocks and days are numbered and not named. The file is not in the repository. It belongs to the competition and can be downloaded from Kaggle after accepting its rules.

| Columns | What they describe |
|---|---|
| `matched_size`, `imbalance_size`, `imbalance_buy_sell_flag` | The closing auction: the amount that can already be matched at the reference price, the amount left unmatched, and its side |
| `reference_price`, `far_price`, `near_price` | The auction's prices: the price the matching is quoted at, the price at which the auction orders alone would cross, and the same price when the orders in the regular book are counted too |
| `bid_price`, `ask_price`, `bid_size`, `ask_size`, `wap` | The regular order book: the best bid and ask, their sizes, and the weighted average price |
| `target` | What is predicted (Section 3) |

Prices are scaled so that each stock's weighted price is 1 at the start of the window. This means a price difference times 10,000 is a move in basis points (one basis point is 0.01%). Sizes are in dollars. 88 rows have no target and we drop them. The far and near prices are published only in the last five minutes, so they are missing in the first half of the window.

## 3. What Is Predicted and How It Is Scored

The target is the move of the stock's weighted price over the next 60 seconds minus the move of an index over the same 60 seconds, in basis points. The index is a weighted index of Nasdaq stocks built by the competition's host. The weighted price (`wap`) is the average of the best bid and the best ask, each weighted by the size on the other side, so it sits closer to the side with less size.

The score is the mean absolute error (MAE) over all rows, in basis points, and lower is better. Predicting zero for every row is the benchmark. It says that every stock will move with the index, and it scores the mean absolute target.

## 4. Rules Fixed in Advance

This project has no formal protocol. It has three rules, which we fixed before any model was fit.

1. **The split is by trading day and is never shuffled.** Rows of the same day are not independent.

| Days | Rows | Used for |
|---|---|---|
| 0–399 | 4,346,980 | Fitting the models |
| 400–439 | 440,000 | Choosing the number of trees and comparing models |
| 440–480 | 451,000 | One final check, after every choice is made |
| Kaggle's hidden test data (after day 480) | not seen | The final exam, scored by Kaggle |

Rows as in the file. 87 rows of days 0–399 and 1 row of days 400–439 have no target and are dropped.

2. **The boosting settings are fixed before the fits and are not tuned.** The one thing we choose is the number of trees, on days 400–439. For the second run we added two settings that only make the fit repeatable, and no number changed (Section 11).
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
| Changes within the day | 17 | Moves of the weighted price, the reference price, the imbalance and the tilt of the book over the last 10, 30 and 60 seconds, the growth of the matched size over the last 10 seconds, the average move of all stocks (our stand-in for the index), and the stock's move relative to that average |

We compare three forecasts.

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

Over the 2,255 snapshots of days 440–480 the mean IC is 0.179, and it is positive at 97.4% of them. Snapshots of the same day are not independent, so we also take one mean IC per day. It is positive on all 41 days, with a standard deviation of 0.019 across days. This gives a t-score of about 60 if we treat the 41 days as independent. By time in the auction the mean IC is lowest at 330 seconds (0.11) and highest at the last snapshot (0.40).

We also sort the stocks at each snapshot into ten buckets by prediction. The mean move that followed rises from −3.02 basis points in the lowest bucket to 2.53 in the highest, and no bucket is out of order. The gap between the two is 5.55 basis points over 60 seconds.

![Mean move by prediction bucket, and mean IC by time in the auction](figures/02_alpha_checks.png)

*Top: the mean move that followed, for ten buckets of stocks sorted by prediction at each snapshot. Bottom: the mean IC at each snapshot time. Days 440–480.*

### 7.3 Signal Against the Spread

A trade that buys at the ask or sells at the bid pays about half the spread to get in. We take the rows with the largest predictions in absolute size and compare the average move in the predicted direction with the average half spread on those rows.

| Rows, by size of prediction | Captured move | Half spread | Difference |
|---|---|---|---|
| All | 1.02 | 2.53 | −1.50 |
| Top 50% | 1.76 | 3.16 | −1.40 |
| Top 10% | 3.83 | 5.23 | −1.40 |
| Top 1% | 8.27 | 10.22 | −1.95 |

All numbers are in basis points, and the differences are taken before rounding. The captured move is smaller than half the spread in every row. The larger predictions come with wider spreads, so the shortfall does not close. This is a description and not a trading test. It has no model of fills, no cost of getting out and no cost of trading the index side, and we expect each of these to add to the cost.

### 7.4 Which Information Matters

We look at this in two ways. The model's own gain adds up, for each feature, how much the splits made on it improved the fit on days 0–399, as LightGBM measures it. In the direct test we fit the model again without one group at a time, with the same settings and the same number of trees (202).

| Group | Share of the model's gain | Rise in MAE without the group |
|---|---|---|
| Order book | 31.6% | 0.0039 |
| Auction imbalance | 24.0% | 0.0112 |
| Changes within the day | 23.2% | 0.0196 |
| Raw columns | 21.1% | not tested |

The model's whole gain over zero is 0.1125, so the largest loss is about a sixth of it. None of the three groups we removed carries the signal by itself. The two views disagree about the order book: it has the largest share of the gain and the smallest loss when we remove it. A likely reason is that the raw sizes and prices stay in the model, and the trees can rebuild most of the order book features from them. We ran each fit with one seed, and we did not test whether these differences are larger than the variation between seeds.

## 8. Kaggle's Hidden Test Data (Notebook 03)

The entry fits the same model on all 481 days, with the settings and the number of trees (202) of notebook 02, and predicts through the competition's API. The API hands over one snapshot at a time and accepts the next one only after the predictions for the current one are in. Before predicting, the notebook replays day 480 one snapshot at a time and compares the features with the ones built for the whole file. The largest difference is zero.

| Entry | Score on the hidden test data |
|---|---|
| Predicting zero | 5.6036 |
| Gradient boosting (the entry) | 5.4868 |

Lower is better. The entry's error is 2.08% below zero's, against 1.90% on days 440–480. So the gain we measured did not shrink on data we could not see. The scored notebook is public on Kaggle, with its output: https://www.kaggle.com/code/rawibaransy/optiver-close-entry

The competition ended in March 2024, so the entry has no rank. For scale, the final leaderboard lists 3,225 teams with a score. The best score is 5.4030 and the median is 5.4955. 397 teams have exactly the score of predicting zero. 1,354 teams have a lower score than 5.4868 and one has the same score, so the entry would have placed 1,355th or 1,356th, at about the 42% mark. We fixed the model's settings in advance and did not tune them toward the leaderboard.

## 9. Conclusion

**Can order-book data predict the next 60 seconds of the close? Yes, by a small and steady margin, and on average not by enough to pay half the spread.**

- **The signal is there.** The boosted model's error is 1.90% below zero's on 41 days that no choice had touched and 2.08% below on Kaggle's hidden test data. It is lower on every one of the 41 days.
- **The model has ranking skill.** The mean IC is 0.18, its daily average is positive on all 41 days, and the mean move rises from the lowest prediction bucket to the highest without a step out of order.
- **On average the signal is smaller than half the spread.** The captured move is below half the spread for all rows and for the top 50%, 10% and 1% of predictions. On this evidence the signal does not pay for a trade made only to capture it. It could still help someone who is trading anyway, for example in choosing when to trade or which way to lean a quote. We do not test that here.
- **None of the three feature groups we removed carries the signal by itself.** Removing any one of them costs at most about a sixth of the gain.

## 10. Limitations

- **One period.** The final check is 41 consecutive days. Kaggle's hidden test data are a second check on later days, but we see only one score per entry from them.
- **The model is not tuned.** We fixed its settings in advance and chose only the number of trees. A lower learning rate, more features or several models averaged would probably score better. The best score on the leaderboard is 5.4030.
- **The spread comparison is a description.** It has no fills, no cost of getting out and no index side. Also the weighted price is not a price anyone trades at, so a move in it is not the same as a move in the bid or the ask.
- **The feature tests rest on one seed.** We did not test whether the differences between feature groups are larger than the variation between seeds, and we did not test the raw columns as a group.
- **Rows without a target are dropped before the features are built.** A separate count on the training file shows that the 88 rows lie on four stock-days whose prices are missing in every row, all before day 440. Dropping them first can change two things, and only where a dropped row has sizes at the best bid and ask. The changes of the book's tilt on later rows of that stock-day can be missing where they would have had a value. And the rank of the book's tilt at that snapshot is taken over one stock fewer. In notebook 01, where no row is dropped, the tilt is missing in about 87 rows of days 0–399, and 87 rows of those days have no target. So we expect that most of the dropped rows have no sizes and change nothing. We did not count the exceptions.
- **The index is treated as unknown.** The target is a move relative to an index whose weights are not given. We use the average move of the stocks in its place.
- **The model does not learn during the test.** The API reveals the previous day's targets each day, and the entry does not use them.
- **A late entry.** The score is real and checked by Kaggle, but it was made after the competition closed and has no rank.

## 11. Record of Runs

Everything ran on Kaggle on the evening of 2026-12-08 (Pacific time), except version 4 of the entry, which ran a day later. This section lists the runs that looked at days 440–480 and the entries we submitted.

**A first look at the file.** Before the notebooks existed, a short script printed a description of the file, including the mean absolute target of each of the three day ranges. The split was already fixed. So the score of predicting zero on days 440–480 was known before any model was fit.

**Quick checks.** Before each full run the same two notebooks ran on 20 of the 200 stocks with at most 40 trees, to catch coding errors. A quick check executes every cell, so it also scores days 440–480 on that part of the data. Nothing was edited between a quick check and the full run that followed it. What changed between the two full runs is in the table below.

**Two full runs of the research notebooks.**

| Run | What changed | Trees | MAE, days 440–480 |
|---|---|---|---|
| 1 | First full run | 202 | 5.7970 |
| 2 | Figure titles and bar charts corrected, printed lines added, two settings added that make the fit repeatable (`deterministic`, `force_row_wise`) | 202 | 5.7970 |

Every number that the first run saved came out the same in the second run, to the last digit. The notebooks in the repository are the second run.

**The Kaggle entries.** Before the model's entry we submitted one that predicts zero for every row, to confirm that late entries are scored. It gives the 5.6036 of Section 8. The model's entry has four versions. The code that builds the features is the same in all four, and the fit differs only by the two settings added in version 2. The entry notebook also had one quick check with 20 trees on Kaggle's example data, which we did not submit.

| Version | What changed | Score |
|---|---|---|
| 1 | Built after run 1 | 5.4868 |
| 2 | The two settings that make the fit repeatable | 5.4868 |
| 3 | Text only: two text cells and one docstring sentence reworded | 5.4868 |
| 4 | No change to the file. The notebook was made public | 5.4868 |

`notebooks/03_kaggle_entry.ipynb` is the file submitted as versions 3 and 4.

**Text edits after the runs.** After a fact-check of the write-up we reworded sentences in the text cells of the notebooks and one docstring sentence each in `src/evaluation.py`, `src/features.py` and `tools/build_entry.py`. No statement of code and no output changed. A second short script counted where the rows without a target are (Section 10).

## 12. References

- Optiver - Trading at the Close. Kaggle competition, 2023–2024. https://www.kaggle.com/competitions/optiver-trading-at-the-close
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q. and Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems* 30.
