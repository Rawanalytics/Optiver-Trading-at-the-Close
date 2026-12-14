# Version 2: Record of Runs

Every run of version 2 on the competition's data, in the order in which the runs started, including quick checks and failed runs. A row is written when its run has ended, so a long run can appear in the file after a shorter one that started later. The rules are in `version2_rules.md`. The runs are on Kaggle's machines. Times are Pacific time.

- **A quick check** runs a notebook on 20 of the 200 stocks with a limit of 40 trees. It finds coding errors in minutes. Its numbers mean nothing and are not reported.
- **A full run** uses all 200 stocks.
- **An entry run** is the entry notebook on Kaggle. It first runs on the three example days of the competition's API. When the entry is submitted, Kaggle runs it again on the hidden test data, and only the score comes back.
- **Code tests on made-up data** are not listed, because they do not touch the competition's data.

| Run | Started | Notebook | Kind | Outcome |
|---|---|---|---|---|
| 1 | 2026-12-14 01:14 | 04 Walk-Forward Validation and Settings | Quick check | Ran through in 9.3 min. |
| 2 | 2026-12-14 01:14 | 05 Feature Groups | Quick check | Ran through in 3.3 min. |
| 3 | 2026-12-14 01:25 | 04 Walk-Forward Validation and Settings | Full run | 216.6 min. None of the 14 single changes of a setting passed the rule. A learning rate of 0.05 passed, and 0.02 passed against it. Kept: learning rate 0.02 with 1,674 trees, walk-forward error 6.1218 against 6.1266 for version 1's settings. |
| 4 | 2026-12-14 01:25 | 05 Feature Groups | Full run | 77.2 min. Two of the five groups passed the rule with version 1's settings: price gaps and the day so far. Together they passed too: walk-forward error 6.1206 against 6.1266 for the 42 features alone. |
| 5 | 2026-12-14 05:04 | 06 Settings and Features Together, Seeds and Centering | Quick check | Ran through in 11.6 min. The limit was 200 trees, because the learning rate is 0.02. |
| 6 | 2026-12-14 05:04 | 09 Kaggle Entry, Version 2 (stage 1) | Entry run, example days | Ran through in 17.7 min. The features and one fit of 1,674 trees on all 481 days took 16.8 min. On day 480 the features built one snapshot at a time equal the training features (largest difference 0). |
| 7 | 2026-12-14 05:18 | 06 Settings and Features Together, Seeds and Centering | Full run | 421.9 min. The two kept groups passed the rule with the settings of stage 1: walk-forward error 6.1153 with 1,615 trees, against 6.1218 for stage 1. The average of five seeds passed: 6.1136. Centering passed: 6.1088, against 6.1266 for version 1. Kept: learning rate 0.02, 57 features, 1,615 trees, the average of five seeds, centered. |
| 8 | 2026-12-14 05:23 | 09 Kaggle Entry, Version 2 (stage 1) | Entry run, submitted | Kaggle's score on the hidden test data: 5.4845, against 5.4868 for version 1 and 5.6036 for predicting zero. The score came back about 30 minutes after the entry was submitted. |
| 9 | 2026-12-14 12:23 | 09 Kaggle Entry, Version 2 (stage 2) | Entry run, example days | Ran through in 21.1 min. The 57 features and one fit of 1,615 trees on all 481 days took 19.7 min. On day 480 the features built one snapshot at a time equal the training features (largest difference 0). |
| 10 | 2026-12-14 12:27 | 07 Refitting Every 10 Days | Quick check | Ran through in 2.3 min, with 40 trees. The two run times in the plan table of Part 5 were placeholders (18.6 and 13.0 minutes), because the entry of stage 2 was still in its example run. |
| 11 | 2026-12-14 13:04 | 09 Kaggle Entry, Version 2 (stage 2) | Entry run, submitted | Kaggle's score on the hidden test data: 5.4794, against 5.4845 for the entry of stage 1, 5.4868 for version 1 and 5.6036 for predicting zero. The score came back about 47 minutes after the entry was submitted. |
