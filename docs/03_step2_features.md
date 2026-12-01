# 03 — `step2_features.py`

## What this file does

It turns the 18 answers into the 43 numbers the models learn from. Every model uses the
same preprocessing, so the comparison is fair.

## Function by function

- **`add_interest_scores(X)`** adds 3 combined scores to each student:
  - `build_vs_protect` = average of q7 and q12 (building software) minus q4 (cybersecurity).
    High = likes building, low = likes protecting. It separates Software from Cybersecurity.
  - `data_score` = average of q3 and q11 (data and patterns). Points to Data Science / AI.
  - `infra_score` = average of q5, q6 and q13 (networks, servers, systems). Points to Networking.

  Example: q7 = 5, q12 = 3, q4 = 5 gives build_vs_protect = (5 + 3) ÷ 2 − 5 = **−1**.
- **`build_preprocessor(feature_set)`** builds the pipeline with three parts:
  1. the scores above are added;
  2. the 14 ratings and 3 scores are **standardized** (rescaled to average 0 and similar spread);
  3. the 4 scenario questions become **one-hot** columns: one 0/1 column per possible answer (26).

  14 + 3 + 26 = **43 features**. `feature_set` lets the ablation use fewer groups:
  `"ratings"` (14), `"ratings+scores"` (17), `"ratings+scenarios"` (40), `"all"` (43).
