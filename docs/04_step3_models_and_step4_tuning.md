# 04 — `step3_models.py` and `step4_tuning.py`

## What these files do

Step 3 creates the models. Step 4 finds each model's best settings.

## The models in plain words

- **Baseline** always answers the most common track. It is the floor: a real model must beat it.
- **Logistic Regression** gives each answer a weight toward each track and adds them up.
- **KNN** (K nearest neighbors) finds the K most similar students and lets them vote.
- **Random Forest** is many yes/no decision trees that vote.

Logistic Regression and Random Forest use `class_weight="balanced"` so the small Cybersecurity
group is not ignored. KNN has no such option.

## Function by function

- **`build_candidates(feature_set="all")`** (step 3) returns the baseline and the 3 untuned
  models, each wrapped in a pipeline with the step-2 preprocessing.
- **`tune_candidates(candidates, X_train, y_train)`** (step 4) does the tuning. For each model it
  tries every combination of its settings ("grid search"), scores each with 5-fold cross-
  validation on the 205 practice students, and keeps the combination with the best macro F1.

## What was tuned and what won (real run)

| Model | Settings tried | Best found |
|---|---|---|
| Logistic Regression | C: 0.01, 0.1, 1, 10 | C = 0.1 |
| KNN | neighbors 3, 5, 7, 9, 11, 15 × weights uniform/distance | 5 neighbors, uniform |
| Random Forest | trees 100/300 × depth none/5/10 × min leaf 1/2/4 | 100 trees, no depth limit, leaf 1 |
