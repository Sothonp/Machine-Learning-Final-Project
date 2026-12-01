# 05 — `step5_train.py`

Run: `python -m pipeline.step5_train`

## What this file does

It runs steps 1 to 4, compares all models fairly, picks the winner, and saves everything the
later steps and the app need.

## Function by function

- **`cross_validate_models(models, X_train, y_train)`** scores each model with 5-fold cross-validation
  on the 205 practice students. For every model it reports the average and the spread (standard
  deviation) of accuracy, macro F1 and top-2 accuracy.
- **`select_best_model(cv_table)`** picks the winner:
  1. ignore the baseline;
  2. find the model with the highest average macro F1;
  3. any model within one standard deviation of it counts as **tied**;
  4. among the tied models choose the simplest: Logistic Regression < KNN < Random Forest.
- **`main()`** runs everything and saves: `results/cv_results.csv`, `results/tuned_params.json`,
  `models/winner_train_only.joblib` (for the final exam), `models/best_model.joblib` (refit on all
  257 students, used by the app), `models/shap_background.joblib` and `models/model_info.json`.

## The real run

| Model | Accuracy | Macro F1 | Top-2 |
|---|---|---|---|
| Baseline | 0.322 | 0.122 | 0.620 |
| Logistic Regression | 0.907 | 0.910 ± 0.028 | 0.966 |
| KNN | 0.907 | 0.912 ± 0.038 | 0.966 |
| Random Forest | 0.902 | 0.905 ± 0.034 | 0.951 |

KNN has the highest average (0.912, spread 0.038), so any model above 0.874 is tied. All three are, so the
simplest, **Logistic Regression**, wins.

One thing to know about this table: **the baseline's top-2 (0.620) means "always suggest the two most common
tracks"** (Data Science / AI and Networking).
