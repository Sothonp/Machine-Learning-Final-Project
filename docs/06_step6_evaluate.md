# 06 — `step6_evaluate.py`

Run: `python -m pipeline.step6_evaluate` (after step 5)

## What this file does

It is the final exam: the winner (trained on the 205 practice students) predicts the 52 hidden students. It
also runs the ablation experiments.

## Function by function

- **`evaluate_on_test(model, X_test, y_test, baseline_model=None)`** returns the exam results: accuracy,
  macro F1, top-2 accuracy, a 95% interval for accuracy, precision and recall for each track, and the
  confusion matrix. The interval comes from the **bootstrap**: re-draw the 52 students with replacement
  1000 times and see how far accuracy moves.
- **`run_ablation(X_train, y_train, best_params)`** removes groups of questions to see what each adds,
  for 3 models × 4 feature sets, using 5-fold cross-validation on the practice students.

## Results (real data, 52 test students)

| | Accuracy | Macro F1 | Top-2 |
|---|---|---|---|
| Logistic Regression | **86.5%** (95% interval 76.9%–96.2%) | **85.2%** | **90.4%** |
| Baseline | 32.7% | 12.3% | 61.5% |

| Track | Precision | Recall | Students |
|---|---|---|---|
| Cybersecurity | 0.67 | 0.86 | 7 |
| Data Science / AI | 1.00 | 0.82 | 17 |
| Networking | 0.86 | 0.80 | 15 |
| Software Development | 0.87 | 1.00 | 13 |

Mistakes: 1 Cybersecurity student → Software; 1 Data → Cybersecurity, 2 Data → Networking; 2 Networking →
Cybersecurity, 1 Networking → Software. Software was never missed.

**Ablation (macro F1, 5-fold CV):** Logistic Regression: ratings 0.847, + scores 0.841, + scenarios 0.910,
all 0.910. KNN: 0.807, 0.832, 0.902, 0.912. Random Forest: 0.823, 0.824, 0.900, 0.905.
