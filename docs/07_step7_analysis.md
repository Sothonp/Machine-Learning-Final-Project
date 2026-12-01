# 07 — `step7_analysis.py`

Run: `python -m pipeline.step7_analysis` (after steps 5 and 6)

## What this file does

It shows **which questions separate the four tracks** and draws the seven figures for the report.

## Function by function

- **`analyze_feature_signal(X_train, y_train)`** returns two tables, using the 205 practice students only:
  - **Correlation:** for each rating (q1 to q14) and each combined score, how strongly a high answer goes
    with being in each track. +1 = always together, −1 = opposite, 0 = no link.
  - **Importance:** a Random Forest looks at all 18 questions and reports how much it relied on each. The
    numbers add up to 1. The one-hot columns of a scenario question are added together so every question
    gets one number.
- **`plot_results()`** reads the saved result files and draws 7 PNG figures in `results/figures/`.

## What the real data shows

- Strongest links: `data_score` with Data Science / AI (**+0.73**), q3 with Data (+0.70), `infra_score` with
  Networking (+0.63), q6 with Networking (+0.60), q12 with Software (+0.60), q4 with Cybersecurity (+0.56).
  `build_vs_protect` is high for Software (+0.57) and negative for Cybersecurity (−0.47), which is exactly
  what it was designed to do.
- Most important questions: **q18 (0.17), q15 (0.14), q17 (0.10)**, then q5, q4, q3. The top three are the
  scenario questions.

## The seven figures

| File | Shows |
|---|---|
| `class_balance.png` | students per track (Cybersecurity is the smallest, 36) |
| `model_comparison.png` | grouped bars: accuracy, macro F1 and top-2 of each model and the baseline (5-fold average, whiskers = one standard deviation) |
| `confusion_matrix.png` | real track vs predicted track on the 52 test students |
| `correlation_heatmap.png` | which answers go with which track |
| `feature_importance.png` | which questions the Random Forest relies on |
| `ablation.png` | macro F1 when groups of questions are removed |
| `per_track_scores.png` | precision, recall and F1 of each track on the final exam |
