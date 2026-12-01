# 08 — `step8_predict.py`

## What this file does

It turns one student's 18 answers into **2 suggested tracks with percentages** and **3 reasons for each**.

## Function by function

- **`load_artifacts()`** loads the saved model, a sample of 50 past students, and the model info. If the model has
  not been trained it raises an error that tells you to run `python -m pipeline.step5_train`.
- **`predict_top2(model, answers)`** asks the model for the probability of each track and returns the best two,
  highest first, for example `[("Networking", 0.88), ("Data Science / AI", 0.08)]`.
- **`explain_prediction(model, background, answers, track)`** finds the 3 answers that pushed hardest toward
  that track and writes them as sentences, for example *You rated "servers, cloud computing and IT infrastructure"
  5 out of 5.*

## SHAP in plain words

SHAP answers: "for this student, how much did each answer push the result toward this track, compared with an
average student?" It tries the student's answers with some of them swapped for other students' answers and sees
how the probability moves. We explain the **18 questions** the student saw, not the 43 internal columns.

A technical detail: SHAP cannot do arithmetic on text, so scenario answers are turned into option numbers for SHAP
and turned back into text before the model sees them (`_encode` and `_decode`). We tested the explainer first:
the contributions add up exactly to the model's probability.
