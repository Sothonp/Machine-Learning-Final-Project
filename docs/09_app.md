# 09 — `app/` (the web app)

Run: `python app\app.py`, then open http://127.0.0.1:5000

## What this does

A student answers the 18 questions and sees the top 2 tracks with a percentage bar and 3 reasons each, plus the note
that it is a suggestion, not a decision. **Nothing is stored**: no database and no login.

## Function by function

- **`questionnaire()`** (page `/`) shows the form: 14 rating questions as buttons 1 to 5 and 4 multiple-choice
  scenario questions, with the same wording as the Google Form. The major question is not shown.
- **`validate_answers(form)`** checks the submitted form and returns the clean answers plus a list of messages. A rating
  must be exactly 1 to 5 (so `4.5`, `abc` and an empty answer are rejected); a scenario answer must be one of the listed
  options.
- **`recommend()`** (page `/recommend`) validates, loads the model the first time it is needed, calls `predict_top2` and
  `explain_prediction`, and shows the result page. If answers are wrong it shows the form again with the messages and the
  earlier answers kept. If the model is missing it shows a friendly page with status 503 that says to run step 5.

Files: `app/templates/` (`index.html`, `result.html`, `error.html`) and `app/static/style.css`.
