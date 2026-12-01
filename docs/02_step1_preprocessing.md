# 02 — `config.py` and `step1_preprocessing.py`

## What this file does

`step1_preprocessing.py` takes the raw Google Form spreadsheet and turns it into clean,
labeled students that every later step can use. `config.py` holds the fixed values (track
names, question wording, answer options, settings) so nothing is typed twice.

Numbers on the real data: 320 rows read → 320 kept after cleaning → **257** after mapping to
tracks → **205** practice students + **52** hidden test students.

## Function by function

- **`load_responses(path)`** reads the spreadsheet. The first column is the Timestamp. All 320
  timestamps are within 4.5 seconds because the sheet was re-imported, so they carry no
  information and are dropped. The other 19 columns are renamed `q1` to `q19` by position,
  because the real headers are long sentences.
- **`clean_responses(df)`** keeps only valid rows: text has no stray spaces, ratings must be
  the whole numbers 1 to 5 (Excel stores them as `4.0`, which is fine; `4.5` or `6` is not), and
  any row with a blank answer is dropped. (On the real data nothing was dropped.)
- **`map_to_tracks(df)`** adds a `track` column using the table in `config.py`. Computer Science
  and ICT students are removed, because they do not belong to one of the four tracks (63 students).
- **`split_train_test(df)`** hides 20% of the students (52) for the final exam. "Stratified"
  means each track keeps the same share in both groups. The seed 42 makes the split identical
  every time.
