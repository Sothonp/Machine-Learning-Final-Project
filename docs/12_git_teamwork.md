# 12 — Git teamwork

Repository: `Sothonp/Student-major-recommendation` (keep it **private** until the project is graded).

## The rules

1. `main` changes only through a **pull request**, and only after `pytest` passes. Sothon reviews.
2. Each person works on **their own branch**, named `<name>/<what>`, for example `rachana/extra-figure`.
3. **A commit carries the name of the person who really wrote the change.** Each member uses their own GitHub
   account and sets their own `git config user.name` and `user.email`. Your own
   change, made after you read and understood your file, is committed under **your** name.
4. The saved models are never committed (`.gitignore`).
5. If the leader writes a change for you, the commit says so (for example "Sonika's change, written by Sothon on her
   behalf; pending Sonika's review"). Nobody's name is put on a commit they did not make. You still have to read the
   change, run its tests and be able to explain it, and you can improve it in your own commit under your own name.

## Before you merge, check

- `pytest` shows no failures.
- You can explain every line you changed.
- You did not touch someone else's file (that is where conflicts come from). If you must, tell the owner first.
