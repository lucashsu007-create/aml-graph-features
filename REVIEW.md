# Review of v1 and pre-registration of v2

**v1** (git tag `v1-ai`) is the first version: an AI assistant built it in one night and
proposed every option in [DECISIONS.md](DECISIONS.md); I accepted the recommended option
almost every time without an independent review. This file is that review.

## Rules (so the v1 → v2 comparison is fair)

1. I have seen v1's test results (days 9–10). A change chosen *because* it would raise those
   numbers would make v2 look better for the wrong reason. So every change below is argued
   from reasoning or from validation data, and written down **before v2 runs**. The commit
   that adds my findings is the pre-registration; its date is the proof.
2. After that commit, v2 is built exactly as written. If a change turns out to be impossible
   or wrong while building, the deviation is added below as a dated note — never silently.
3. **Fresh data.** Both versions, unchanged, are also run on `LI-Small` from the same Kaggle
   dataset (a separate simulation with a lower laundering rate). Nobody looks at any LI-Small
   result before this file is committed.
4. **Effect of each change.** Each change is also applied to v1 on its own, and its paired
   difference (with a bootstrap CI) is reported, on the test days and on LI-Small.
5. Keeping an AI default is a valid finding. Each "keep" gets a reason too.

## Checklist — places to look (questions only, no answers)

Go through each area. Not every question will lead to a change.

- **Question and claims.** Does the README claim exactly what the experiment measures? Is any
  sentence stronger than its evidence? Is anything important left out?
- **Data.** How are rows, accounts, amounts and currencies handled? What was dropped, and is
  the reason sound?
- **Split.** Which days train, validate and test, and why? What is the validation set used
  for, and how many times?
- **Labels.** Where could the label reach a feature, directly or through another row? When
  would a real bank know each label?
- **Transaction features.** Would each one be known at the moment the payment happens? Could
  any of them act as an identifier rather than a pattern?
- **Graph features.** Which days does each row see? Do training rows and test rows see
  comparable things? Are the definitions (window, scaling, self-loops, PageRank, triangles,
  unseen accounts) the ones you would defend to a model-risk reviewer?
- **Model and tuning.** Is the comparison between the two arms fair? Is the search space and
  budget sensible? Did any limit bind?
- **Metrics.** Do PR-AUC and recall at 0.5% answer the business question? Is 0.5% the right
  budget? Is the bootstrap unit right?
- **Leakage experiments.** Does each one isolate the effect it claims? Is each comparison
  like-for-like?
- **Error analysis.** Are the pattern join and the "caught" definitions sound? Does the
  repeat-actor split support the sentence written about it?
- **Presentation.** Would a reader at a bank misread any number or figure?
- **Your own question.** What would you ask if someone else had built this?

## Findings (fill in, then commit before v2 runs)

| ID | Area | What v1 does | v2: change or keep | Why | Expected effect (before running) |
|----|------|--------------|--------------------|-----|----------------------------------|
| R-01 | | | | | |
| R-02 | | | | | |

## Deviations while building v2

_None yet._
