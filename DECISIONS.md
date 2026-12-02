# Decisions

Every methodological choice in this project: the options that were on the table, the
option I chose, and why. The options were proposed during planning; the choice and the
reason are mine. Each choice maps to a key in `config.yaml`.

---

## D-01 · Graph features for the training rows

Validation and test rows always use the graph of the whole training window (days 1–6).
The question is what the *training* rows see.

- **A. Static snapshot.** One graph of days 1–6 for every row. Simplest. But a training
  row then sees its own transaction, and later edges of the same laundering pattern, in
  its features; a test row cannot. The model can learn to trust graph features too much.
- **B. Point-in-time.** A training row on day *d* uses the graph of days 1..*d*−1. No row
  sees itself or the future, so a feature means the same thing in train and in test.
  Costs six graph builds. Day 1 rows have no history (see D-14).
- **C. Split the training window.** Days 1–3 build the graph, days 4–6 fit the model.
  Clean, but about half of the training rows and positives are lost.

**Choice: B** · `graph.mode: point_in_time`
**Reason:** _(to write)_

## D-02 · Amount units

Affects `log_amount` and the amount-weighted degree.

- **A. Raw `Amount Paid`**, with currency as a categorical feature. Fastest, but the
  amount-weighted degree then adds amounts in different currencies.
- **B. Convert to USD** with rates implied by the data: for each currency, the median of
  received/paid over cross-currency transactions in days 1–6 only.

**Choice: B** · `features.amount_unit: usd`
**Reason:** _(to write)_

## D-03 · Class imbalance (~0.1% positives)

- **A. No reweighting.** All training rows, equal weights. PR-AUC and recall at a budget
  depend only on the rank order of scores, so weights are not needed.
- **B. `scale_pos_weight`.** Larger weight on positives in the loss. Can help trees find
  splits for rare cases; one more parameter both arms must share.
- **C. Downsample negatives** in training only (fixed seed). About 10× faster fits; some
  information is lost.

**Choice: A** · `model.imbalance: none`
**Reason:** _(to write)_

## D-04 · Hyperparameter search (same budget for both arms)

- **A. Defaults + early stopping.** No search. Fastest; equal by design, but one arm can
  look worse only because the defaults suit it less.
- **B. Random search, 20 shared configs.** The same 20 sampled configurations for both
  arms, early stopping on validation, pick by validation PR-AUC. Fit on train only, no
  refit on train+validation.
- **C. Optuna, 30 trials per arm.** Adaptive; usually better configs, but the two arms see
  different configurations, and it adds a dependency and time.

**Choice: B** · `model.n_configs: 20`
**Reason:** _(to write)_
