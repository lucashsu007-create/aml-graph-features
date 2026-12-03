# Decisions

Every methodological choice in this project: the options that were on the table, the
option chosen, and why. Each choice maps to a key in `config.yaml`.

For **v1** (git tag `v1-ai`) an AI assistant proposed the options for each decision with a
recommendation, and I accepted the recommendation every time except D-08a, without writing
a reason of my own. Those entries say so. My review of v1, and every change for v2 with my
reasons, are in [REVIEW.md](REVIEW.md).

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
**Reason:** AI recommendation, accepted for v1.

## D-02 · Amount units

Affects `log_amount` and the amount-weighted degree.

- **A. Raw `Amount Paid`**, with currency as a categorical feature. Fastest, but the
  amount-weighted degree then adds amounts in different currencies.
- **B. Convert to USD** with rates implied by the data: for each currency, the median of
  received/paid over cross-currency transactions in days 1–6 only.

**Choice: B** · `features.amount_unit: usd`
**Reason:** AI recommendation, accepted for v1.

## D-03 · Class imbalance (~0.1% positives)

- **A. No reweighting.** All training rows, equal weights. PR-AUC and recall at a budget
  depend only on the rank order of scores, so weights are not needed.
- **B. `scale_pos_weight`.** Larger weight on positives in the loss. Can help trees find
  splits for rare cases; one more parameter both arms must share.
- **C. Downsample negatives** in training only (fixed seed). About 10× faster fits; some
  information is lost.

**Choice: A** · `model.imbalance: none`
**Reason:** AI recommendation, accepted for v1.

## D-04 · Hyperparameter search (same budget for both arms)

- **A. Defaults + early stopping.** No search. Fastest; equal by design, but one arm can
  look worse only because the defaults suit it less.
- **B. Random search, 20 shared configs.** The same 20 sampled configurations for both
  arms, early stopping on validation, pick by validation PR-AUC. Fit on train only, no
  refit on train+validation.
- **C. Optuna, 30 trials per arm.** Adaptive; usually better configs, but the two arms see
  different configurations, and it adds a dependency and time.

**Choice: B** · `model.n_configs: 20`
**Reason:** AI recommendation, accepted for v1.

## D-05 · Transactions after day 10

The data runs to 18 Sep. Days 11–18 hold 1,108 rows, 59% of them laundering (days 1–10:
about 0.1%). See `results/data_profile.md`.

- **A. Drop them.** They look like the tails of laundering patterns that the simulator
  finished after normal traffic stopped, not a real "later day".
- **B. Add them to test.** Keeps every labeled laundering row, but adds easy positives
  with almost no normal traffic around them, which inflates test recall and PR-AUC.

**Choice: A** · `split.after_last: drop` → test = days 9–10, 862,792 rows, 956 laundering.
**Reason:** AI recommendation, accepted for v1.

## D-06 · Weekday feature

Each weekday occurs once in the training days (Thu–Tue). Laundering counts are flat
(~400–530/day) but normal volume drops at weekends, so the rate is 0.19–0.21% on all three
weekend days and 0.03–0.11% on weekdays. Test = Fri + Sat.

- **A. Keep weekday 0–6.** Each day name has one training day, so the model learns that
  date (e.g. the unusual day 1 as "Thursday").
- **B. `is_weekend` flag.** Keeps the weekend effect, which repeats on every weekend day.
- **C. Drop it.** Most conservative; no feature for the Fri → Sat change in base rate.

**Choice: B** · `features.weekday: weekend`
**Reason:** AI recommendation, accepted for v1.

## D-07 · Join key for the patterns file

- **A. Exact match on all 11 fields** (bank IDs as integers; the two files pad bank IDs
  differently, e.g. `012` vs `0012`, so string IDs match only 2,905 of 3,209 rows).
- **B. Looser key** (timestamp, both accounts, amount paid).

Both keys match 3,209 of 3,209 pattern rows, with no double matches, so the choice has no
effect. The other 1,968 laundering rows are in no listed pattern ("UNLISTED").

**Choice: A** · `patterns.join_key: exact`
**Reason:** AI recommendation, accepted for v1; both keys give the same result.

## D-08 · Graph feature specification

Fixed, because they change little for a tree model:
- fan ratio = log((out_cp + 1) / (in_cp + 1)): > 0 fan-out, < 0 fan-in. Any monotone form
  gives nearly the same tree splits.
- PageRank: damping 0.85, multiplied by the number of nodes (mean 1), so snapshots of
  different sizes are comparable.
- Triangles: per account, on the undirected simple graph (no self-loops, no multi-edges).
- Amount-weighted degree: log(1 + USD sum), in and out.
- Every feature is computed for the sender (`src_*`) and the receiver (`dst_*`).

### D-08a · Self-transfers in the graph
11.6% of rows; 11 of them laundering.
- **A. Drop from the graph.** A self-loop connects no two accounts.
- **B. Keep in the graph.** Degree counts all activity of an account, including
  Reinvestment self-transfers.

**Choice: B** · `graph.self_loops: keep` (triangles still ignore self-loops; an account
with a self-transfer counts itself once among its counterparties).
**Reason:** my own choice for v1; the AI recommended A (drop). No written reason.

### D-08b · PageRank edge weight
- **A. Transaction count** between the two accounts.
- **B. Unweighted** (each distinct relation once).
- **C. USD amount** (a few large payments decide the scores).

**Choice: A** · `graph.pagerank_weight: count`
**Reason:** AI recommendation, accepted for v1.

### D-08c · Scale of count features
A training row on day d sees d−1 days of history (1–5); validation and test rows see 6.
- **A. Per day of history.** Divide count features by the number of history days.
  Partial fix: distinct counterparties and triangles do not grow linearly.
- **B. Raw totals.** Test rows then exceed the range of short-history training rows, and
  trees cannot extrapolate.

**Choice: A** · `graph.scale_counts: per_day`
**Reason:** AI recommendation, accepted for v1.

## D-14 · Day 1 rows under point-in-time features

Day 1 rows have no history (every account is "unseen"); day 1 is also unusual (1.1M rows,
0.03% rate). Days 1–6 hold 2,530 laundering rows; 322 on day 1.

- **A. Drop day 1 from the fit.** Day 1 only builds graph history. Both arms fit on days
  2–6 (2,208 positives). "Unseen" keeps one meaning: a new account.
- **B. Keep day 1.** 13% more positives, but "unseen" then also means "day 1".

**Choice: A** · `split.fit_first_day: 2`
**Reason:** AI recommendation, accepted for v1.

## D-09 · Bootstrap resampling unit

Test = 862,792 rows, 956 laundering. Rows of one pattern or one account are not independent.

- **A. Transactions** (as in the brief). Simplest; CIs probably too narrow.
- **B. Sender-account clusters.** All rows of a sender move together; wider, more honest CIs.
- **C. Report both.** A is the headline, B the robustness check.

**Choice: C** · `eval.bootstrap_units: [transactions, sender_accounts]`
**Reason:** AI recommendation, accepted for v1.

## D-10 · Training seeds

Bagging and `feature_fraction` make each fit depend on the seed; the bootstrap covers only
test-set noise.

- **A. One seed.**
- **B. Three seeds.** Refit each arm's chosen configuration with 3 seeds; report the gap per seed.

**Choice: B** · `model.n_seeds: 3` (the headline uses the config seed)
**Reason:** AI recommendation, accepted for v1.

## D-11 · Neighbour-label feature variants (leakage experiment 3)

Feature: share of an account's counterparties that sent or received at least one
laundering transaction; for sender and receiver.

- **A. Naive only.** Labels of all of days 1–6 for every row, so a training row's own label
  enters its own feature. Shows the leak.
- **B. Naive + honest.** Honest = point-in-time labels (a row on day d uses days 1..d−1).
  Shows the leak and whether a correct version still helps.

**Choice: B** · `experiments.neighbour_variants: [naive, honest]`
**Reason:** AI recommendation, accepted for v1.

## D-12 · Scope of the random-split experiment (leakage experiment 1)

- **A. Baseline arm only.** Split effect on transaction features only.
- **B. Both arms.** Graph features from the random training rows; shows how a random
  split inflates each arm and the gap.

**Choice: B** · `experiments.random_split: [0.6, 0.2, 0.2]`
**Reason:** AI recommendation, accepted for v1.

## D-15 · Repeat-actor diagnostic (added after the first validation results)

The first graph configuration reached validation PR-AUC 0.26 against 0.08 for the
baseline. One explanation that is not leakage: laundering accounts in this simulator act on
many days, so fine-grained graph features can work as a fingerprint of a known bad account.

- **A. Add a diagnostic split.** Report the test results of both arms separately for rows
  where the sender or receiver sent or received laundering in days 1–6, and for all other
  rows. Labels of days 1–6 only group the rows; they are never a feature.
- **B. Skip it.** State the fingerprint explanation as an untested hypothesis.

**Choice: A** · `results/errors.md` ("Repeat actors")
**Reason:** AI recommendation, accepted for v1.

## Defaults set by Claude (not chosen by me; listed so they can be challenged)

- **Threads:** `model.num_threads: 8`. On this machine 16 threads ran 60× slower.
  Compute only; a fixed thread count also keeps LightGBM deterministic.
- **Leakage experiments reuse each arm's chosen configuration** from the main search (no
  new search), so the only change in each experiment is the leak.
- **Early stopping** on validation PR-AUC, 100 rounds patience, at most 3,000 rounds.
- **Search space** (sampled once with the config seed): `num_leaves` {15, 31, 63, 127},
  `learning_rate` log-uniform 0.03–0.2, `min_child_samples` {20, 50, 100, 200, 500},
  `feature_fraction` and `bagging_fraction` uniform 0.5–1.0, `lambda_l2` log-uniform 0.001–10.

## Process notes

- **Code review (3 Dec 2026).** A reviewer agent read the full pipeline before the test
  evaluation ran. Leakage code and metric code: no problems. Fixed: neighbour-feature
  ranks now reported per named column; the search log and `metrics.json` are tied to the
  predictions file by its cache key, so a config change cannot mix runs; error bars can no
  longer stop the eval stage; one definition of the alert budget, ceil(0.5% × rows); the
  leakage stage loads the saved graph model instead of fitting it again. Not fixed: the
  cache key hashes the config, not the code. After a code change, run `make clean-cache`.
- **Test-set exposure.** To measure score ties at the alert cut, the reviewer scored the
  test rows once with the saved baseline model. Every decision above except D-15 was already
  fixed by then, and D-15 was decided on validation numbers, so no choice depended on it.
- **Search resumed after a machine restart.** The PC restarted while the graph arm was on
  configuration 17 of 20. The 37 finished configurations were read back from the search log
  into a checkpoint; only graph configurations 17–19 were run again. The chosen
  configuration of each arm was then fit again, and the code asserts that this fit
  reproduces the recorded validation PR-AUC and best iteration (LightGBM is deterministic
  with a fixed seed and thread count). Baseline: 0.080634 at 280 rounds, as logged. The first
  run's log is `logs/train-run1.log` (not committed); the checkpoint is
  `data/interim/search_ckpt-*.jsonl`.
- **Independent reproduction (3 Dec 2026).** The results committed in `5777cb9` came from a
  run in another session. On this PC, after the restart, the resumed search, `eval`,
  `leakage` and `errors` reproduced every result file and both figures byte for byte. The
  only difference was the format of `search_log.csv` (checkpoint rows from the log are
  rounded to 4 decimals); the committed full-precision log is kept.
