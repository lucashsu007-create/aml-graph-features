# Do graph features help detect money laundering on later days?

A small, time-split study on the IBM synthetic anti-money-laundering data (HI-Small),
built for an application to ING's *Graph Modeling in Transaction Monitoring* internship.

<!-- summary:begin -->
**Yes, on this synthetic data.** On two later test days, adding graph features to a
LightGBM model raises PR-AUC from 0.092 to 0.253 and recall at a top-0.5% alert budget
from 39% to 58% (+18.7 points, 95% CI +15.8 to +21.7).

- The gain holds when the bootstrap resamples sender accounts instead of transactions, and
  for each of three training seeds (PR-AUC gap +0.140 to +0.170).
- It is larger where neither account had laundered before (PR-AUC 0.060 → 0.201) than for
  accounts already seen laundering (0.362 → 0.418). The features do more than recognise
  known launderers.
- Over half of the net gain (97 of 179 more laundering transactions caught) is laundering
  outside the 8 listed pattern types. Stacks and cycles are the only listed patterns with
  no gain per laundering attempt (a possible reason, not tested: both are multi-hop chains).
- Two leaks this design avoids would have overstated the result: a graph built on all ten
  days gives PR-AUC 0.476, and a random split nearly doubles the PR-AUC gap between the arms.
<!-- summary:end -->

## Question

Do graph features from the transaction network improve detection of money-laundering
transactions over a model that uses transaction features only, when the model is
evaluated on **later** days than it was trained on?

## Data

[IBM Transactions for Anti Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml),
file `HI-Small_Trans.csv` (+ `HI-Small_Patterns.txt` for the error analysis). Synthetic
data from a multi-agent simulator ([Altman et al., NeurIPS 2023](https://arxiv.org/abs/2306.16424)),
licensed CDLA-Sharing 1.0. The data is not in this repo; `make data` downloads it.

- 5,078,345 transactions, 5,177 laundering (0.10%), 515,088 accounts (account = bank + account ID).
- Calendar days 1 Sep – 18 Sep 2022. **Days 11–18 hold only 1,108 rows, 59% of them laundering**:
  the tails of patterns the simulator finished after normal traffic stopped. They are dropped (D-05).
- 87% of laundering is ACH; Reinvestment and Wire have none. 3,209 of the laundering rows
  belong to one of 8 listed pattern types; the other 1,968 are in no listed pattern.

Full profile: [`results/data_profile.md`](results/data_profile.md).

## Design

| | Days | Rows | Laundering | Used for |
|---|---|---|---|---|
| Train | 1–6 | 3,248,921 | 2,530 | graph history; days 2–6 fit the model (D-14) |
| Validation | 7–8 | 965,524 | 1,036 | early stopping, configuration choice |
| Test | 9–10 | 862,792 | 956 | every reported number |

- **Baseline arm** — transaction features only: log USD amount (FX rates learned on days
  1–6, D-02), payment format, both currencies, currency mismatch, same bank, hour,
  weekend flag (D-06), self-transfer.
- **Graph arm** — baseline + account features for the sender and the receiver: in/out
  degree, USD-weighted in/out degree, distinct in/out counterparties, fan ratio, PageRank
  (count-weighted), triangle count, and an `unseen` flag (zeros for accounts with no history).
- **No future information.** Graph features are point-in-time (D-01): a training row on day
  *d* sees the graph of days 1..*d*−1; validation and test rows see days 1–6. Count features
  are per day of history (D-08c). Tests prove that changing any transaction or label after
  the cutoff leaves every feature unchanged ([`tests/`](tests/)).
- **Model** — LightGBM, the same 20 randomly sampled configurations for both arms, early
  stopping on validation PR-AUC, the best validation PR-AUC wins, no refit (D-04). No class
  reweighting (D-03): both metrics depend only on the rank order of the scores.
- **Metrics** — PR-AUC (average precision) and recall at a fixed alert budget: the top 0.5%
  of test transactions (4,314 alerts). 95% CIs from 1,000 paired bootstrap resamples of the
  test set, by transaction and by sender account (D-09). Each arm is also refit with three
  seeds (D-10).

Every choice, its alternatives and its reason: [DECISIONS.md](DECISIONS.md).

<!-- results:begin -->
## Results

Test = days 9–10: 862,792 transactions, 956 laundering. Alert budget = top 0.5% = 4,314
alerts. 95% CIs from 1,000 paired bootstrap resamples. Full tables:
[`results/results.md`](results/results.md), [`results/leakage.md`](results/leakage.md),
[`results/errors.md`](results/errors.md).

### Main result

| Metric | Transaction features | + Graph features | Difference | CI of difference: transactions | CI of difference: sender accounts |
|---|---|---|---|---|---|
| PR-AUC (average precision) | 0.092 [0.077, 0.111] | 0.253 [0.223, 0.286] | +0.162 | [0.135, 0.188] | [0.127, 0.194] |
| Recall at top 0.5% | 0.394 [0.365, 0.425] | 0.582 [0.550, 0.611] | +0.187 | [0.158, 0.217] | [0.151, 0.221] |

- At the alert budget the graph arm catches 556 of the 956 laundering transactions, against
  377. Of its alerts, 12.9% are laundering, against 8.7%.
- Refit with two more seeds, the gap stays: PR-AUC +0.162, +0.170, +0.140; recall +0.187,
  +0.215, +0.190.
- On validation, 19 of the 20 graph configurations beat the best baseline configuration
  (PR-AUC 0.081). Each arm's configuration was chosen on validation, so validation
  numbers are optimistic: the graph arm drops from 0.376 on validation to 0.253 on test,
  the baseline does not (0.081 → 0.092).

![Precision–recall curves on the test days](figures/pr_curves.png)

![Recall at the top-0.5% alert budget, with the paired difference](figures/recall_at_budget.png)

### Leakage checks

Each experiment re-runs an arm with its chosen configuration from the main search, so the
leak is the only change.

| Graph arm, test days 9–10 | PR-AUC | Recall at top 0.5% | PR-AUC difference vs reported |
|---|---|---|---|
| reported: point-in-time graph, no neighbour labels | 0.253 | 0.582 | – |
| graph built on all 10 days | 0.476 | 0.683 | +0.222 [0.194, 0.249] |
| + naive neighbour-label feature | 0.048 | 0.169 | −0.205 [−0.236, −0.177] |
| + point-in-time neighbour-label feature | 0.312 | 0.597 | +0.058 [0.039, 0.077] |

1. **Random split (D-12).** On a random 60/20/20 split of days 1–10, the gap between the
   arms is +0.306 PR-AUC (0.063 → 0.369), against +0.162 on the time split. The random test
   set has a lower base rate (0.091% against 0.111%), so compare the gaps, not the levels.
   Recall at the budget is not inflated: 0.350 and 0.556, against 0.394 and 0.582.
2. **Graph on all 10 days.** A graph that also sees the validation and test days raises
   PR-AUC by 0.222 and recall by 0.101. This is the error a graph built over the whole data
   period would add.
3. **Neighbour-label feature (D-11).** In the naive version a training row's own label
   enters its feature. The feature then ranks first by gain (receiver) and third (sender),
   and test PR-AUC falls to 0.048. The point-in-time version adds +0.058 PR-AUC; its recall
   gain (+0.016, CI [−0.007, +0.037]) is not significant. Neither version is in the
   reported model.

### Where the gain comes from

| Pattern | Test laundering | Recall: transaction features | Recall: + graph |
|---|---|---|---|
| UNLISTED (in no listed pattern) | 371 | 4% | 30% |
| GATHER-SCATTER | 127 | 56% | 76% |
| SCATTER-GATHER | 110 | 65% | 79% |
| STACK | 84 | 68% | 77% |
| FAN-OUT | 65 | 68% | 77% |
| FAN-IN | 57 | 60% | 79% |
| CYCLE | 55 | 65% | 67% |
| BIPARTITE | 44 | 52% | 64% |
| RANDOM | 43 | 58% | 79% |
| **All laundering** | **956** | **39%** | **58%** |

- The graph arm alerts 219 laundering transactions that the baseline misses; the baseline
  alerts 40 that the graph arm misses. 99 of the 219 are UNLISTED, where transaction
  features alone find almost nothing.
- Per laundering attempt (caught if any of its test-day transactions is alerted), every
  listed pattern gains except stacks (86% for both arms) and cycles (73% for both). A
  possible reason, not tested here: both are chains of several hops, and the features
  describe one hop. Scatter-gather also has two-hop paths and does gain, so this is a
  hypothesis, not a finding. The counts are small (22 attempts each).

**Repeat actors (D-15).** Test rows split by whether the sender or the receiver sent or
received laundering in days 1–6. These labels only group the rows; they are never a feature.

| Group | Rows | Laundering | PR-AUC: transaction features | PR-AUC: + graph | Recall: transaction features | Recall: + graph |
|---|---|---|---|---|---|---|
| sender or receiver laundered in days 1–6 | 95,322 | 296 (31%) | 0.362 | 0.418 | 38% | 48% |
| neither account laundered in days 1–6 | 767,470 | 660 (69%) | 0.060 | 0.201 | 40% | 63% |

The gain is larger for the 69% of test laundering with no laundering history at either
account (recall +22.4 points) than for repeat actors (+10.5 points). The graph features do
not work mainly as a fingerprint of known bad accounts.
<!-- results:end -->

## Limitations

- **Synthetic data.** The simulator decides what laundering looks like; real laundering is
  adaptive, rarer, and its labels are noisy and incomplete. A gain here is evidence that the
  method can work, not that it works at a bank.
- **Ten days.** One test window of two days (a Friday and a Saturday). No view of drift over
  weeks, and the weekend effect in the base rate is a property of this simulator.
- **Cold start.** Graph features exist only for accounts seen in the history window. Few test
  rows have an unseen account here (0.12% an unseen sender, 0.10% an unseen receiver), far
  fewer than in a real bank with new customers.
- **History length differs.** Training rows see 1–5 days of history, test rows 6. Per-day
  scaling fixes degree and amounts, but distinct counterparties and triangles still shrink
  per day as history grows.
- **Hand-made graph features, no GNN.** The features see one hop (plus triangles and
  PageRank). Structure that only shows over several hops is at most partly visible.
- **Labels with no delay.** The point-in-time neighbour-label feature assumes that the labels
  of yesterday are known today. Real investigations take weeks.
- **Search budget.** 20 configurations; several graph-arm configurations used all 3,000
  rounds, so the graph arm may be slightly under-tuned.

## What I would try next at ING

1. **GNNs with edge features** on the directed multigraph (e.g. the Multi-GNN line of work:
   [Egressy et al., 2024](https://arxiv.org/abs/2306.11586)), with the same time split and the
   same paired bootstrap against this LightGBM baseline.
2. **Temporal features**: features of the k-hop neighbourhood in rolling windows (fan-in
   within 24 h, cycles closed within a week) instead of totals over the whole history.
3. **Separate "known actor" from "new pattern" performance** in every evaluation, as in the
   repeat-actor split below, because the two answer different business questions.
4. **Label delay and feedback**: an embargo gap between training labels and scoring, and a
   test of how fast the model degrades without new labels.
5. **Alert-level evaluation**: score cases (accounts or connected components) instead of single
   transactions, which is what an investigator works on.

## Reproduce

```bash
# needs uv (https://docs.astral.sh/uv/) and a Kaggle API token (kaggle auth login,
# or ~/.kaggle/access_token, or ~/.kaggle/kaggle.json)
make setup     # Python 3.12 env from uv.lock
make test      # leakage-critical tests
make all       # raw CSV -> results/ and figures/
```

One seed in [`config.yaml`](config.yaml) drives the search, the random split and the
bootstrap. Intermediate parquet files are cached under `data/interim/` with a hash of the
config sections they depend on. On a 16-thread WSL2 laptop: features ≈ 15 s, the search
≈ 50 min, evaluation and experiments ≈ 25 min, peak memory ≈ 5 GB. Set
`model.num_threads` to your number of physical cores (more threads made LightGBM 60× slower here).

## License

Code: [MIT](LICENSE). The data is not in this repo; it stays under the IBM dataset's
CDLA-Sharing 1.0 license.

## Layout

```
config.yaml          every setting; each choice maps to a D-xx entry in DECISIONS.md
run.py, Makefile     stages: data, features, train, eval, leakage, errors (all)
src/amlgraph/        split, features_txn, graph, neighbour, model, evaluate, experiments, errors, plots
tests/               time split, graph cutoff, neighbour-label leak, metrics, error analysis
results/             data profile, results, leakage, errors, search log, importances
figures/             PR curves, recall at budget with CIs
```
