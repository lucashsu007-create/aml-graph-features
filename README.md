# Do graph features help detect money laundering on later days?

A small, time-split study on the IBM synthetic anti-money-laundering data (HI-Small),
built for an application to ING's *Graph Modeling in Transaction Monitoring* internship.

<!-- summary:begin -->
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
<!-- results:end -->

## Limitations

- **Synthetic data.** The simulator decides what laundering looks like; real laundering is
  adaptive, rarer, and its labels are noisy and incomplete. A gain here is evidence that the
  method can work, not that it works at a bank.
- **Ten days.** One test window of two days (a Friday and a Saturday). No view of drift over
  weeks, and the weekend effect in the base rate is a property of this simulator.
- **Cold start.** Graph features exist only for accounts seen in the history window. Few test
  rows have an unseen account here (≈0.1%), far fewer than in a real bank with new customers.
- **History length differs.** Training rows see 1–5 days of history, test rows 6. Per-day
  scaling fixes degree and amounts, but distinct counterparties and triangles still shrink
  per day as history grows.
- **Hand-made graph features, no GNN.** The features see one hop (plus triangles and
  PageRank). Patterns that need longer paths (stacks, cycles) are only partly visible.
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

## Layout

```
config.yaml          every setting; each choice maps to a D-xx entry in DECISIONS.md
run.py, Makefile     stages: data, features, train, eval, leakage, errors (all)
src/amlgraph/        split, features_txn, graph, neighbour, model, evaluate, experiments, errors, plots
tests/               time split, graph cutoff, neighbour-label leak, metrics, error analysis
results/             data profile, results, leakage, errors, search log, importances
figures/             PR curves, recall at budget with CIs
```
