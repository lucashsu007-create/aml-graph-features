# Do graph features help detect money laundering on later days?

A small, time-split study on the IBM synthetic AML data (HI-Small).

> Work in progress. Results, leakage experiments and error analysis follow.

## Question

Do graph features from the transaction network improve detection of money-laundering
transactions over a model that uses transaction features only, when evaluated on
**later** days?

## Setup

```bash
# needs uv (https://docs.astral.sh/uv/) and a Kaggle API token in ~/.kaggle/kaggle.json
make setup
make test
make all
```

Every methodological choice is listed with its alternatives in [DECISIONS.md](DECISIONS.md).
