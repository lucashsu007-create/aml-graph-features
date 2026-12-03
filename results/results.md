Test = days 9–10: 862,792 transactions, 956 laundering. Alert budget = top 0.5% = 4,314 alerts. 95% CIs from 1,000 paired bootstrap resamples.

| Metric | Transaction features | + Graph features | Difference (graph − baseline) | CI of difference: transactions | CI of difference: sender accounts |
|---|---|---|---|---|---|
| PR-AUC (average precision) | 0.092 [0.077, 0.111] | 0.253 [0.223, 0.286] | +0.162 | [0.135, 0.188] | [0.127, 0.194] |
| Recall at top 0.5% | 0.394 [0.365, 0.425] | 0.582 [0.550, 0.611] | +0.187 | [0.158, 0.217] | [0.151, 0.221] |

Gap per training seed (same chosen configuration, different LightGBM seed):

| Seed | PR-AUC gap | Recall gap |
|---|---|---|
| 20261202 | +0.162 | +0.187 |
| 20261203 | +0.170 | +0.215 |
| 20261204 | +0.140 | +0.190 |
