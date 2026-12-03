### 1 · Random split vs time split

| Split | Arm | PR-AUC | Recall at top 0.5% |
|---|---|---|---|
| time (days 9–10) | transaction features | 0.092 [0.077, 0.111] | 0.394 [0.365, 0.425] |
| time (days 9–10) | + graph features | 0.253 [0.223, 0.286] | 0.582 [0.550, 0.611] |
| random 60/20/20 | transaction features | 0.063 [0.052, 0.078] | 0.350 [0.320, 0.379] |
| random 60/20/20 | + graph features | 0.369 [0.337, 0.404] | 0.556 [0.525, 0.587] |

### 2 · Graph built on all 10 days vs on the training window (point-in-time)

| Graph arm | PR-AUC | Recall at top 0.5% | PR-AUC difference vs point-in-time | Recall difference |
|---|---|---|---|---|
| point-in-time (reported) | 0.253 [0.223, 0.286] | 0.582 [0.550, 0.611] | – | – |
| all 10 days | 0.476 [0.444, 0.509] | 0.683 [0.654, 0.713] | +0.222 [0.194, 0.249] | +0.101 [0.075, 0.130] |

### 3 · Neighbour-label feature

| Graph arm | PR-AUC (test) | Recall at top 0.5% (test) | PR-AUC difference vs no feature | PR-AUC on its own fit rows | Rank of the feature by gain (src, dst) |
|---|---|---|---|---|---|
| no neighbour-label feature | 0.253 [0.223, 0.286] | 0.582 [0.550, 0.611] | – | 0.878 | – |
| + naive | 0.048 [0.033, 0.064] | 0.169 [0.146, 0.192] | -0.205 [-0.236, -0.177] | 0.830 | [3, 1] |
| + honest | 0.312 [0.278, 0.344] | 0.597 [0.565, 0.628] | +0.058 [0.039, 0.077] | 0.789 | [5, 4] |
