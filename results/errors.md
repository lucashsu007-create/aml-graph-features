Alert = top 0.5% of test transactions by score. Attempt level counts an attempt as caught if at least one of its test-day transactions is alerted.

| Pattern | Test txns | Txn recall: transaction features | Txn recall: + graph | Test attempts | Attempt recall: transaction features | Attempt recall: + graph |
|---|---|---|---|---|---|---|
| UNLISTED | 371 | 4% | 30% | – | – | – |
| GATHER-SCATTER | 127 | 56% | 76% | 37 | 86% | 95% |
| SCATTER-GATHER | 110 | 65% | 79% | 22 | 91% | 100% |
| STACK | 84 | 68% | 77% | 22 | 86% | 86% |
| FAN-OUT | 65 | 68% | 77% | 20 | 95% | 100% |
| FAN-IN | 57 | 60% | 79% | 18 | 83% | 94% |
| CYCLE | 55 | 65% | 67% | 22 | 73% | 73% |
| BIPARTITE | 44 | 52% | 64% | 16 | 81% | 100% |
| RANDOM | 43 | 58% | 79% | 17 | 59% | 82% |
| ALL LAUNDERING | 956 | 39% | 58% | – | – | – |

Which arm alerts each laundering transaction (counts):

| Pattern | Both | Transaction features only | Graph arm only | Neither |
|---|---|---|---|---|
| BIPARTITE | 19 | 4 | 9 | 12 |
| CYCLE | 30 | 6 | 7 | 12 |
| FAN-IN | 33 | 1 | 12 | 11 |
| FAN-OUT | 40 | 4 | 10 | 11 |
| GATHER-SCATTER | 64 | 7 | 33 | 23 |
| RANDOM | 24 | 1 | 10 | 8 |
| SCATTER-GATHER | 63 | 8 | 24 | 15 |
| STACK | 50 | 7 | 15 | 12 |
| UNLISTED | 14 | 2 | 99 | 256 |

### Repeat actors (D-15)

Rows grouped by whether the sender or the receiver sent or received laundering in the training window (days 1–6). Recall = share of the group's laundering inside the global top 0.5% alert set; PR-AUC ranks rows within the group.

| Group | Rows | Laundering (share of test laundering) | PR-AUC: transaction features | PR-AUC: + graph | Recall: transaction features | Recall: + graph |
|---|---|---|---|---|---|---|
| sender or receiver laundered in days 1–6 | 95,322 | 296 (31%) | 0.362 | 0.418 | 38% | 48% |
| neither endpoint laundered in days 1–6 | 767,470 | 660 (69%) | 0.060 | 0.201 | 40% | 63% |
