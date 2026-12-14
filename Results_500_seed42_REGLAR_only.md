# REGLAR Results: 500 Questions, Seed 42

REGLAR-only rows extracted from `Results_500_seed42_completed_table.md`. Each table contains the completed adaptive `REGLAR dconv` runs for one dataset. Scores are percentages except `Tokens/q`, `$/1Kq`, and `Calls`.

## 2WikiMultiHopQA

| Group | Model | Approach | Variant | N | EM | F1 | Recall@K | AvgCtx | Abst% | Tokens/q | $/1Kq | Calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Data | gpt-4.1-mini | REGLAR dconv |  | 500 | 72.6 | 78.5 | 98.6 | 8.39 | 1.4 | 3936 | 1.703 | 4.85 |
| Data | qwen3-8b | REGLAR dconv |  | 500 | 75.6 | 81.1 | 98.6 | 8.41 | 0.4 | 3953 | 1.385 | 4.89 |

## HotpotQA

| Group | Model | Approach | Variant | N | EM | F1 | Recall@K | AvgCtx | Abst% | Tokens/q | $/1Kq | Calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Data | gpt-4.1-mini | REGLAR dconv |  | 500 | 49.2 | 63.6 | 73.9 | 8.41 | 1.2 | 2947 | 1.215 | 3.79 |
| Data | qwen3-8b | REGLAR dconv |  | 500 | 48.6 | 62.4 | 73.9 | 8.41 | 2.2 | 2947 | 1.215 | 3.79 |

## MuSiQue

| Group | Model | Approach | Variant | N | EM | F1 | Recall@K | AvgCtx | Abst% | Tokens/q | $/1Kq | Calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Data | gpt-4.1-mini | REGLAR dconv |  | 500 | 27.0 | 35.9 | 57.7 | 7.84 | 4.4 | 3985 | 1.624 | 4.09 |
| Data | qwen3-8b | REGLAR dconv |  | 500 | 27.2 | 34.7 | 57.7 | 7.84 | 8.6 | 3985 | 1.624 | 4.09 |
