# Part I · Which learning rate wins at the checkpoint?

[Study overview](../README.md)

An optimizer sweep can answer two different operational questions. Which run yields the lowest validation negative log-likelihood (NLL) when every run must finish at the same step? Which checkpoint would be chosen if the whole validation trace were available?

## Shared training and validation budget

Six formal runs crossed AdamW, Muon and momentum SGD (SGDM) with two peak learning rates each. A randomly initialized GPT-2 medium–size character model (24 layers, 16 attention heads, width 1,024) trained on the first 90% of the supplied Shakespeare character corpus and used the last 10% for validation. Each run used a 5,000-update budget, 18,432 prediction positions per update and 92,160,000 prediction positions in total, counting repeated windows. The runs used training seed 42 and the same fixed validation sampling settings. Muon had an auxiliary AdamW parameter group at peak LR 0.0003 in both Muon runs.

The evaluator divides total NLL by the number of predicted characters in fixed validation windows. It recorded 11 values from step 0 to 5,000 at intervals of 500. The reported minimum is the lowest on that grid.

## Fixed endpoint and lowest observation

<!-- BEGIN checkpoint-selection -->
| Optimizer | Peak LR | Step-5,000 validation NLL | Minimum observed validation NLL | Step of minimum |
| --- | ---: | ---: | ---: | ---: |
| AdamW | 0.0003 | 3.982116 | 1.558731 | 1,000 |
| AdamW | 0.00015 | 3.778663 | 1.548005 | 1,000 |
| Muon | 0.01 | 4.077182 | 1.545063 | 500 |
| Muon | 0.005 | 4.159568 | 1.553349 | 500 |
| SGDM | 0.1 | 1.663497 | 1.515990 | 2,500 |
| SGDM | 0.05 | 1.534293 | 1.526429 | 4,000 |

A fixed 5,000-step rule selects **SGDM 0.05** from the six runs. Selecting the lowest observed validation NLL instead picks **SGDM 0.1 at step 2,500**.
<!-- END checkpoint-selection -->

The minimum-observed rule allows each run a different checkpoint, so it can favor a run whose validation NLL later rises.

The lower learning rates were evaluated after observing the first sweeps, and the same validation split informed the choices and their comparison. The best observed values are therefore validation results conditional on that search. All six runs used one seed. The run records lack an initial weight snapshot for verifying bitwise equality, and the SGDM 0.05 run had a small step-zero loss difference whose cause remains unverified.

The six archived validation trajectories in the packaged aggregate file provide the inputs for both selection rules. The [offline check](../README.md#reproduce-the-tables-offline) selects the last value and minimum anew for each trajectory.
