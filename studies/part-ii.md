# Part II · One successful response versus four-draw coverage

[Study overview and scores](../README.md)

## Training and scoring protocol

Both LoRA adapters started from Qwen3-1.7B and used the same 160 math problems and training seed 42. SFT learned from fixed, pre-generated Qwen3-4B-Instruct-2507 answers. OPD generated continuations from the student and used the frozen teacher's top-128 token supervision on those student prefixes. Both adapters used rank 16 and alpha 32. SFT ran 64 updates with an effective batch of eight. OPD ran 160 updates with one rollout per update. The course framework used PEFT and TRL for adapter training and vLLM for evaluation. Differences in supervision, training exposure and update budget limit the comparison to these two configurations.

Each adapter produced four draws per question on 500 MATH-500 problems and 541 IFEval prompts. MATH-500 success requires a final boxed answer accepted by Math-Verify. IFEval strict prompt-level success requires one response to satisfy every instruction. The evaluation samples the adapters in non-thinking mode.

For a question with `c` passes among `n` draws, pass@k is `1 − comb(n − c, k) / comb(n, k)`, using zero combinations when fewer than `k` draws fail. The estimate averages the question-level values. Here every question has `n = 4`, so the resulting subset denominators for k = 1, 2 and 4 are 2,000, 3,000 and 500 for MATH-500 and 2,164, 3,246 and 541 for IFEval. At k = 4 each question contributes a single subset, making pass@4 its observed coverage rate across the panel.

## IFEval counts

<!-- BEGIN ifeval-counts -->
| Training | Successful responses | Successful pairs | Covered prompts | C − U |
| --- | ---: | ---: | ---: | ---: |
| SFT | 1,467 / 2,164 | 2,382 / 3,246 | 418 / 541 | 1,049 |
| OPD | 1,487 / 2,164 | 2,404 / 3,246 | 417 / 541 | 1,070 |

OPD − SFT at pass@1, pass@2 and pass@4 is **+0.9242, +0.6778, -0.1848 percentage points**, calculated from the exact fractions before display rounding. For IFEval, `C = successful responses` and `U = covered prompts`. Count one success per covered prompt. The remaining `C − U` successes can only come from prompts with multiple passes. Across the two totals, `ΔC = ΔU + Δ(C − U)` gives **20 = -1 + 21**.
<!-- END ifeval-counts -->

The successful pairs column counts two-draw subsets with at least one passing response. The totals describe each adapter on its own. Identifying which prompts changed coverage would require matched prompt-level outcomes.

## Evaluation engine exit messages

The run log contained two unexpected vLLM engine-core exits in IFEval evaluation. The evaluation proceeded to a scoring-complete marker for each run, the overall report completed and both the launcher and log capture returned zero. The saved score audit records complete draw slots for the two evaluated adapters, with 2,164 scored responses per adapter on IFEval. A separate aggregate check reproduced the metrics from the completed scoring outputs. The completion markers, full score coverage and matching aggregates justified retaining this batch. The engine exit messages alone do not establish a root cause.

## Offline evidence

The shipped subset counts were recovered from two high-precision aggregate records using the fixed combinatorial denominators. Each rate identifies a unique compatible integer at source precision. [The offline check](../README.md#reproduce-the-tables-offline) validates those counts and recomputes the tables and differences.
