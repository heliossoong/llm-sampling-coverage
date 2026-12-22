# Part III · GRPO reward groups and eight-draw coverage

[Study overview](../README.md)

## Training setup

The run adapted Qwen3-4B-Instruct-2507 with LoRA GRPO in verl, with vLLM generating training rollouts. It used one pass through 128 prepared DeepScaleR problems, one prompt per update and four responses per prompt. Preparation screened lexical overlap with the evaluation panels. Each response received a binary reward from the final boxed answer and Math-Verify. The scorer measures final-answer correctness.

| Setting | Value |
| --- | --- |
| LoRA rank / alpha | 16 / 32 |
| Precision and actor strategy | BF16, FSDP2 on one GPU |
| Learning rate | 3e-6 |
| Group size and training steps | 4 responses, 128 updates |
| Prompt / response token limits | 512 / 3,072 |
| Rollout sampling | Temperature 0.7, top-p 0.8, top-k 20 |
| KL term | Low-variance KL loss with coefficient 0.001 on the actor |

## Where the training signal came from

<!-- BEGIN reward-groups -->
| Reward-1 answers in a group of four | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Steps | 22 | 10 | 15 | 31 | 50 |

Across 128 updates and 512 responses, 333 responses received reward 1. There were **56 mixed-reward groups** and **72 same-reward groups**. Within the same-reward groups, 72/72 had zero logged advantage extrema and 72/72 had zero logged policy loss. 69/72 logged nonzero KL loss, 69/72 logged positive gradient norm, and **69/72** logged both.
<!-- END reward-groups -->

GRPO centers rewards within each prompt group. If all four rewards agree, reward centering gives zero relative advantage, including for a group in which all answers are correct. The policy loss uses that relative signal. This run applied KL regularization in the actor loss, outside the reward. The logged gradient norm is a property of the update and does not isolate a loss component. The counts above are retrospective summaries of scalars recorded during the 128 training updates, joined to the reward groups by step. They describe the trajectory and were unavailable as a summary when the training settings were selected.

## Coverage after training

<!-- BEGIN grpo-coverage -->
| Benchmark | Prompts | pass@1 | pass@4 | pass@8 | Eight-draw coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| MATH-500 | 500 | 87.550% | 92.626% | 94.000% | 470/500 |
| AIME | 90 | 30.972% | 42.206% | 46.667% | 42/90 |
<!-- END grpo-coverage -->

The trained adapter generated eight draws for each of 500 MATH-500 questions and 90 AIME questions, with 30 each from 2024, 2025 and 2026. Each problem has equal weight. All quality columns use all eight slots to estimate pass@k for a k-element subset. For k = 1, 4 and 8, the subset denominators are 4,000, 35,000 and 500 for MATH-500 and 720, 6,300 and 90 for AIME. As in Part II, the subset counts are integer reconstructions from corroborated high-precision aggregate rates and known denominators. Evaluation used temperature 0.7, top-p 0.8, top-k 20, a 4,096-token generation cap and the recorded sampling seed 42.

At k = 8 an oracle can select a correct answer for every question with at least one accepted draw. In use, a vote, verifier or reranker would have to choose from the generated candidates. This run measures coverage without evaluating any of those selection rules. The results describe this trained adapter on these panels.

## Recorded cost

<!-- BEGIN generation-time -->
Training wall time was **4,680 s**.

| Benchmark | Prompts per draw | Draw 0 output tokens | Draw 0 generation (s) | Draws 0–7 generation (s) |
| --- | ---: | ---: | ---: | ---: |
| MATH-500 | 500 | 634,890 | 243.25 | 1,927.38 |
| AIME | 90 | 320,559 | 196.50 | 1,582.64 |
<!-- END generation-time -->

Training time runs from the trainer launch through its exit and excludes the later adapter export. Evaluation generation time surrounds the batch generation call and excludes engine setup, warm-up, scoring and file writes. Draw 0 is the first batch on each panel. For AIME, each time and token figure sums its three year-specific batches within the specified draw range. Draw 0 tokens count generated output only. The eight-draw time sums the generation calls in slots 0 through 7. The token column covers draw 0 only, whereas quality uses all eight slots.
