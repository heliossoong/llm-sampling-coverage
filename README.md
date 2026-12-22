# How Evaluation Choices Shape Language Model Results

<!-- BEGIN post-training -->
On IFEval, on-policy distillation (OPD) scored higher at pass@1 and pass@2 than supervised fine-tuning (SFT). At four draws, OPD covered **417/541** prompts and SFT covered **418/541**, even though OPD produced **1,487** successful responses versus **1,467** for SFT from 2,164 attempts each. On MATH-500, OPD scored higher at all three sampling budgets. I trained both Qwen3-1.7B LoRA adapters on the same 160 math problems using the course framework. Supervision and update budgets differed, so these results apply to the two configurations tested.

| Benchmark | Training | pass@1 | pass@2 | pass@4 |
| --- | --- | ---: | ---: | ---: |
| MATH-500 | SFT | 73.65% | 81.67% | 87.40% |
| MATH-500 | OPD | 76.40% | 84.07% | 89.20% |
| IFEval | SFT | 67.79% | 73.38% | 77.26% |
| IFEval | OPD | 68.72% | 74.06% | 77.08% |
<!-- END post-training -->

Each question had four sampled responses per adapter. The IFEval grading rule requires a response to satisfy **all** instructions in its prompt. Pass@k estimates the chance that a size-k subset contains a passing response, with equal weight per question.

## Studies

1. [Part II · SFT and on-policy distillation](studies/part-ii.md) explains how successful responses and covered prompts count different outcomes.
2. [Part III · GRPO training and sampled coverage](studies/part-iii.md) checks the training signal in four-response reward groups and the reach of a single trained adapter at eight draws.
3. [Part I · Optimizer and checkpoint selection](studies/part-i.md) compares six runs under a fixed endpoint and a minimum-observed-NLL selection rule.

## Failure and limits

Two engine-core exit messages appeared during the Part II IFEval evaluation. [The run check](studies/part-ii.md#evaluation-engine-exit-messages) records completion and output checks and the reason the batch was retained. Part III reports a training trace and coverage for one trained adapter. Its eight-draw coverage assumes an oracle can recognize a correct candidate. Part I uses one training seed and reuses validation observations for selection. The three studies use separate protocols.

## Reproduce the tables offline

Run these commands from this directory with Python 3.10 or later.

```sh
python3 -B reproduce.py --counts
python3 -B -m unittest discover -s tests -p 'test_*.py'
```

The first command compares six generated blocks with the [measured aggregates](data/measured.json) and prints exact subset fractions and Part II differences.

- README — Part II findings and main table.
- Part II — IFEval counts and differences.
- Part III — reward groups, post-training coverage, and generation costs, each in its own block.
- Part I — checkpoint selection.

Protocol text is reviewed against the experiment sources. The [synthetic example](examples/synthetic_coverage.py) and tests verify the formula by enumeration and illustrate why coverage can exceed the accuracy of an actual answer-selection rule. These checks run without network access or model weights. Full retraining, generation and answer grading require the original experiment inputs and runtime.

## References

These three individual studies were conducted for DDA5001 Machine Learning at CUHK-Shenzhen, using its training and evaluation frameworks. The Part I scaffold carries Andrej Karpathy's 2022 MIT copyright notice. The Part II course materials credit the Google IFEval grader and the Hendrycks et al. MATH benchmark. See the source cards for the model and dataset terms. This repository contains numerical summaries and standard-library verification code.

- Methods and metric. [LoRA](https://arxiv.org/abs/2106.09685), [DeepSeekMath and GRPO](https://arxiv.org/abs/2402.03300), [pass@k estimator](https://arxiv.org/abs/2107.03374).
- Models. [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). Both cards specify Apache 2.0.
- Evaluation. [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), [IFEval paper](https://arxiv.org/abs/2311.07911) and [dataset](https://huggingface.co/datasets/google/IFEval) (Apache 2.0), AIME [2024](https://huggingface.co/datasets/HuggingFaceH4/aime_2024), [2025](https://huggingface.co/datasets/MathArena/aime_2025) and [2026](https://huggingface.co/datasets/MathArena/aime_2026) (the 2025 and 2026 cards specify CC BY-NC-SA 4.0).
- GRPO training data. [DeepScaleR Preview](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset) (MIT).
