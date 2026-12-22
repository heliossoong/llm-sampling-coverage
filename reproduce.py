"""Check the reported empirical tables using only the packaged aggregates."""

import argparse
import json
from decimal import Decimal
from fractions import Fraction
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PART_II = {"MATH-500": 500, "IFEval": 541}
PART_III = {"MATH-500": 500, "AIME": 90}
LEARNING_RATES = {
    "AdamW": {"0.0003", "0.00015"},
    "Muon": {"0.01", "0.005"},
    "SGDM": {"0.1", "0.05"},
}
BLOCKS = {
    "README.md": ("post-training",),
    "studies/part-ii.md": ("ifeval-counts",),
    "studies/part-iii.md": ("reward-groups", "grpo-coverage", "generation-time"),
    "studies/part-i.md": ("checkpoint-selection",),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(value, expected, label):
    require(isinstance(value, dict), f"{label}: expected an object")
    expected = set(expected)
    missing = sorted(expected - value.keys())
    extra = sorted(value.keys() - expected)
    require(not missing and not extra, f"{label}: missing fields {missing}; unexpected fields {extra}")


def unique_object(pairs):
    value = dict(pairs)
    require(len(value) == len(pairs), "duplicate JSON field")
    return value


def integer(value, minimum, maximum, label):
    require(type(value) is int and minimum <= value <= maximum, f"{label}: integer out of range")
    return value


def positive_decimal(value, label):
    require(isinstance(value, str), f"{label}: expected a decimal string")
    number = Decimal(value)
    require(number.is_finite() and number > 0, f"{label}: expected a finite positive decimal")
    return number


def coverage(row, questions, draws, budgets, label):
    fields(row, ("questions", "draws", "subsets"), label)
    integer(row["questions"], questions, questions, f"{label}: question denominator")
    integer(row["draws"], draws, draws, f"{label}: draws per question")
    fields(row["subsets"], map(str, budgets), f"{label}: sampling budgets")
    rates = {}
    for k in budgets:
        record = row["subsets"][str(k)]
        fields(record, ("successes", "total"), f"{label} pass@{k}")
        total = questions * comb(draws, k)
        integer(record["total"], total, total, f"{label} pass@{k}: subset denominator")
        count = integer(record["successes"], 0, total, f"{label} pass@{k}: successes")
        rates[k] = Fraction(count, total)
    require(list(rates.values()) == sorted(rates.values()), f"{label}: pass@k must be monotone")
    require(rates[draws] <= draws * rates[1], f"{label}: coverage exceeds successful responses")
    return rates


def post_training(data):
    fields(data, PART_II, "Part II")
    rates = {}
    for task, questions in PART_II.items():
        arms = data[task]
        fields(arms, ("SFT", "OPD"), task)
        rates[task] = {
            arm: coverage(arms[arm], questions, 4, (1, 2, 4), f"{task}/{arm}")
            for arm in ("SFT", "OPD")
        }
    return rates


def grpo(data):
    fields(data, ("training_seconds", "groups_by_reward_ones", "same_reward_checks",
                  "evaluation", "generation"), "Part III")
    integer(data["training_seconds"], 1, 10**7, "training seconds")
    bins = data["groups_by_reward_ones"]
    require(isinstance(bins, list) and len(bins) == 5, "expected five reward-count bins")
    require(sum(integer(n, 0, 128, "reward groups") for n in bins) == 128, "expected 128 groups")
    equal = bins[0] + bins[4]
    checks = data["same_reward_checks"]
    fields(checks, ("zero_advantages", "zero_policy_loss", "nonzero_kl_loss",
                    "positive_gradient_norm", "both"), "same-reward checks")
    for key, count in checks.items():
        integer(count, 0, equal, key)
    kl, grad = checks["nonzero_kl_loss"], checks["positive_gradient_norm"]
    require(max(0, kl + grad - equal) <= checks["both"] <= min(kl, grad),
            "inconsistent joint log count")
    fields(data["evaluation"], PART_III, "GRPO evaluation")
    fields(data["generation"], PART_III, "GRPO generation")
    rates = {}
    for task, questions in PART_III.items():
        rates[task] = coverage(data["evaluation"][task], questions, 8, (1, 4, 8), task)
        cost = data["generation"][task]
        fields(cost, ("draw0_tokens", "draw0_seconds", "draw0_to_7_seconds"), f"{task} cost")
        integer(cost["draw0_tokens"], 1, questions * 4096, f"{task} draw 0 tokens")
        first = positive_decimal(cost["draw0_seconds"], f"{task} draw 0 seconds")
        total = positive_decimal(cost["draw0_to_7_seconds"], f"{task} draw 0–7 seconds")
        require(first < total, f"{task}: first-batch time must be below the eight-draw sum")
    return rates


def checkpoints(data):
    fields(data, ("steps", "runs"), "Part I")
    steps = data["steps"]
    require(isinstance(steps, list) and all(type(step) is int for step in steps)
            and steps == list(range(0, 5001, 500)), "expected full step grid 0, 500, …, 5000")
    runs = data["runs"]
    require(isinstance(runs, list) and len(runs) == 6, "expected six runs")
    seen = set()
    results = []
    for run in runs:
        fields(run, ("optimizer", "peak_lr", "validation_nll"), "optimizer run")
        optimizer, lr = run["optimizer"], run["peak_lr"]
        require(isinstance(optimizer, str) and isinstance(lr, str)
                and lr in LEARNING_RATES.get(optimizer, set()), "unexpected optimizer or peak LR")
        require((optimizer, lr) not in seen, "duplicate optimizer / peak LR")
        seen.add((optimizer, lr))
        curve = run["validation_nll"]
        require(isinstance(curve, list) and len(curve) == len(steps), "incomplete validation trajectory")
        curve = [positive_decimal(value, "validation NLL") for value in curve]
        best = min(curve)
        results.append((optimizer, lr, curve[-1], best, steps[curve.index(best)]))
    return results


def percent(rate, places):
    return f"{as_decimal(rate) * 100:.{places}f}%"


def as_decimal(rate):
    return Decimal(rate.numerator) / Decimal(rate.denominator)


def markdown(headers, rows, numeric_from):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    alignment = ["---" if i < numeric_from else "---:" for i in range(len(headers))]
    return "\n".join([line(headers), line(alignment), *(line(row) for row in rows)])


def ii_blocks(data, rates):
    table = markdown(
        ("Benchmark", "Training", "pass@1", "pass@2", "pass@4"),
        ([task, arm, *(percent(value, 2) for value in by_k.values())]
         for task, arms in rates.items() for arm, by_k in arms.items()),
        2,
    )
    counts = {}
    for arm in ("SFT", "OPD"):
        s = data["IFEval"][arm]["subsets"]
        counts[arm] = (s["1"]["successes"], s["1"]["total"], s["4"]["successes"])
    sft_c, attempts, sft_u = counts["SFT"]
    opd_c, _, opd_u = counts["OPD"]
    deltas = [rates["IFEval"]["OPD"][k] - rates["IFEval"]["SFT"][k] for k in (1, 2, 4)]
    require(deltas[0] > 0 and deltas[1] > 0 and deltas[2] < 0,
            "IFEval ordering no longer matches the study text")
    math = rates["MATH-500"]
    require(all(math["OPD"][k] > math["SFT"][k] for k in math["SFT"]),
            "MATH-500 ordering no longer matches the study text")
    delta_text = ", ".join(f"{as_decimal(delta) * 100:+.4f}" for delta in deltas)
    rows = []
    for arm, (c, _, u) in counts.items():
        subsets = data["IFEval"][arm]["subsets"]
        fractions = [f'{record["successes"]:,} / {record["total"]:,}' for record in (subsets[key] for key in ("1", "2", "4"))]
        rows.append((arm, *fractions, f"{c - u:,}"))
    counts_table = markdown(("Training", "Successful responses", "Successful pairs",
                             "Covered prompts", "C − U"), rows, 1)
    return {
        "post-training": (
            f"On IFEval, on-policy distillation (OPD) scored higher at pass@1 and pass@2 than "
            f"supervised fine-tuning (SFT). At four draws, OPD covered **{opd_u}/541** prompts "
            f"and SFT covered **{sft_u}/541**, even though OPD produced **{opd_c:,}** successful "
            f"responses versus **{sft_c:,}** for SFT from {attempts:,} attempts each. "
            f"On MATH-500, OPD scored higher at all three sampling budgets. "
            f"I trained both Qwen3-1.7B LoRA adapters on the same 160 math problems using the course framework. "
            f"Supervision and update budgets differed, so these results apply to the two configurations tested.\n\n{table}"
        ),
        "ifeval-counts": (
            f"{counts_table}\n\n"
            f"OPD − SFT at pass@1, pass@2 and pass@4 is **{delta_text} percentage points**, "
            f"calculated from the exact fractions before display rounding. For IFEval, "
            f"`C = successful responses` and `U = covered prompts`. Count one success per "
            f"covered prompt. The remaining `C − U` successes can only come from prompts "
            f"with multiple passes. Across the two totals, `ΔC = ΔU + Δ(C − U)` gives "
            f"**{opd_c - sft_c:d} = {opd_u - sft_u:d} + "
            f"{(opd_c - opd_u) - (sft_c - sft_u):d}**."
        ),
    }


def iii_blocks(data, rates):
    bins = data["groups_by_reward_ones"]
    same = bins[0] + bins[4]
    checks = data["same_reward_checks"]
    ones = sum(count * groups for count, groups in enumerate(bins))
    group_table = markdown(("Reward-1 answers in a group of four", *range(5)), [("Steps", *bins)], 1)
    quality = markdown(
        ("Benchmark", "Prompts", "pass@1", "pass@4", "pass@8", "Eight-draw coverage"),
        [(task, n, *(percent(value, 3) for value in rates[task].values()),
          f"{data['evaluation'][task]['subsets']['8']['successes']}/{n}")
         for task, n in PART_III.items()],
        1,
    )
    timing = markdown(
        ("Benchmark", "Prompts per draw", "Draw 0 output tokens", "Draw 0 generation (s)",
         "Draws 0–7 generation (s)"),
        [(task, n, f"{cost['draw0_tokens']:,}", f"{Decimal(cost['draw0_seconds']):,.2f}",
          f"{Decimal(cost['draw0_to_7_seconds']):,.2f}")
         for task, n in PART_III.items() for cost in [data["generation"][task]]],
        1,
    )
    return {
        "reward-groups": (
            f"{group_table}\n\n"
            f"Across 128 updates and 512 responses, {ones} responses received reward 1. "
            f"There were **{128 - same} mixed-reward groups** and **{same} same-reward groups**. "
            f"Within the same-reward groups, {checks['zero_advantages']}/{same} had zero "
            f"logged advantage extrema and {checks['zero_policy_loss']}/{same} had zero "
            f"logged policy loss. {checks['nonzero_kl_loss']}/{same} logged nonzero KL loss, "
            f"{checks['positive_gradient_norm']}/{same} logged positive gradient norm, "
            f"and **{checks['both']}/{same}** logged both."
        ),
        "grpo-coverage": quality,
        "generation-time": f"Training wall time was **{data['training_seconds']:,} s**.\n\n{timing}",
    }


def i_block(results):
    table = markdown(
        ("Optimizer", "Peak LR", "Step-5,000 validation NLL", "Minimum observed validation NLL",
         "Step of minimum"),
        [(opt, lr, f"{end:.6f}", f"{best:.6f}", f"{step:,}")
         for opt, lr, end, best, step in results],
        1,
    )
    at_endpoint = min(results, key=lambda row: row[2])
    at_minimum = min(results, key=lambda row: row[3])
    return (
        f"{table}\n\nA fixed 5,000-step rule selects **{at_endpoint[0]} {at_endpoint[1]}** "
        f"from the six runs. Selecting the lowest observed validation NLL instead picks "
        f"**{at_minimum[0]} {at_minimum[1]} at step {at_minimum[4]:,}**."
    )


def load(path):
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    fields(value, ("type", "provenance", "part_i", "part_ii", "part_iii"), "measured data")
    require(value["type"] == "measured_aggregates", "expected measured_aggregates input")
    provenance = value["provenance"]
    fields(provenance, ("recorded_validation", "training_log_summary",
                        "reconstructed_subset_counts", "synthetic_example"), "provenance")
    for key, note in provenance.items():
        require(isinstance(note, str) and note.strip(), f"provenance.{key}: expected nonempty text")
    return value


def render(data):
    ii, iii, i = (data[key] for key in ("part_ii", "part_iii", "part_i"))
    return {**ii_blocks(ii, post_training(ii)), **iii_blocks(iii, grpo(iii)),
            "checkpoint-selection": i_block(checkpoints(i))}


def update_block(text, key, content):
    start, end = (f"<!-- BEGIN {key} -->", f"<!-- END {key} -->")
    require(text.count(start) == text.count(end) == 1, f"{key}: missing or duplicate markers")
    prefix, tail = text.split(start)
    _, suffix = tail.split(end)
    return f"{prefix}{start}\n{content}\n{end}{suffix}"


def check_documents(root, blocks, write=False):
    changes = {}
    for file, keys in BLOCKS.items():
        path = root / file
        original = path.read_text(encoding="utf-8")
        updated = original
        for key in keys:
            updated = update_block(updated, key, blocks[key])
        if updated != original:
            changes[path] = updated
    if write:
        for path, updated in changes.items():
            path.write_text(updated, encoding="utf-8")
    elif changes:
        raise ValueError("table or result text drift: " + ", ".join(path.name for path in changes))


def exact_counts(data):
    for section, tasks in (("Part II", post_training(data["part_ii"])),
                           ("Part III", grpo(data["part_iii"]))):
        for task, record in tasks.items():
            if section == "Part II":
                series = record
                rows = data["part_ii"][task]
            else:
                series = {"GRPO": record}
                rows = {"GRPO": data["part_iii"]["evaluation"][task]}
            for arm, rates in series.items():
                for k in rates:
                    count = rows[arm]["subsets"][str(k)]
                    print(f"{section} | {task} | {arm} | pass@{k} | {count['successes']}/{count['total']}")
            if section == "Part II":
                for k in record["OPD"]:
                    delta = 100 * (record["OPD"][k] - record["SFT"][k])
                    print(f"{section} | {task} | OPD − SFT | pass@{k} | {delta} percentage points")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="refresh the marked Markdown blocks")
    mode.add_argument("--counts", action="store_true", help="also show exact fractions and differences")
    args = parser.parse_args()
    try:
        data = load(ROOT / "data/measured.json")
        check_documents(ROOT, render(data), write=args.write)
        if args.counts:
            exact_counts(data)
    except (OSError, ValueError, ArithmeticError) as error:
        parser.exit(1, f"Verification failed: {error}\n")
    print(f"Verified {sum(map(len, BLOCKS.values()))} measured result blocks across {len(BLOCKS)} documents.")


if __name__ == "__main__":
    main()
