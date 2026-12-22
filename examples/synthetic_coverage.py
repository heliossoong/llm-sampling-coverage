"""Synthetic draw labels for checking subset counting and answer selection."""

from collections import Counter
from fractions import Fraction
from math import comb


def subset_successes(n, c, k):
    """Count size-k subsets containing at least one success."""
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("expected 1 <= k <= n and 0 <= c <= n")
    return comb(n, k) - comb(n - c, k)


def pass_at_k(rows, k):
    estimates = [
        Fraction(subset_successes(len(row), sum(row), k), comb(len(row), k))
        for row in rows
    ]
    return sum(estimates, Fraction()) / len(estimates)


def main():
    # Both configurations produce four successes, distributed differently.
    diffuse = [(1, 0, 0, 0)] * 4
    concentrated = [(1, 1, 0, 0)] * 2 + [(0, 0, 0, 0)] * 2
    answers = ("mint", "amber", "amber", "amber")
    correct = "mint"
    vote = Counter(answers).most_common(1)[0][0]
    print("Synthetic example")
    for label, rows in (("Diffuse", diffuse), ("Concentrated", concentrated)):
        print(f"{label}: pass@1 = {pass_at_k(rows, 1)}, pass@4 = {pass_at_k(rows, 4)}")
    print(f"One synthetic prompt: oracle hit = {correct in answers}, vote hit = {vote == correct}")


if __name__ == "__main__":
    main()
