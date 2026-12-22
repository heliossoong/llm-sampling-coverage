import io
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from itertools import combinations, product

from examples.synthetic_coverage import main, pass_at_k, subset_successes


class SyntheticCoverageTests(unittest.TestCase):
    def test_formula_matches_all_binary_configurations_through_eight_draws(self):
        for n in range(1, 9):
            for labels in product((0, 1), repeat=n):
                for k in range(1, n + 1):
                    actual = sum(any(draws) for draws in combinations(labels, k))
                    self.assertEqual(subset_successes(n, sum(labels), k), actual)

    def test_questions_are_weighted_equally(self):
        self.assertEqual(pass_at_k([(1, 1, 0, 0), (0, 0)], 1), Fraction(1, 4))

    def test_equal_marginals_allow_different_matching(self):
        a = [(1, 0), (1, 0), (0, 0), (0, 0)]
        same = a
        changed = a[2:] + a[:2]
        for k in (1, 2):
            self.assertEqual(pass_at_k(a, k), pass_at_k(same, k))
            self.assertEqual(pass_at_k(a, k), pass_at_k(changed, k))
        self.assertEqual(sum(any(x) != any(y) for x, y in zip(a, same)), 0)
        self.assertEqual(sum(any(x) != any(y) for x, y in zip(a, changed)), 4)

    def test_displayed_synthetic_counterexamples(self):
        output = io.StringIO()
        with redirect_stdout(output):
            main()
        text = output.getvalue()
        self.assertIn("Synthetic example", text)
        self.assertIn("Diffuse: pass@1 = 1/4, pass@4 = 1", text)
        self.assertIn("Concentrated: pass@1 = 1/4, pass@4 = 1/2", text)
        self.assertIn("oracle hit = True, vote hit = False", text)
