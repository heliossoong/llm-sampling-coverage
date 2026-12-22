import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path

import reproduce


class MeasuredTablesTests(unittest.TestCase):
    def setUp(self):
        self.data = reproduce.load(reproduce.ROOT / "data/measured.json")

    def test_frozen_documents_match_aggregates(self):
        reproduce.check_documents(reproduce.ROOT, reproduce.render(self.data))

    def test_ifeval_deltas_use_exact_fractions(self):
        arms = reproduce.post_training(self.data["part_ii"])["IFEval"]
        self.assertEqual(arms["OPD"][1] - arms["SFT"][1], Fraction(20, 2164))
        self.assertEqual(arms["OPD"][2] - arms["SFT"][2], Fraction(22, 3246))
        self.assertEqual(arms["OPD"][4] - arms["SFT"][4], Fraction(-1, 541))

    def test_pass_at_one_is_not_conflated_with_coverage(self):
        output = io.StringIO()
        with redirect_stdout(output):
            reproduce.exact_counts(self.data)
        self.assertIn("Part II | IFEval | OPD | pass@1 | 1487/2164", output.getvalue())
        self.assertIn("Part II | IFEval | OPD | pass@4 | 417/541", output.getvalue())
        self.assertIn("Part III | AIME | GRPO | pass@4 | 2659/6300", output.getvalue())

    def test_checkpoint_rules_select_different_runs(self):
        results = reproduce.checkpoints(self.data["part_i"])
        self.assertEqual(min(results, key=lambda row: row[2])[:2], ("SGDM", "0.05"))
        self.assertEqual(min(results, key=lambda row: row[3])[:2], ("SGDM", "0.1"))

    def test_wrong_denominators_fail(self):
        cases = (
            (("part_ii", "IFEval", "OPD", "questions"), 540),
            (("part_ii", "IFEval", "OPD", "subsets", "2", "total"), 2164),
            (("part_iii", "evaluation", "AIME", "draws"), 4),
        )
        for keys, replacement in cases:
            with self.subTest(keys=keys):
                altered = copy.deepcopy(self.data)
                target = altered
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = replacement
                with self.assertRaisesRegex(ValueError, "denominator|draws per question"):
                    reproduce.render(altered)

    def test_missing_budget_and_trajectory_point_fail(self):
        data = copy.deepcopy(self.data)
        del data["part_ii"]["IFEval"]["OPD"]["subsets"]["2"]
        with self.assertRaisesRegex(ValueError, "missing fields"):
            reproduce.render(data)
        self.data["part_i"]["runs"][0]["validation_nll"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete validation trajectory"):
            reproduce.render(self.data)

    def test_unknown_input_fields_fail_at_any_study_depth(self):
        for section in (
            lambda d: d["part_ii"]["IFEval"],
            lambda d: d["part_iii"]["evaluation"]["AIME"]["subsets"]["1"],
            lambda d: d["part_i"]["runs"][0],
        ):
            with self.subTest(section=section):
                altered = copy.deepcopy(self.data)
                section(altered)["extra_metric"] = 123  # Synthetic malformed field.
                with self.assertRaisesRegex(ValueError, "unexpected fields"):
                    reproduce.render(altered)

    def test_invalid_log_intersection_fails(self):
        self.data["part_iii"]["same_reward_checks"]["both"] = 1
        with self.assertRaisesRegex(ValueError, "inconsistent joint log count"):
            reproduce.render(self.data)

    def test_synthetic_data_cannot_be_loaded_as_measurements(self):
        self.data["type"] = "synthetic"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            path.write_text(json.dumps(self.data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected measured_aggregates"):
                reproduce.load(path)

    def test_extra_keys_fail_at_root_and_inside_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            for section in ("measured data", "provenance"):
                with self.subTest(section=section):
                    altered = copy.deepcopy(self.data)
                    target = altered if section == "measured data" else altered["provenance"]
                    target["extra_field"] = "synthetic"
                    path.write_text(json.dumps(altered), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, f"{section}: .*unexpected fields"):
                        reproduce.load(path)

    def test_document_drift_and_missing_markers_fail(self):
        blocks = reproduce.render(self.data)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for file in reproduce.BLOCKS:
                copy_path = root / file
                copy_path.parent.mkdir(parents=True, exist_ok=True)
                copy_path.write_bytes((reproduce.ROOT / file).read_bytes())
            readme = root / "README.md"
            good = readme.read_text(encoding="utf-8")
            readme.write_text(good.replace("73.65%", "73.66%"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "drift: README.md"):
                reproduce.check_documents(root, blocks)
            readme.write_text(good.replace("<!-- END post-training -->", ""), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing or duplicate markers"):
                reproduce.check_documents(root, blocks)
