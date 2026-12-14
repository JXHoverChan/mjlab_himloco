"""Numerical target and complete-population acceptance; standard library only."""
import copy
import unittest
from src.experiment_control.paper_tracking_goal import assess_cells


class PaperGoalTests(unittest.TestCase):
    def setUp(self):
        self.contract = {"tracking_targets": [
            {"condition": "a", "metric": "linear_error", "unit": "m/s", "maximum_error": .09},
            {"condition": "a", "metric": "angular_error", "unit": "rad/s", "maximum_error": .08}],
            "macro_maximum": {"linear_error": .09, "angular_error": .08},
            "survival_minimum": {"each_condition": .99, "overall": .995}}
        self.cells = [{"condition": "a", "metric": m, "unit": u, "error": e,
                       "trials": 1000, "measured_trials": 1000}
                      for m, u, e in [("linear_error", "m/s", .08), ("angular_error", "rad/s", .07)]]
        self.survival = {"a": {"trials": 1000, "survivors": 999}}

    def assess(self):
        return assess_cells(self.contract, self.cells, self.survival)

    def test_clean_pass_is_not_formal_goal_completion(self):
        result = self.assess()
        self.assertTrue(result["numerical_thresholds_passed"])
        self.assertFalse(result["formal_goal_complete"])
        self.assertEqual(result["total_trials"], 1000)  # combined metrics do not double count episodes

    def test_boundary_inclusive(self):
        self.cells[0]["error"] = .09
        self.assertTrue(self.assess()["numerical_thresholds_passed"])

    def test_one_bad_cell_fails_despite_good_angular_error(self):
        self.cells[0]["error"] = .1
        self.assertFalse(self.assess()["numerical_thresholds_passed"])

    def test_failure_counts_cannot_be_hidden_by_low_error(self):
        self.survival["a"]["survivors"] = 994
        self.assertFalse(self.assess()["numerical_thresholds_passed"])

    def test_incomplete_or_duplicate_cells_rejected(self):
        for cells in [self.cells[:1], self.cells + self.cells[:1]]:
            with self.subTest(cells=cells), self.assertRaises(ValueError):
                assess_cells(self.contract, cells, self.survival)

    def test_missing_measured_trials_rejected(self):
        self.cells[0]["measured_trials"] = 999
        with self.assertRaises(ValueError):
            self.assess()

    def test_nonfinite_and_negative_rejected(self):
        for value in [float("nan"), float("inf"), -.1, True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                cells = copy.deepcopy(self.cells)
                cells[0]["error"] = value
                assess_cells(self.contract, cells, self.survival)

    def test_population_and_unit_mismatch_rejected(self):
        self.survival["a"]["trials"] = 1001
        with self.assertRaises(ValueError):
            self.assess()
        self.survival["a"]["trials"] = 1000
        self.cells[0]["unit"] = "rad/s"
        with self.assertRaises(ValueError):
            self.assess()

    def test_missing_or_extra_survival_conditions_rejected(self):
        for survival in [{}, {**self.survival,"other": {"trials": 1000,"survivors": 1000}}]:
            with self.subTest(survival=survival), self.assertRaises(ValueError):
                assess_cells(self.contract, self.cells, survival)


if __name__ == "__main__":
    unittest.main()
