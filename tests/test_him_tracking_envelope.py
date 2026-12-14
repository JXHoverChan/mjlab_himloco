import unittest

from scripts.audit_him_tracking_envelope import require_matching_layout, summarize_layout


class TrackingEnvelopeTest(unittest.TestCase):
    def test_optimistic_choices_cannot_be_counted_as_one_passing_policy(self):
        contract = {
            "tracking_targets": [
                {"condition": "linear", "metric": "linear_error", "maximum_error": .1},
                {"condition": "combined", "metric": "linear_error", "maximum_error": .1},
                {"condition": "combined", "metric": "angular_error", "maximum_error": .1},
            ],
            "macro_maximum": {"linear_error": .1, "angular_error": .1},
            "survival_minimum": {"each_condition": .99, "overall": .995},
        }

        def observation(label, errors, surv):
            return {
                "cell_checks": [dict(t, error=x, maximum=t["maximum_error"], passed=x <= t["maximum_error"])
                                for t, x in zip(contract["tracking_targets"], errors, strict=True)],
                "survival_checks": [{"condition": k, "survival": v} for k, v in zip(("linear", "combined"), surv)],
                "total_trials": 1024, "checkpoint": {"sha256": label}, "directory": label,
                "overall_survival": sum(surv) / len(surv), "macro": {},
            }

        outcome = summarize_layout({
            "A": observation("a", (.1, .09, .15), (1., 1.)),
            "B": observation("b", (.15, .3, .08), (1., .98)),
        }, {"linear": "linear", "combined": "combined"}, contract)
        self.assertAlmostEqual(outcome["optimistic_macro_error"]["linear_error"], .095)
        self.assertAlmostEqual(outcome["optimistic_macro_error"]["angular_error"], .08)
        self.assertEqual(outcome["optimistic_overall_survival"], 1.)
        self.assertEqual(outcome["condition_support"]["linear"]["jointly_feasible_policies"], ["A"])
        self.assertEqual(outcome["condition_support"]["combined"]["jointly_feasible_policies"], [])
        self.assertAlmostEqual(outcome["policies"]["B"]["linear_error_headroom"]["combined"]
                               ["macro_if_only_this_mode_met_cell_limits_m_s"], .125)

    def test_equal_protocol_is_not_enough_if_one_trial_differs(self):
        meta = dict(protocol_sha256="p", execution_sha256="e", compiled_physics="b", epte_contract="f",
                    protocol={"conditions": [{"name": "linear", "velocity_type": "linear"}]})
        run = {"manifest": meta, "identities": (("linear", 0, 0, 1, "slope", "reset-a", "cmd"),)}
        wrong = dict(run, identities=(("linear", 0, 0, 1, "slope", "reset-b", "cmd"),))
        self.assertEqual(require_matching_layout({"A": run, "B": run}), {"linear": "linear"})
        with self.assertRaisesRegex(ValueError, "different trial"):
            require_matching_layout({"A": run, "B": wrong})
        with self.assertRaisesRegex(ValueError, "different compiled_physics"):
            require_matching_layout({"A": run, "B": dict(run, manifest=dict(meta, compiled_physics="different"))})


if __name__ == "__main__":
    unittest.main()
