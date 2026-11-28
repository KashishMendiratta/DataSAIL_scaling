"""Contracts for consuming DataSAIL's in-memory assignment result."""
import unittest
from unittest.mock import Mock

from src.datasail_adapter import assignments_from_result


class DataSAILAdapterTests(unittest.TestCase):
    def test_extracts_requested_technique_and_run(self):
        result = (
            {"C1e": [{"l1": "train"}, {"l1": "test"}]},
            {},
            {"C1e": [{("l1", "t1"): "train"}]},
        )
        assignments = assignments_from_result(result, "C1e", run=0)
        self.assertEqual(assignments.e_splits, {"l1": "train"})
        self.assertEqual(assignments.f_splits, {})
        self.assertEqual(assignments.interaction_splits, {("l1", "t1"): "train"})

    def test_rejects_missing_c1e_assignments(self):
        with self.assertRaisesRegex(ValueError, "no e-assignments"):
            assignments_from_result(({}, {}, {}), "C1e")

    def test_rejects_non_package_return_shape(self):
        with self.assertRaisesRegex(ValueError, "must return"):
            assignments_from_result({"C1e": []}, "C1e")

    def test_extracts_c1f_target_assignments(self):
        result = (None, {"C1f": [{"t1": "test"}]}, None)
        assignments = assignments_from_result(result, "C1f")
        self.assertEqual(assignments.f_splits, {"t1": "test"})

    def test_extracts_both_c2_entity_sides(self):
        result = ({"C2": [{"l1": "train"}]}, {"C2": [{"t1": "train"}]},
                  {"C2": [{("l1", "t1"): "train"}]})
        assignments = assignments_from_result(result, "C2")
        self.assertEqual(assignments.e_splits["l1"], "train")
        self.assertEqual(assignments.f_splits["t1"], "train")

    def test_run_c1e_uses_uniform_weights_when_omitted(self):
        returned = ({"C1e": [{"m1": "train", "m2": "test"}]}, {}, {})
        mocked = Mock(return_value=returned)
        from src.datasail_adapter import run_c1e

        result = run_c1e(
            {"m1": "CCO", "m2": "CCN"},
            splits={"train": 0.8, "test": 0.2},
            clusters=2, max_sec=10, threads=1, _datasail=mocked,
        )

        self.assertEqual(result.e_splits["m2"], "test")
        self.assertEqual(mocked.call_args.kwargs["e_data"], {"m1": "CCO", "m2": "CCN"})
        self.assertEqual(mocked.call_args.kwargs["e_weights"], {"m1": 1.0, "m2": 1.0})
        self.assertNotIn("output", mocked.call_args.kwargs)

    def test_run_c1e_rejects_mismatched_weight_ids(self):
        from src.datasail_adapter import run_c1e

        with self.assertRaisesRegex(ValueError, "exactly the same IDs"):
            run_c1e(
                {"m1": "CCO", "m2": "CCN"}, {"m1": 1.0},
                splits={"train": 0.8, "test": 0.2},
                clusters=2, max_sec=10, threads=1,
            )


if __name__ == "__main__":
    unittest.main()
