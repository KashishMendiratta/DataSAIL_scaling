"""Contracts for the reusable scaled DataSAIL orchestration boundary."""
import unittest

from src.datasail_adapter import DataSAILAssignments
from src.scaled_splitter import AnchorSplitConfig, ScaledDataSAILSplitter


class ScaledDataSAILSplitterTests(unittest.TestCase):
    def test_c1e_anchor_split_is_in_memory_and_validated(self):
        calls = []

        def runner(representations, weights, **kwargs):
            calls.append((representations, weights, kwargs))
            return DataSAILAssignments(
                "C1e", 0,
                {"m1": "train", "m2": "val", "m3": "test"}, {}, {},
            )

        config = AnchorSplitConfig(
            splits={"train": 0.7, "val": 0.2, "test": 0.1},
            clusters=3, max_sec=20, threads=2,
        )
        result = ScaledDataSAILSplitter(config, c1e_runner=runner).split_c1e_anchors(
            {"m1": "CCO", "m2": "CCN", "m3": "CCC"}
        )

        self.assertEqual(result.e_splits["m3"], "test")
        self.assertEqual(calls[0][1], None)
        self.assertEqual(calls[0][2]["clusters"], 3)
        self.assertEqual(calls[0][2]["threads"], 2)

    def test_rejects_incomplete_anchor_ids(self):
        def runner(*args, **kwargs):
            return DataSAILAssignments("C1e", 0, {"m1": "train"}, {}, {})

        splitter = ScaledDataSAILSplitter(
            AnchorSplitConfig(splits={"train": 0.8, "test": 0.2}),
            c1e_runner=runner,
        )
        with self.assertRaisesRegex(ValueError, "IDs do not match"):
            splitter.split_c1e_anchors({"m1": "CCO", "m2": "CCN"})

    def test_rejects_missing_split_label(self):
        def runner(*args, **kwargs):
            return DataSAILAssignments(
                "C1e", 0, {"m1": "train", "m2": "train"}, {}, {},
            )

        splitter = ScaledDataSAILSplitter(
            AnchorSplitConfig(splits={"train": 0.8, "test": 0.2}),
            c1e_runner=runner,
        )
        with self.assertRaisesRegex(ValueError, "labels are incomplete"):
            splitter.split_c1e_anchors({"m1": "CCO", "m2": "CCN"})


if __name__ == "__main__":
    unittest.main()
