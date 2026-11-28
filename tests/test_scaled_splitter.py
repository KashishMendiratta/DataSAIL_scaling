"""Contracts for the reusable scaled DataSAIL orchestration boundary."""
import unittest

from src.datasail_adapter import DataSAILAssignments
from src.scaled_splitter import (
    AnchorSplitConfig,
    BINDINGDB_C1E,
    ExtensionScorer,
    MOLECULAR_C1E,
    ScaledDataSAILSplitter,
)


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


class ExtensionScorerCharacterizationTests(unittest.TestCase):
    RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}
    ANCHOR_SPLITS = ["train"] * 7 + ["val", "test"]

    def test_molecular_c1e_all_zero_scores_retain_first_split_fallback(self):
        scorer = ExtensionScorer(
            MOLECULAR_C1E, self.RATIOS, self.ANCHOR_SPLITS,
            balance_weight=2.0,
        )
        split, confidence, scores = scorer.assign(
            self.ANCHOR_SPLITS, [0.0] * len(self.ANCHOR_SPLITS),
        )

        self.assertEqual(scores, {"train": 0.0, "val": 0.0, "test": 0.0})
        self.assertEqual(split, "train")
        self.assertEqual(confidence, 0.5)

    def test_bindingdb_c1e_floor_uses_degree_balance_for_zero_similarity(self):
        scorer = ExtensionScorer(
            BINDINGDB_C1E, self.RATIOS, self.ANCHOR_SPLITS,
            balance_weight=2.0,
            initial_weights=[1] * len(self.ANCHOR_SPLITS),
        )
        split, confidence, scores = scorer.assign(
            self.ANCHOR_SPLITS, [0.0] * len(self.ANCHOR_SPLITS),
            entity_weight=3,
        )

        self.assertEqual(split, "val")
        self.assertGreater(scores["val"], scores["train"])
        self.assertGreater(confidence, 0.0)
        self.assertEqual(scorer.current_weight["val"], 4.0)

    def test_presets_record_distinct_balance_bases(self):
        self.assertEqual(MOLECULAR_C1E.balance_basis, "entity_count")
        self.assertEqual(BINDINGDB_C1E.balance_basis, "interaction_degree")


if __name__ == "__main__":
    unittest.main()
