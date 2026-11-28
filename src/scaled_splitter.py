"""Reusable orchestration boundary for scaled DataSAIL splitting.

The migration centralizes anchor splitting and the shared greedy extension
scorer. Dataset adapters, neighbour search, and assignment ordering remain
explicit pipeline policies until their accepted behavior is characterized.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from src.datasail_adapter import DataSAILAssignments, run_c1e


@dataclass(frozen=True)
class AnchorSplitConfig:
    splits: Mapping[str, float]
    clusters: int = 10
    max_sec: int = 100
    threads: int = 1

    def __post_init__(self) -> None:
        if len(self.splits) < 2 or any(value <= 0 for value in self.splits.values()):
            raise ValueError("At least two positive split ratios are required")
        if self.clusters < 1 or self.max_sec < 1 or self.threads < 1:
            raise ValueError("clusters, max_sec, and threads must be positive")


@dataclass(frozen=True)
class ExtensionPreset:
    """Scoring semantics retained from an accepted extension implementation."""

    name: str
    balance_basis: str
    score_floor: float
    balance_epsilon: float
    additive_balance_epsilon: bool
    zero_score_confidence: float


MOLECULAR_C1E = ExtensionPreset(
    name="molecular_c1e",
    balance_basis="entity_count",
    score_floor=0.0,
    balance_epsilon=1e-10,
    additive_balance_epsilon=True,
    zero_score_confidence=0.5,
)

BINDINGDB_C1E = ExtensionPreset(
    name="bindingdb_c1e",
    balance_basis="interaction_degree",
    score_floor=1e-9,
    balance_epsilon=1e-12,
    additive_balance_epsilon=False,
    zero_score_confidence=0.0,
)

EXTENSION_PRESETS = {
    preset.name: preset for preset in (MOLECULAR_C1E, BINDINGDB_C1E)
}


class ExtensionScorer:
    """Shared greedy split scorer with preset-controlled compatibility behavior."""

    def __init__(
        self,
        preset: ExtensionPreset,
        target_ratios: Mapping[str, float],
        initial_splits: Sequence[str],
        *,
        balance_weight: float,
        initial_weights: Sequence[float] | None = None,
    ) -> None:
        if not target_ratios or any(value <= 0 for value in target_ratios.values()):
            raise ValueError("Target split ratios must be positive")
        if balance_weight < 0:
            raise ValueError("balance_weight cannot be negative")
        splits = [str(value) for value in initial_splits]
        weights = (
            np.ones(len(splits), dtype=float)
            if initial_weights is None
            else np.asarray(initial_weights, dtype=float)
        )
        if len(splits) != len(weights) or np.any(weights <= 0):
            raise ValueError("Every initial split requires one positive balance weight")
        unknown = set(splits) - set(target_ratios)
        if unknown:
            raise ValueError(f"Initial assignments contain unknown splits: {unknown}")
        self.preset = preset
        self.target_ratios = dict(target_ratios)
        self.balance_weight = balance_weight
        self.current_weight = Counter()
        for split, weight in zip(splits, weights):
            self.current_weight[split] += float(weight)
        self.total_weight = float(weights.sum())

    def assign(
        self,
        neighbor_splits: Sequence[str],
        neighbor_similarities: Sequence[float],
        *,
        entity_weight: float = 1.0,
    ) -> tuple[str, float, dict[str, float]]:
        """Score one entity, update balance state, and return its assignment."""
        splits = np.asarray(neighbor_splits, dtype=object)
        similarities = np.asarray(neighbor_similarities, dtype=float)
        if len(splits) != len(similarities):
            raise ValueError("Neighbour splits and similarities must have equal length")
        if entity_weight <= 0:
            raise ValueError("entity_weight must be positive")
        scores = {}
        for split, target_ratio in self.target_ratios.items():
            mask = splits == split
            similarity = float(similarities[mask].mean()) if mask.any() else 0.0
            current_ratio = self.current_weight[split] / max(self.total_weight, 1.0)
            if self.preset.additive_balance_epsilon:
                denominator = current_ratio + self.preset.balance_epsilon
            else:
                denominator = max(current_ratio, self.preset.balance_epsilon)
            balance = target_ratio / denominator
            scores[split] = (
                similarity + self.preset.score_floor
            ) * balance ** self.balance_weight
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best = ordered[0][0]
        if ordered[0][1] > 0 and len(ordered) > 1:
            confidence = (ordered[0][1] - ordered[1][1]) / ordered[0][1]
        else:
            confidence = self.preset.zero_score_confidence
        self.current_weight[best] += float(entity_weight)
        self.total_weight += float(entity_weight)
        return best, float(confidence), scores


class ScaledDataSAILSplitter:
    """Coordinate scaled splitting stages without dataset-specific file I/O."""

    def __init__(
        self,
        config: AnchorSplitConfig,
        *,
        c1e_runner: Callable[..., DataSAILAssignments] = run_c1e,
    ) -> None:
        self.config = config
        self._c1e_runner = c1e_runner

    def split_c1e_anchors(
        self,
        representations: Mapping[str, str],
        weights: Mapping[str, float] | None = None,
    ) -> DataSAILAssignments:
        """Split molecular anchors in memory and enforce the shared contract."""
        if not representations:
            raise ValueError("Cannot split an empty anchor set")
        result = self._c1e_runner(
            representations,
            weights,
            splits=self.config.splits,
            clusters=self.config.clusters,
            max_sec=self.config.max_sec,
            threads=self.config.threads,
        )
        expected_ids = {str(entity_id) for entity_id in representations}
        if set(result.e_splits) != expected_ids:
            raise ValueError("DataSAIL anchor IDs do not match input IDs exactly")
        expected_splits = set(self.config.splits)
        actual_splits = set(result.e_splits.values())
        if actual_splits != expected_splits:
            raise ValueError(
                f"DataSAIL anchor split labels are incomplete: {actual_splits}"
            )
        return result

    @staticmethod
    def extension_scorer(
        preset: ExtensionPreset,
        target_ratios: Mapping[str, float],
        initial_splits: Sequence[str],
        *,
        balance_weight: float,
        initial_weights: Sequence[float] | None = None,
    ) -> ExtensionScorer:
        """Create the shared stateful scorer for one extension pass."""
        return ExtensionScorer(
            preset,
            target_ratios,
            initial_splits,
            balance_weight=balance_weight,
            initial_weights=initial_weights,
        )
