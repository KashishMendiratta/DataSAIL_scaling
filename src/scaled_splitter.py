"""Reusable orchestration boundary for scaled DataSAIL splitting.

The first migration step centralizes anchor splitting and its invariants. Entity
grouping, anchor selection, and extension remain with the existing pipelines
until their accepted behavior is covered by characterization tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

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
