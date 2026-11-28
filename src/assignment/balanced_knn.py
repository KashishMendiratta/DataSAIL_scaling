"""
Balanced kNN assignment: combines similarity with split size balancing.

This addresses the majority class bias in naive kNN assignment by
considering both similarity to neighbors AND current split sizes.
"""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from typing import Tuple

from src.scaled_splitter import MOLECULAR_C1E, ScaledDataSAILSplitter


def balanced_knn_assign(
    train_fps: np.ndarray,
    train_splits: pd.Series,
    remaining_fps: np.ndarray,
    k: int = 5,
    target_ratios: dict = None,
    balance_weight: float = 1.0,
    n_jobs: int = -1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Assign remaining samples using balanced kNN.
    
    Combines similarity-based assignment with split-size balancing to
    prevent majority class bias.
    
    Args:
        train_fps: Fingerprints of down-sampled data
        train_splits: Split assignments for down-sampled data  
        remaining_fps: Fingerprints of remaining data
        k: Number of neighbors
        target_ratios: Target split ratios (default: {train:0.7, val:0.2, test:0.1})
        balance_weight: Weight for balance factor (higher = more balancing)
        
    Returns:
        Tuple of (assignments, confidence_scores)
    """
    if target_ratios is None:
        target_ratios = {'train': 0.7, 'val': 0.2, 'test': 0.1}
    
    # Fit kNN
    knn = NearestNeighbors(n_neighbors=k, metric='jaccard', n_jobs=n_jobs)
    knn.fit(train_fps)
    
    # Find neighbors
    distances, indices = knn.kneighbors(remaining_fps)
    
    assignments = []
    confidences = []
    
    scorer = ScaledDataSAILSplitter.extension_scorer(
        MOLECULAR_C1E, target_ratios, train_splits.astype(str).tolist(),
        balance_weight=balance_weight,
    )
    
    for i in range(len(remaining_fps)):
        neighbor_indices = indices[i]
        neighbor_splits = train_splits.iloc[neighbor_indices].values
        neighbor_distances = distances[i]
        
        best_split, confidence, _ = scorer.assign(
            neighbor_splits, 1.0 - neighbor_distances,
        )
        assignments.append(best_split)
        confidences.append(confidence)
    
    return np.array(assignments), np.array(confidences)
