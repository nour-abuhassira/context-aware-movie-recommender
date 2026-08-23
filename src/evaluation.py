"""
Shared evaluation utilities for recommender models.

This module provides common ranking metrics used across all models:
- Popularity baseline
- Matrix Factorization
- Item-based Collaborative Filtering
- LightGCN
- Hybrid model

Using one shared evaluation module ensures that all models are evaluated
with the same methodology.
"""

import numpy as np
from collections.abc import Callable

def precision_at_k(recommended_items: np.ndarray, relevant_items: set, k: int) -> float:
    """
    Compute Precision@K for a single user.
    """
    if k == 0:
        return 0.0

    # Keep only the top-K recommended items
    recommended_at_k = recommended_items[:k]

    # Count how many recommended items are relevant
    hits = len(set(recommended_at_k) & relevant_items)

    # Precision = relevant recommended items / total recommended items
    return hits / k


def recall_at_k(recommended_items: np.ndarray, relevant_items: set, k: int) -> float:
    """
    Compute Recall@K for a single user.
    """
    if len(relevant_items) == 0:
        return 0.0

    # Keep only the top-K recommended items
    recommended_at_k = recommended_items[:k]

    # Count how many recommended items are relevant
    hits = len(set(recommended_at_k) & relevant_items)

    # Recall = relevant recommended items / total relevant items
    return hits / len(relevant_items)


def ndcg_at_k(recommended_items: np.ndarray, relevant_items: set, k: int) -> float:
    """
    Compute NDCG@K for a single user.
    """
    # Keep only the top-K recommended items
    recommended_at_k = recommended_items[:k]

    dcg = 0.0

    # Compute discounted gain for each recommended item
    for rank, item in enumerate(recommended_at_k, start=1):
        if item in relevant_items:
            dcg += 1.0 / np.log2(rank + 1)

    # Ideal DCG assumes all relevant items are ranked at the top
    ideal_hits = min(len(relevant_items), k)

    if ideal_hits == 0:
        return 0.0

    idcg = sum(
        1.0 / np.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / idcg


def hit_rate_at_k(
    recommended_items,
    relevant_items,
    k
):
    """
    HitRate@K
    """

    recommended_at_k = (
        recommended_items[:k]
    )

    return float(
        len(
            set(recommended_at_k)
            &
            relevant_items
        ) > 0
    )


def evaluate_model(
    train_matrix,
    eval_matrix,
    recommend_fn: Callable[[int, int], np.ndarray],
    k: int = 10,
    max_users: int | None = None
) -> dict:
    """
    Evaluate a recommender model using Precision@K, Recall@K, and NDCG@K.

    Parameters
    ----------
    train_matrix
        Training interaction matrix used to identify seen items.
    eval_matrix
        Validation or test interaction matrix used as ground truth.
    recommend_fn
        Function that takes user_idx and returns recommended item indices.
    k : int
        Number of recommendations to evaluate.
    max_users : int or None
        Optional limit on number of users for faster testing.

    Returns
    -------
    dict
        Average Precision@K, Recall@K, and NDCG@K.
    """
    print(f"Evaluating model at K={k}...")

    precisions = []
    recalls = []
    ndcgs = []
    hit_rates = []

    # Evaluate only users who have at least one relevant item
    users_to_evaluate = np.where(eval_matrix.getnnz(axis=1) > 0)[0]

    # Optionally evaluate on a smaller subset for speed
    if max_users is not None:
        users_to_evaluate = users_to_evaluate[:max_users]

    for user_idx in users_to_evaluate:
        # Relevant items are the user's validation/test interactions
        relevant_items = set(eval_matrix[user_idx].indices)

        # Get model recommendations for this user
        recommended_items = recommend_fn(user_idx, k)

        precisions.append(
            precision_at_k(recommended_items, relevant_items, k)
        )

        recalls.append(
            recall_at_k(recommended_items, relevant_items, k)
        )

        ndcgs.append(
            ndcg_at_k(recommended_items, relevant_items, k)
        )

        hit_rates.append(
                hit_rate_at_k(recommended_items,relevant_items, k)
            )

    results = {
        f"precision@{k}": float(np.mean(precisions)),
        f"recall@{k}": float(np.mean(recalls)),
        f"ndcg@{k}": float(np.mean(ndcgs)),
        "evaluated_users": int(len(users_to_evaluate)),
        f"hitrate@{k}": float(np.mean(hit_rates)),
        }

    return results

def print_evaluation_results(results: dict) -> None:
    """
    Print evaluation results in a readable format.
    """
    print("\nEvaluation Results")
    print("------------------")

    for metric, value in results.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.6f}")
        else:
            print(f"{metric}: {value}")

    