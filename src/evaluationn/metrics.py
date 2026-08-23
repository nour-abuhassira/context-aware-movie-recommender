"""
Ranking metrics for recommender-system evaluation.

Each metric evaluates one user at a time.

The evaluator will later average these metrics across all users.
"""

import numpy as np
import pandas as pd
from typing import Set

from collections import defaultdict
from collections.abc import Callable

def precision_at_k(
    recommended_items: np.ndarray,
    relevant_items: Set[int],
    k: int
) -> float:
    """
    Compute Precision@K for one user.

    Precision@K answers:

        Of the K recommended movies,
        how many were actually relevant?

    Example:
        recommended top 5 = [10, 20, 30, 40, 50]
        relevant items    = {20, 40, 90}

        hits = {20, 40}
        precision@5 = 2 / 5 = 0.4
    """

    # Avoid division by zero.
    if k == 0:
        return 0.0
    
    # Keep only the first K recommendations.
    recommended_at_k = recommended_items[:k]

    # Convert recommendations to a set so we can compare easily.
    recommended_set = set(
        recommended_at_k
    )

    # Count how many recommended movies are relevant.
    hits = recommended_set & relevant_items

    # Precision is hits divided by K.
    return len(hits) / k

def recall_at_k(
    recommended_items: np.ndarray,
    relevant_items: Set[int],
    k: int
) -> float:
    """
    Compute Recall@K for one user.

    Recall@K answers:

        Of all relevant movies,
        how many were retrieved
        in the Top-K recommendations?

    Example:
        recommended top 5 = [10, 20, 30, 40, 50]
        relevant items    = {20, 40, 90, 100}

        hits = {20, 40}

        recall@5 = 2 / 4 = 0.5
    """

    # Avoid division by zero.
    if len(relevant_items) == 0:
        return 0.0

    # Keep only the first K recommendations.
    recommended_at_k = recommended_items[:k]

    # Convert recommendations to a set.
    recommended_set = set(
        recommended_at_k
    )

    # Find relevant recommendations.
    hits = recommended_set & relevant_items

    # Recall is:
    # retrieved relevant items /
    # total relevant items
    return len(hits) / len(
        relevant_items
    )

def ndcg_at_k(
    recommended_items: np.ndarray,
    relevant_items: Set[int],
    k: int
) -> float:
    """
    Compute NDCG@K for one user.

    NDCG rewards placing relevant items
    near the top of the recommendation list.

    Values range between:

        0.0 -> worst
        1.0 -> perfect ranking
    """

    # Keep only Top-K recommendations.
    recommended_at_k = recommended_items[:k]

    # -------------------------
    # Compute DCG
    # -------------------------

    dcg = 0.0

    for rank, item in enumerate(
        recommended_at_k,
        start=1
    ):

        if item in relevant_items:

            dcg += (
                1.0 /
                np.log2(rank + 1)
            )

    # -------------------------
    # Compute IDCG
    # -------------------------

    ideal_hits = min(
        len(relevant_items),
        k
    )

    if ideal_hits == 0:
        return 0.0

    idcg = sum(
        1.0 / np.log2(rank + 1)
        for rank in range(
            1,
            ideal_hits + 1
        )
    )

    # -------------------------
    # Normalize
    # -------------------------

    return dcg / idcg

def hitrate_at_k(
    recommended_items: np.ndarray,
    relevant_items: Set[int],
    k: int
) -> float:
    """
    Compute HitRate@K for one user.

    HitRate answers:

        Did at least one relevant item
        appear in the Top-K recommendations?

    Returns:

        1.0 -> at least one hit

        0.0 -> no hits
    """

    # Keep only Top-K recommendations.
    recommended_at_k = recommended_items[:k]

    # Find overlap between recommendations
    # and relevant items.
    hits = (
        set(recommended_at_k)
        &
        relevant_items
    )

    # At least one hit.
    if len(hits) > 0:
        return 1.0

    return 0.0

def average_precision_at_k(
    recommended_items: np.ndarray,
    relevant_items: Set[int],
    k: int
) -> float:
    """
    Compute Average Precision@K for one user.

    Average Precision rewards ranking
    relevant items near the top.

    AP ranges from:

        0.0 -> worst
        1.0 -> perfect

    Example:

    Recommended: [20, 100, 40, 300, 60]

    Relevant: {20, 40, 60}

    Precision values at hit positions:
        Rank 1 -> 1/1 = 1.0
        Rank 3 -> 2/3 = 0.667
        Rank 5 -> 3/5 = 0.600
    
    AP@5:
        (1.0 + 0.667 + 0.600) / 3
    """
    # Users with no relevant items cannot be evaluated.
    if len(relevant_items) == 0:
        return 0.0
    
    # Keep only the Top-K recommendations
    recommended_at_k = recommended_items[:k]

    precision_values = []

    # Track how many relevant items have been found so far.
    hits = 0

    # Iterate through recommendations from rank 1 to rank K.
    for rank, item in enumerate(
        recommended_at_k,
        start=1
    ):

        # If this recommendation is relevant, compute Precision at this rank.
        if item in relevant_items:
            hits += 1
            precision = (
                hits / rank
            )
            precision_values.append(
                precision
            )
    
    # No relevant items were retrieved.
    if len(precision_values) == 0:
        return 0.0
    
    # Average all Precision values observed at hit positions.
    return float(
        np.mean(
            precision_values
        )
    )

def mrr_at_k(
    recommended_items: np.ndarray,
    relevant_items: Set[int],
    k: int
) -> float:
    """
    Compute Reciprocal Rank@K for one user.

    Reciprocal Rank focuses only on the first
    relevant recommendation.

    Examples:

    First hit at rank 1:
        RR = 1 / 1 = 1.0

    First hit at rank 3:
        RR = 1 / 3 = 0.333

    No hits:
        RR = 0.0
    """

    # Keep only Top-K recommendations.
    recommended_at_k = recommended_items[:k]

    # Search recommendations from top to bottom.
    for rank, item in enumerate(
        recommended_at_k,
        start=1
    ):

        # Found first relevant item.
        if item in relevant_items:

            # Reciprocal Rank.
            return 1.0 / rank

    # No relevant item was retrieved.
    return 0.0

def evaluate_user(
    recommended_items: np.ndarray,
    relevant_items: set[int],
    k: int
) -> dict[str, float]:
    """
    Evaluate one user at a single K value.

    Parameters
    ----------
    recommended_items
        Ranked movie recommendations.

    relevant_items
        Ground-truth relevant movies.

    k
        Evaluation cutoff.

    Returns
    -------
    dict
        Dictionary containing all metrics
        for this user.
    """

    return {
        f"precision@{k}": precision_at_k(
            recommended_items,
            relevant_items,
            k
        ),

        f"recall@{k}": recall_at_k(
            recommended_items,
            relevant_items,
            k
        ),

        f"ndcg@{k}": ndcg_at_k(
            recommended_items,
            relevant_items,
            k
        ),

        f"hitrate@{k}": hitrate_at_k(
            recommended_items,
            relevant_items,
            k
        ),

        f"map@{k}": average_precision_at_k(
            recommended_items,
            relevant_items,
            k
        ),

        f"mrr@{k}": mrr_at_k(
            recommended_items,
            relevant_items,
            k
        )
    }

def evaluate_model(
    train_matrix,
    test_matrix,
    recommend_fn: Callable,
    k_values: list[int]
) -> dict[str, float]:
    """
    Evaluate a recommender model on all users.

    Parameters
    ----------
    train_matrix
        Training interaction matrix.

    test_matrix
        Test interaction matrix used as
        ground-truth relevance.

    recommend_fn
        Function that generates Top-K
        recommendations for a user.

    k_values
        Evaluation cutoffs.

        Example:
            [5, 10, 20]

    Returns
    -------
    dict
        Average metrics across all users.
    """

    print(
        "\nEvaluating model..."
    )

    # Store all metric values.
    metric_storage = defaultdict(
        list
    )

    # Only evaluate users that have at least
    # one interaction in the test set.
    users_to_evaluate = np.where(
        test_matrix.getnnz(axis=1) > 0
    )[0]

    print(
        f"Users to evaluate: "
        f"{len(users_to_evaluate):,}"
    )

    # ----------------------------------
    # Evaluate every user
    # ----------------------------------

    for user_idx in users_to_evaluate:

        # Ground-truth relevant movies.
        relevant_items = set(
            test_matrix[
                user_idx
            ].indices
        )

        # Generate the largest recommendation list only once.
        recommended_items = recommend_fn(
            user_idx,
            max(k_values)
        )

        # Compute all metrics.
        for k in k_values:

            user_results = evaluate_user(
                recommended_items,
                relevant_items,
                k
            )

            # Store results.
            for metric_name, value in (
                user_results.items()
            ):

                metric_storage[
                    metric_name
                ].append(
                    value
                )

    # ----------------------------------
    # Average metrics
    # ----------------------------------

    results = {}

    for metric_name, values in (
        metric_storage.items()
    ):

        results[
            metric_name
        ] = float(
            np.mean(values)
        )

    results[
        "evaluated_users"
    ] = int(
        len(users_to_evaluate)
    )

    return results


def get_relevant_movies(
    relevance_labels: pd.DataFrame,
    query_id: int
) -> set[int]:
    """
    Retrieve the relevant movies for a query.

    Parameters
    ----------
    relevance_labels
        DataFrame containing query relevance labels.

    query_id
        Query identifier.

    Returns
    -------
    set[int]
        Set of relevant movie indices.
    """

    relevant_movies = relevance_labels[
        (relevance_labels["query_id"] == query_id)
        &
        (relevance_labels["label"] == 1)
    ]["movie_idx"]

    return set(relevant_movies)



def evaluate_query_model(
    recommend_fn: Callable,
    user_query_pairs,
    relevance_labels,
    k_values: list[int]
) -> dict[str, float]:
    """
    Evaluate a query-aware recommender model.

    Parameters
    ----------
    recommend_fn
        Function that generates Top-K
        recommendations for a user-query pair.

    user_query_pairs
        DataFrame containing the evaluation
        user-query pairs.

    relevance_labels
        DataFrame containing the relevant
        movies for each query.

    k_values
        Evaluation cutoffs.

    Returns
    -------
    dict
        Average metrics across all
        evaluated user-query pairs.
    """

    print(
        "\nEvaluating query-aware model..."
    )

    # Store all metric values.
    metric_storage = defaultdict(
        list
    )

    print(
        f"Queries to evaluate: "
        f"{len(user_query_pairs):,}"
    )
    evaluated_queries = 0

    # ----------------------------------
    # Evaluate every user-query pair
    # ----------------------------------

    for _, row in user_query_pairs.iterrows():

        user_idx = row["user_idx"]
        query_id = row["query_id"]

        # Ground-truth relevant movies.
        relevant_items = get_relevant_movies(
        relevance_labels=relevance_labels,
        query_id=query_id
        )

        # Skip queries without positives.
        if len(relevant_items) == 0:
            continue
        evaluated_queries += 1

        # Generate recommendations once.
        recommended_items = recommend_fn(
            user_idx,
            query_id,
            max(k_values)
        )

        # Evaluate every K.
        for k in k_values:

            user_results = evaluate_user(
                recommended_items,
                relevant_items,
                k
            )

            # Store results.
            for metric_name, value in (
                user_results.items()
            ):

                metric_storage[
                    metric_name
                ].append(
                    value
                )

    # ----------------------------------
    # Average metrics
    # ----------------------------------

    results = {}

    for metric_name, values in (
        metric_storage.items()
    ):

        results[
            metric_name
        ] = float(
            np.mean(values)
        )

    results["evaluated_queries"] = evaluated_queries

    return results

