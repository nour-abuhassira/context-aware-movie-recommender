"""
Common recommendation interfaces.

Purpose
-------
Provide one standard interface for every recommender model.

Every recommender should return:

    list[int]

containing internal movie_idx values.

This allows all models to be evaluated using the
same evaluation pipeline.
"""

import numpy as np
import torch


# ==================================================
# POPULARITY RECOMMENDER
# ==================================================

def get_seen_movies(
    train_matrix,
    user_idx: int
) -> np.ndarray:
    """
    Retrieve movies already interacted with by a user.

    Parameters
    ----------
    train_matrix
        User-movie interaction matrix.

    user_idx
        Internal user index.

    Returns
    -------
    np.ndarray
        Movie indices that should be excluded
        from recommendation.
    """

    return train_matrix[
        user_idx
    ].indices

def recommend_popularity(
    train_matrix,
    ranked_movie_indices,
    user_idx,
    k=10
):
    """
    Generate Top-K recommendations using popularity.

    Parameters
    ----------
    train_matrix:
        Sparse user-movie interaction matrix.

    ranked_movie_indices:
        Movies sorted from most popular
        to least popular.

    user_idx:
        User receiving recommendations.

    k:
        Number of recommendations.

    Returns
    -------
    list[int]
        Recommended movie_idx values.
    """

    # Movies already seen by this user.
    seen_movies = get_seen_movies(
    train_matrix,
    user_idx
    )   

    recommendations = []

    # Go through most popular movies.
    for movie_idx in ranked_movie_indices:

        # Skip movies already watched.
        if movie_idx in seen_movies:
            continue

        recommendations.append(
            int(movie_idx)
        )

        # Stop once we have K movies.
        if len(recommendations) == k:
            break

    return recommendations


# ==================================================
# MATRIX FACTORIZATION
# ==================================================

def recommend_matrix_factorization(
    model,
    train_matrix,
    user_idx,
    device,
    k=10
):
    """
    Generate Top-K recommendations
    from Matrix Factorization.
    """

    model.eval()

    # Total movies in catalogue.
    n_movies = train_matrix.shape[1]

    # Create tensor:
    #
    # [0,1,2,3,...]
    #
    movie_indices = torch.arange(
        n_movies,
        device=device
    )

    # Repeat user ID for every movie.
    #
    # Example:
    #
    # [40000,40000,40000,...]
    #
    user_tensor = torch.full(
        (n_movies,),
        user_idx,
        device=device
    )

    with torch.no_grad():

        # Predict score for every movie.
        scores = model(
            user_tensor,
            movie_indices
        )

    scores = scores.cpu().numpy()

    # Remove already seen movies.
    seen_movies = get_seen_movies(
    train_matrix,
    user_idx
    ) 

    scores[seen_movies] = -np.inf

    # Highest scores first.
    ranked_movies = np.argsort(
        -scores
    )

    return ranked_movies[:k].tolist()


# ==================================================
# LIGHTGCN
# ==================================================

def recommend_lightgcn(
    user_embeddings,
    movie_embeddings,
    train_matrix,
    user_idx,
    k=10
):
    """
    Generate Top-K recommendations
    from LightGCN.
    """

    # Retrieve user embedding.
    user_embedding = (
        user_embeddings[user_idx]
    )

    # Dot product:
    #
    # movie_embedding ⋅ user_embedding
    #
    scores = torch.matmul(
        movie_embeddings,
        user_embedding
    )

    scores = scores.cpu().numpy()

    # Remove training interactions.
    seen_movies = get_seen_movies(
    train_matrix,
    user_idx
    ) 

    scores[seen_movies] = -np.inf

    ranked_movies = np.argsort(
        -scores
    )

    return ranked_movies[:k].tolist()


# ==================================================
# FUSION MODEL
# ==================================================

def recommend_fusion(
    fusion_model,
    query_embeddings,
    user_embeddings,
    movie_embeddings,
    train_matrix,
    user_idx,
    query_index,
    candidate_movie_indices=None,
    k=10
):
    """
    Generate Top-K recommendations
    using the hybrid fusion model.

    Returns:
        recommendations
        attention_weight
    """
   
    # Query embedding.
    query_embedding = (
        query_embeddings[
            query_index
        ]
        .unsqueeze(0)
    )

    # User embedding.
    user_embedding = (
        user_embeddings[
            user_idx
        ]
        .unsqueeze(0)
    )

    with torch.no_grad():

        # Fuse query + user.
        fused_embedding, attention_weight = (
            fusion_model(
                query_embedding,
                user_embedding
            )
        )


        # -------------------------------------------------
        # Score candidate movies or the full catalogue.
        # -------------------------------------------------

        if candidate_movie_indices is None:

            # Score every movie.
            candidate_embeddings = movie_embeddings

        else:

            # Score only the candidate movies.
            candidate_embeddings = movie_embeddings[
                candidate_movie_indices
            ]

        scores = torch.matmul(
            candidate_embeddings,
            fused_embedding.squeeze(0)
        )
        

    scores = scores.cpu().numpy()
    if candidate_movie_indices is None:

        # Remove movies already seen.
        seen_movies = get_seen_movies(
            train_matrix,
            user_idx
        )

        scores[seen_movies] = -np.inf

    ranking = np.argsort(-scores)

    if candidate_movie_indices is None:

        recommended_movies = ranking

    else:

        recommended_movies = np.array(
            candidate_movie_indices
        )[ranking]

    return (
        recommended_movies[:k].tolist(),
        attention_weight.item()
    )