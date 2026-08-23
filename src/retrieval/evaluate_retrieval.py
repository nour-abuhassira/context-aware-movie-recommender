"""
Investigate whether Attention Fusion produces
different recommendations from LightGCN.

This script compares:
1. LightGCN-only recommendations
2. Fusion recommendations for a specific query

It prints:
- Query text
- Attention weight
- LightGCN Top-10 movies
- Fusion Top-10 movies
- Overlap between both lists
"""

import pandas as pd
import torch

import torch.nn.functional as F

from src import config
from src.retrieval.attention_fusion_model import (
    AttentionFusionModel
)


def load_assets():
    """
    Load all assets needed for investigation.
    """

    print("Loading assets...")

    # Load test queries.
    test_queries = pd.read_csv(
        config.PROJECT_ROOT / "data"/  "test_queries.csv"
    )

    # Load movie metadata for titles.
    movie_metadata = pd.read_csv(
        config.PROCESSED_DATA_DIR / "movie_metadata.csv"
    )

    # Load test query embeddings.
    test_query_embeddings = torch.load(
        config.EMBEDDING_OUT_DIR / "test_query_embeddings.pt"
    )

    # Load frozen LightGCN embeddings.
    user_embeddings = torch.load(
        config.MODELS_OUT_DIR / "lightgcn_user_embeddings.pt"
    )

    movie_embeddings = torch.load(
        config.MODELS_OUT_DIR / "lightgcn_movie_embeddings.pt"
    )

    # Load trained fusion model.
    fusion_model = AttentionFusionModel()

    fusion_model.load_state_dict(
        torch.load(
            config.MODELS_OUT_DIR / "attention_aligned_fusion_best.pt"
        )
    )

    fusion_model.eval()

    print("Assets loaded.")

    return (
        test_queries,
        movie_metadata,
        test_query_embeddings,
        user_embeddings,
        movie_embeddings,
        fusion_model
    )


def get_query_text(
    test_queries,
    query_id
):
    """
    Get query text from query_id.
    """

   

    query_text = test_queries.loc[
        test_queries["query_id"] == query_id
    ]
    if query_text.empty:
        raise ValueError(
            f"Query ID {query_id} not found."
        )

    return query_text.iloc[0]


def get_movie_titles(
    movie_metadata,
    movie_indices
):
    """
    Convert movie_idx values into titles.

    Parameters
    ----------
    movie_metadata : pd.DataFrame
        Movie metadata containing movie_idx and title.

    movie_indices : list or array
        Internal movie indices.

    Returns
    -------
    pd.DataFrame
        Movie indices and titles in recommendation order.
    """

    rows = []

    for rank, movie_idx in enumerate(
        movie_indices,
        start=1
    ):

        movie_row = movie_metadata[
            movie_metadata["movie_idx"] == movie_idx
        ]

        if len(movie_row) == 0:
            title = "UNKNOWN"
        else:
            title = movie_row["title"].iloc[0]

        rows.append(
            {
                "rank": rank,
                "movie_idx": movie_idx,
                "title": title
            }
        )

    return pd.DataFrame(rows)


def get_lightgcn_recommendations(
    user_idx,
    user_embeddings,
    movie_embeddings,
    k=10
):
    """
    Generate LightGCN-only recommendations.
    """

    # Get user embedding.
    user_embedding = user_embeddings[
        user_idx
    ]

    # Score all movies using dot product.
    scores = torch.matmul(
        movie_embeddings,
        user_embedding
    )

    # Get top-k movie indices.
    top_scores, top_movies = torch.topk(
        scores,
        k=k
    )

    return (
        top_movies.cpu().numpy().tolist(),
        top_scores.cpu().numpy().tolist()
    )


def get_fusion_recommendations(
    user_idx,
    query_id,
    test_queries,
    test_query_embeddings,
    user_embeddings,
    movie_embeddings,
    fusion_model,
    k=10
):
    """
    Generate Attention Fusion recommendations.
    """

    query_row = get_query_text(
        test_queries,
        query_id
    )

    embedding_index = query_row.name

    # Retrieve query embedding.
    query_embedding = (
        test_query_embeddings[
            embedding_index
        ]
        .unsqueeze(0)
    )

    # Retrieve user embedding.
    user_embedding = (
        user_embeddings[
            user_idx
        ]
        .unsqueeze(0)
    )

    with torch.no_grad:
        projected_query = fusion_model.project_query(
        query_embedding
        )

        print(
            "Projected Query Norm:",
            projected_query.norm().item()
        )
        print(
        "User Norm:",
        user_embedding.norm().item()
        )

        # Create fused user-query embedding.
        fused_embedding, attention_weight = (
            fusion_model(
                query_embedding,
                user_embedding
            )
        )

        # Score all movies.
        scores = torch.matmul(
            movie_embeddings,
            fused_embedding.squeeze(0)
        )

        # Get top-k movies.
        top_scores, top_movies = torch.topk(
            scores,
            k=k
        )

    return (
        top_movies.cpu().numpy().tolist(),
        top_scores.cpu().numpy().tolist(),
        attention_weight.item()
    )

def investigate_query_collapse(

    query_id_a,

    query_id_b,

    test_query_embeddings,

    fusion_model

):

    """

    Compare original BGE query embeddings

    with projected query embeddings.

    """

    query_a = (

        test_query_embeddings[

            query_id_a

        ]

        .unsqueeze(0)

    )

    query_b = (

        test_query_embeddings[

            query_id_b

        ]

        .unsqueeze(0)

    )

    # Original BGE similarity

    original_similarity = (

        F.cosine_similarity(

            query_a,

            query_b,

            dim=1

        )

        .item()

    )

    with torch.no_grad():

        projected_a = (

            fusion_model.project_query(

                query_a

            )

        )

        projected_b = (

            fusion_model.project_query(

                query_b

            )

        )

    # Projected similarity

    projected_similarity = (

        F.cosine_similarity(

            projected_a,

            projected_b,

            dim=1

        )

        .item()

    )

    print("\n===================================")

    print("Query Collapse Investigation")

    print("===================================")

    print(

        f"\nQuery A ID: {query_id_a}"

    )

    print(

        f"Query B ID: {query_id_b}"

    )

    print(

        f"\nOriginal BGE Similarity: "

        f"{original_similarity:.4f}"

    )

    print(

        f"Projected Similarity: "

        f"{projected_similarity:.4f}"

    )

    print(

        f"\nProjected Query A Norm: "

        f"{projected_a.norm().item():.4f}"

    )

    print(

        f"Projected Query B Norm: "

        f"{projected_b.norm().item():.4f}"

    )


def compare_recommendations(
    user_idx,
    query_id,
    query_embeddings,
    user_embeddings,
    movie_embeddings,
    fusion_model,
    movies_df,
    top_k=10
):
    """
    Compare LightGCN vs Fusion recommendations.
    """

    query_embedding = (
        query_embeddings[
            query_id
        ]
        .unsqueeze(0)
        .cpu()
    )

    user_embedding = (
        user_embeddings[
            user_idx
        ]
        .unsqueeze(0)
        .cpu()
    )

    with torch.no_grad():

        fused_embedding, attention_weight = (
            fusion_model(
                query_embedding,
                user_embedding
            )
        )

    # ------------------------
    # LightGCN recommendations
    # ------------------------

    lightgcn_scores = (
        torch.matmul(
            user_embedding,
            movie_embeddings.T
        )
        .squeeze()
    )

    lightgcn_top = (
        torch.topk(
            lightgcn_scores,
            k=top_k
        )
        .indices
        .cpu()
        .numpy()
    )

    # ------------------------
    # Fusion recommendations
    # ------------------------

    fusion_scores = (
        torch.matmul(
            fused_embedding,
            movie_embeddings.T
        )
        .squeeze()
    )

    fusion_top = (
        torch.topk(
            fusion_scores,
            k=top_k
        )
        .indices
        .cpu()
        .numpy()
    )

    print(
        "\nAttention Weight:"
    )

    print(
        attention_weight.item()
    )

    print(
        "\nLightGCN Top Movies:"
    )

    print(
        movies_df[
            movies_df["movie_idx"]
            .isin(lightgcn_top)
        ][
            ["movie_idx", "title"]
        ]
    )

    print(
        "\nFusion Top Movies:"
    )

    print(
        movies_df[
            movies_df["movie_idx"]
            .isin(fusion_top)
        ][
            ["movie_idx", "title"]
        ]
    )

def load_assets():
    """
    Load all assets needed for investigation.
    """

    print("Loading assets...")

    # Load test queries.
    test_queries = pd.read_csv(
        config.PROJECT_ROOT / "data"/  "test_queries.csv"
    )

    # Load movie metadata for titles.
    movie_metadata = pd.read_csv(
        config.PROCESSED_DATA_DIR / "movie_metadata.csv"
    )

    # Load test query embeddings.
    test_query_embeddings = torch.load(
        config.EMBEDDING_OUT_DIR / "test_query_embeddings.pt"
    )

    # Load frozen LightGCN embeddings.
    user_embeddings = torch.load(
        config.MODELS_OUT_DIR / "lightgcn_user_embeddings.pt"
    )

    movie_embeddings = torch.load(
        config.MODELS_OUT_DIR / "lightgcn_movie_embeddings.pt"
    )

    # Load trained fusion model.
    fusion_model = AttentionFusionModel()

    fusion_model.load_state_dict(
        torch.load(
            config.MODELS_OUT_DIR / "attention_aligned_fusion_best.pt"
        )
    )

    fusion_model.eval()

    print("Assets loaded.")

    return (
        test_queries,
        movie_metadata,
        test_query_embeddings,
        user_embeddings,
        movie_embeddings,
        fusion_model
    )


def main():

    (
        test_queries,
        movie_metadata,
        query_embeddings,
        user_embeddings,
        movie_embeddings,
        fusion_model
    ) = load_assets()

    user_idx = 40000

    test_query_indices = [
        0,
        20,
        50,
        99
    ]

    for query_index in test_query_indices:

        csv_query_id = test_queries.loc[
            query_index,
            "query_id"
        ]

        query_text = test_queries.loc[
            query_index,
            "query"
        ]

        print(
            "\n=================================="
        )

        print(
            f"Row Index: {query_index}"
        )

        print(
            f"CSV Query ID: {csv_query_id}"
        )

        print(
            "\nQuery:"
        )

        print(
            query_text
        )

        compare_recommendations(
            user_idx=user_idx,
            query_id=query_index,
            query_embeddings=query_embeddings,
            user_embeddings=user_embeddings,
            movie_embeddings=movie_embeddings,
            fusion_model=fusion_model,
            movies_df=movie_metadata
        )



        

   
 

 
if __name__ == "__main__":
    main()
