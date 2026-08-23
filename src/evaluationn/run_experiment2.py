"""
Run Experiment 2: Context-Aware Recommendation.

This experiment evaluates the proposed
Attention-Aligned Fusion recommender.

Models included:
- Attention-Aligned Fusion

The model combines:
- historical user preferences
- natural-language contextual intent

using an attention-based fusion mechanism.

Unlike Experiment 1, recommendations are
generated for (user, query) pairs.
"""

import pandas as pd
import numpy as np
import torch
from src import config
from src.data_loader import load_interaction_matrices

from src.retrieval.attention_fusion_model import AttentionFusionModel 

from src.evaluationn.recommender_interfaces import (
    recommend_fusion
)
from src.evaluationn.metrics import (
    evaluate_query_model,
    get_relevant_movies
)

from src.evaluationn.reporting import (
    save_results_csv,
    generate_report
)

from src.evaluationn.attention_analysis import(
    collect_attention_weights,
    summarize_attention_weights,
    create_attention_distribution,
    generate_case_studies
)


def load_evaluation_data():
    """
    Load all data required for Experiment 2 evaluation.
    
    Returns
    -------
    tuple
        (
            train_matrix,
            valid_matrix,
            test_matrix,
            user_query_pairs,
            relevance_labels
        )
    """
    # Load interaction matrices
    train_matrix, valid_matrix, test_matrix = (
        load_interaction_matrices()
    )
    print("Matrices loaded.")

    # Load evaluation datasets
    user_query_pairs = pd.read_csv(
       config.OUTPUT_DIR / "test_user_query_pairs.csv"
    )

    query_movie_candidates = pd.read_csv(
        config.OUTPUT_DIR / "test_query_movie_candidates.csv"
    )

    relevance_labels = pd.read_csv(
        config.OUTPUT_DIR / "test_query_relevance_labels.csv"
    )

    movies_df = pd.read_csv(
    config.PROCESSED_DATA_DIR / "movie_metadata.csv"
)

    # Display summary

    print("Evaluation data loaded.")
    print(f"Train matrix shape: {train_matrix.shape}")
    print(f"Validation matrix shape: {valid_matrix.shape}")
    print(f"Test matrix shape: {test_matrix.shape}")
    print()
    print(f"User-query pairs: {len(user_query_pairs):,}")
    print(f"Relevance labels: {len(relevance_labels):,}")
    
    return (

        train_matrix,
        valid_matrix,
        test_matrix,
        user_query_pairs,
        query_movie_candidates,
        relevance_labels,
        movies_df,
    )

def get_candidate_movies(
    query_movie_candidates: pd.DataFrame,
    query_id: int
) -> np.ndarray:
    """
    Retrieve the candidate movies for a query.

    Parameters
    ----------
    query_movie_candidates
        DataFrame containing candidate movies.

    query_id
        Query identifier.

    Returns
    -------
    np.ndarray
        Candidate movie indices.
    """

    candidate_movies = query_movie_candidates[
        query_movie_candidates["query_id"] == query_id
    ]["movie_idx"]

    return candidate_movies.to_numpy()

def load_fusion_recommender():
    """
    Load the trained Attention-Aligned Fusion model
    together with all embeddings required for
    recommendation.

    Returns
    -------
    tuple
        (
            fusion_model,
            user_embeddings,
            movie_embeddings,
            query_embeddings
        )
    """
    
    print("\nLoading Attention-Aligned Fusion model...")
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    fusion_model = AttentionFusionModel(
        query_dim=config.QUERY_DIM,
        user_dim=config.EMBEDDING_DIM
    )

    fusion_model.load_state_dict(
        torch.load(
            config.MODELS_OUT_DIR /
            "attention_aligned_fusion_best.pt",
            map_location=device
        )
    )

    fusion_model.to(device)
    fusion_model.eval()

    print("Loading LightGCN embeddings...")
    user_embeddings = torch.load(
        config.MODELS_OUT_DIR /
        "lightgcn_user_embeddings.pt",
        map_location=device
    )

    movie_embeddings = torch.load(
        config.MODELS_OUT_DIR /
        "lightgcn_movie_embeddings.pt",
        map_location=device
    )

    print("Loading query embeddings...")
    query_embeddings = torch.load(
        config.EMBEDDING_OUT_DIR /
        "test_query_embeddings.pt",
        map_location=device
    )

    print("✓ Fusion recommender loaded.")

    return (
        fusion_model,
        user_embeddings,
        movie_embeddings,
        query_embeddings,
    )


def main():
    """
    Main entry point for Experiment 2.

    """

    print("\n===================================")
    print("Experiment 2: Context-Aware Recommendation")
    print("===================================")

    (
        train_matrix,
        valid_matrix,
        test_matrix,
        user_query_pairs,
        query_movie_candidates,
        relevance_labels,
        movies_df
    ) = load_evaluation_data()

    movie_lookup = dict(
    zip(
        movies_df["movie_idx"],
        movies_df["title"]
    )
    )
    
    (
    fusion_model,
    user_embeddings,
    movie_embeddings,
    query_embeddings,
    ) = load_fusion_recommender()


    candidate_lookup = (
    query_movie_candidates
    .groupby("query_id")["movie_idx"]
    .apply(list)
    .to_dict()
    )

    # Wrapper function required by the shared
    # evaluation pipeline.
    recommend_fn = (
        lambda user_idx, query_idx, k:
            recommend_fusion(
                fusion_model=fusion_model,
                query_embeddings=query_embeddings,
                user_embeddings=user_embeddings,
                movie_embeddings=movie_embeddings,
                train_matrix=train_matrix,
                user_idx=user_idx,
                query_index=query_idx-1,
                candidate_movie_indices=candidate_lookup[query_idx],
                k=k
            )[0]
    )


    fusion_results = evaluate_query_model(
    recommend_fn=recommend_fn,
    user_query_pairs=user_query_pairs,
    relevance_labels=relevance_labels,
    k_values=config.K_VALUES 
    )

    results = {"Attention-Aligned Fusion": fusion_results}


    
    results_path = (
        config.REPORTS_DIR /
        "experiment2_results.csv"
    )
    save_results_csv(
    results=results,
    k_values=config.K_VALUES,
    output_path=results_path
    )

    generate_report(
    results_csv=results_path,
    experiment_name="experiment2",
    model_order=[
        "Attention-Aligned Fusion"
    ]
    )

    attention_df = collect_attention_weights(
    fusion_model=fusion_model,
    user_query_pairs=user_query_pairs,
    query_embeddings=query_embeddings,
    user_embeddings=user_embeddings
    )

    attention_df.to_csv(
        config.REPORTS_DIR /
        "attention_analysis.csv",
        index=False
    )

    summary = summarize_attention_weights(
    attention_df
    )

    create_attention_distribution(
        attention_df=attention_df,
        figures_dir=config.FIGURES_DIR
    )

    case_studies = generate_case_studies(
    attention_df=attention_df,
    fusion_model=fusion_model,
    train_matrix=train_matrix,
    user_embeddings=user_embeddings,
    movie_embeddings=movie_embeddings,
    query_embeddings=query_embeddings,
    query_movie_candidates=query_movie_candidates,
    movie_lookup=movie_lookup
)












if __name__ == "__main__":
    main()