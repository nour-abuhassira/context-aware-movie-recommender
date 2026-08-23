"""
Run Experiment 3: Ethical Recommendation Analysis

This experiment compares the ethical
characteristics of:

1. LightGCN

2. Attention-Aligned Fusion

using beyond-accuracy metrics including

- Average Recommendation Popularity
- Self-Information Novelty
- Long-Tail Coverage
- Intra-List Diversity
- Catalog Coverage

The experiment follows the same
evaluation protocol used in the previous
experiments to ensure a fair comparison
between recommendation models.
"""

import pandas as pd
import torch

from src import config

from src.retrieval.attention_fusion_model import AttentionFusionModel 

from src.data_loader import load_interaction_matrices

from src.evaluationn.ethical_metrics import (
    compute_item_popularity,
    build_long_tail_items,
    evaluate_user_ethics,
    evaluate_ethical_model,
    evaluate_ethical_model_user_level
)

from src.evaluationn.recommender_interfaces import (
    recommend_lightgcn,
    recommend_fusion
)

from src.evaluationn.reporting import (
    save_ethical_results_csv,
    generate_ethical_report
    
)

def load_evaluation_data():
    """
    Load the evaluation assets required
    for Experiment 3.

    Research Motivation
    -------------------
    Experiment 3 evaluates the ethical
    characteristics of recommendation
    lists rather than recommendation
    accuracy.

    Consequently, only the data required
    for recommendation generation is
    loaded.

    Unlike Experiment 2, relevance
    labels and candidate movies are not
    required because no comparison is
    made against ground-truth relevant
    items.

    Returns
    -------
    tuple
        (
            train_matrix,
            test_user_query_pairs
        )
    """

    print(
        "\nLoading evaluation data..."
    )

    train_matrix, _, _ = (
        load_interaction_matrices()
    )

    test_user_query_pairs = pd.read_csv(
        config.OUTPUT_DIR /
        "test_user_query_pairs.csv"
    )

    print("✓ Evaluation data loaded.")
    print(test_user_query_pairs.shape)
    print(test_user_query_pairs.head())

    return (
        train_matrix,
        test_user_query_pairs
    )

def load_experiment3_recommenders(
    train_matrix
):
    """
    Load the recommendation models used
    in Experiment 3.

    Research Motivation
    -------------------
    To ensure a fair comparison, both
    recommendation models expose the
    same recommendation interface.

    Each recommender is wrapped as a
    callable function accepting

        user_idx,
        query_idx,
        k

    although LightGCN ignores the query.

    This abstraction allows the ethical
    evaluation pipeline to remain
    completely model-independent.

    Parameters
    ----------
    train_matrix : scipy.sparse.csr_matrix
        User-item interaction matrix.

    Returns
    -------
    tuple 
    (
        recommedders,
        movie_embeddings
    )
    recommenders : dict
        Dictionary mapping model names
        to recommendation functions.
    movie_embeddings : torch.Tensor
        Learned LightGCN movie embeddings.
        Shared by both recommenders and
        later used to compute
        Intra-List Diversity.
    """

    print(
        "\nLoading recommender models..."
    )

    recommenders = {}
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # ==========================================
    # LightGCN
    # ==========================================

    print(
        "Loading LightGCN..."
    )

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

    recommenders["LightGCN"] = (

        lambda user_idx, query_idx, k:
            recommend_lightgcn(
                user_embeddings=user_embeddings,
                movie_embeddings=movie_embeddings,
                train_matrix=train_matrix,
                user_idx=user_idx,
                k=k
            )
    )

    print("✓ LightGCN loaded.")

    # ==========================================
    # Attention-Aligned Fusion
    # ==========================================

    print(
        "Loading Attention-Aligned Fusion..."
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

    fusion_model.eval()


    query_embeddings = torch.load(
        config.EMBEDDING_OUT_DIR /
        "test_query_embeddings.pt",
        map_location=device
    )

    recommenders[
        "Attention-Aligned Fusion"
    ] = (

        lambda user_idx, query_idx, k:
            recommend_fusion(
                fusion_model=fusion_model,
                query_embeddings=query_embeddings,
                user_embeddings=user_embeddings,
                movie_embeddings=movie_embeddings,
                train_matrix=train_matrix,
                user_idx=user_idx,
                query_index=query_idx - 1,
                candidate_movie_indices=None,
                k=k
            )[0]
    )
    print(
        "✓ Attention-Aligned Fusion loaded."
    )
    return (
        recommenders,
        movie_embeddings
    )


def main():
    """
    Main entry point for Experiment 3.

    Ethical Recommendation Analysis.
    """

    print("\n===================================")
    print("Experiment 3: Ethical Recommendation Analysis")
    print("===================================")

    # -------------------------------------------------
    # Load evaluation data.
    # -------------------------------------------------

    (
        train_matrix,
        test_user_query_pairs
    ) = load_evaluation_data()

    # -------------------------------------------------
    # Load recommender models.
    # -------------------------------------------------

    recommenders,movie_embeddings = load_experiment3_recommenders(
        train_matrix=train_matrix
    )

    # -------------------------------------------------
    # Compute dataset-level statistics.
    #
    # These statistics are computed once and
    # shared by both recommendation models to
    # ensure a fair comparison.
    # -------------------------------------------------

    item_popularity = compute_item_popularity(
        train_matrix
    )

    _,long_tail_items = build_long_tail_items(
        item_popularity
    )

    # -------------------------------------------------
    # Evaluate every recommender.
    # -------------------------------------------------

    results = {}

    raw_scores = {}

    for model_name, recommend_fn in recommenders.items():

        print(f"\nEvaluating {model_name}...")
        
        #evaluation = evaluate_ethical_model(
        #    recommend_fn=recommend_fn,
        #    test_user_query_pairs=test_user_query_pairs,
        #    item_popularity=item_popularity,
        #    long_tail_items=long_tail_items,
        #    movie_embeddings=movie_embeddings,
        #    k_values=config.K_VALUES
        #    )
        
        # experinment 
        is_contextual = (model_name == "Attention-Aligned Fusion")
        print(
                f"{model_name} "
                f"(contextual={is_contextual})"
            )
        
        evaluation = evaluate_ethical_model_user_level(
            recommend_fn=recommend_fn,
            test_user_query_pairs=test_user_query_pairs,
            item_popularity=item_popularity,
            long_tail_items=long_tail_items,
            movie_embeddings=movie_embeddings,
            k_values=config.K_VALUES,
            contextual_model=is_contextual
        )
        model_results = {}
        model_raw_scores = {}

        # ---------------------------------------------
        # Flatten results across all K values.
        # ---------------------------------------------
        for k in config.K_VALUES:
            metrics = evaluation[k]["metrics"]
            for metric_name, metric_value in metrics.items():
                model_results[
                    f"{metric_name}@{k}"
                ] = metric_value
            model_raw_scores[k] = (
                evaluation[k]["raw_scores"]
            )
        results[model_name] = model_results
        raw_scores[model_name] = model_raw_scores  

    # -------------------------------------------------
    # Save ethical evaluation results.
    # -------------------------------------------------

    results_path = (
        config.REPORTS_DIR /
        "experiment3_results_ethical_results_user_level.csv"
    )

    save_ethical_results_csv(
        results=results,
        k_values=config.K_VALUES,
        output_path=results_path
    )

    # -------------------------------------------------
    # Generate publication-ready report.
    # -------------------------------------------------
    #generate_ethical_report(
    #    results_csv=results_path,
    #    experiment_name="experiment3",
    #    model_order=[
    #        "LightGCN",
    #        "Attention-Aligned Fusion"
    #    ]
    #)
    
    print("\n===================================")
    print("Experiment 3 completed successfully.")
    print("===================================")

    #print("\nGenerated outputs:")
    #print(
    #    f"✓ Results CSV:\n"
    #    f"  {results_path}"
    #)

    #print(
    #    f"✓ Ethical table:\n"
    #    f"  {config.REPORTS_DIR / 'experiment3_ethical_table.csv'}"
    #)

    #print(
    #    f"✓ Figures:\n"
    #   f"  {config.FIGURES_DIR}"
    #)


if __name__ == "__main__":
    main()