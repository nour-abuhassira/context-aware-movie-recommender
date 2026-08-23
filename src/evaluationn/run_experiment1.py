"""
Run Experiment 1: Classical recommendation evaluation.

This script evaluates classical recommender baselines on the
held-out test set.

Models included in Experiment 1:
- Popularity recommender
- Matrix Factorization
- LightGCN

Important:
This script does NOT train models.
It only loads already-trained models / saved artifacts
and evaluates them on the test set.
"""

import pandas as pd
import torch
from src import config
from src.data_loader import load_interaction_matrices

from models.popularity_recommender import (
    compute_popularity_scores,
    recommend_popular_items
)
from models.matrix_factorization import (
    MatrixFactorization
)

from src.evaluationn.recommender_interfaces import (

    recommend_popularity, 
    recommend_matrix_factorization,
    recommend_lightgcn
)

from src.evaluationn.metrics import (
    evaluate_model
)

from src.evaluationn.reporting import (
    save_results_csv,
    generate_report
)

def load_evaluation_data():
    """
    Load train, validation, and test interaction matrices.

    For final dissertation evaluation, we use:
        train_matrix -> to exclude already-seen movies
        test_matrix  -> as the ground-truth answer key

    The validation matrix is loaded but not used here.
    It was used earlier during model selection.
    """

    train_matrix, valid_matrix, test_matrix = (
        load_interaction_matrices()
    )

    print("Matrices loaded.")

    print(
        "Test interactions:",
        test_matrix.nnz
    )

    return (
        train_matrix,
        valid_matrix,
        test_matrix
    )

def load_recommenders(

    train_matrix

) -> dict:

    """

    Load all recommender models used in Experiment 1.

    Returns

    -------

    dict

        Dictionary mapping model names to

        recommendation functions.

    """

    print("\nLoading recommender models...")

    recommenders = {}

    # ==================================================
    # Popularity Recommender
    # ==================================================

    print("Loading Popularity recommender...")

    # Compute the global popularity ranking once.

    # This ranking is shared by every user.

    _, ranked_movie_indices = (
        compute_popularity_scores(
            train_matrix
        )
    )

    # Create a wrapper that matches the common interface:
    #
    # recommend_fn(user_idx, k)
    #

    recommenders["Popularity"] = (

        lambda user_idx, k:

            recommend_popularity(
                train_matrix=train_matrix,
                ranked_movie_indices=ranked_movie_indices,
                user_idx=user_idx,
                k=k
            )

    )

    print("✓ Popularity recommender loaded.")

    # ==================================================
    # Matrix Factorization
    # ==================================================

    print("Loading Matrix Factorization recommender...")

    # Get the number of users and movies from the training matrix.
    n_users, n_movies = train_matrix.shape

    # Recreate the model architecture.
    mf_model = MatrixFactorization(
        n_users=n_users,
        n_movies=n_movies,
        embedding_dim=config.EMBEDDING_DIM
    )

    # Load the best checkpoint saved during training.
    mf_model.load_state_dict(
        torch.load(
            config.MODELS_OUT_DIR /
            "matrix_factorization_best.pt",
            map_location="cpu"
        )
    )

    # Switch the model to evaluation mode.
    mf_model.eval()

    recommenders["Matrix Factorization"] = (
        lambda user_idx, k:
            recommend_matrix_factorization(
                model=mf_model,
                train_matrix=train_matrix,
                user_idx=user_idx,
                device=torch.device("cpu"),
                k=k
            )
    )
    print("✓ Matrix Factorization recommender loaded.")


    # ==================================================
    # LightGCN
    # ==================================================

    print("Loading LightGCN recommender...")

    # Load the pretrained user embeddings.
    user_embeddings = torch.load(
        config.MODELS_OUT_DIR /
        "lightgcn_user_embeddings.pt"
    )

    # Load the pretrained movie embeddings.
    movie_embeddings = torch.load(
        config.MODELS_OUT_DIR /
        "lightgcn_movie_embeddings.pt"
    )

    recommenders["LightGCN"] = (
        lambda user_idx, k:
            recommend_lightgcn(
                user_embeddings=user_embeddings,
                movie_embeddings=movie_embeddings,
                train_matrix=train_matrix,
                user_idx=user_idx,
                k=k
            )
    )

    print("✓ LightGCN recommender loaded.")

    return recommenders

def evaluate_recommenders(
    recommenders: dict,
    train_matrix,
    test_matrix,
    k_values: list[int]
) -> dict:
    """
    Evaluate every recommender on the test set.

    Parameters
    ----------
    recommenders
        Dictionary containing recommender names
        and recommendation functions.

    train_matrix
        Training interaction matrix.

    test_matrix
        Test interaction matrix used as ground truth.

    k_values
        Ranking cutoffs to evaluate.

    Returns
    -------
    dict
        Evaluation results for every recommender.
    """

    print("\nEvaluating recommenders...")

    all_results = {}

    # Evaluate one recommender at a time.
    for model_name, recommend_fn in recommenders.items():

        print(
            f"\nEvaluating {model_name}..."
        )

        results = evaluate_model(
            train_matrix=train_matrix,
            test_matrix=test_matrix,
            recommend_fn=recommend_fn,
            k_values=k_values
        )

        # Store the metrics using the model
        # name as the dictionary key.
        all_results[model_name] = results

    return all_results


def main():
    """
    Main entry point for Experiment 1.

    For now, this only checks that the evaluation data
    loads correctly. We will add model evaluation step by step.
    """

    #print("\n===================================")
   # print("Experiment 1: Classical Evaluation")
   # print("===================================")

   # (
   #     train_matrix,
   #     valid_matrix,
   #     test_matrix
   # ) = load_evaluation_data()

   # print("\nEvaluation setup:")
   # print("Ground truth: test_matrix")
   # print("K values:", config.K_VALUES)

   # print("\nReady for model evaluation.")

   # recommenders = load_recommenders(
   # train_matrix
  #  )

   # print(
   #     f"\nLoaded {len(recommenders)} recommender(s)."
   # )

    #results = evaluate_recommenders(
   # recommenders=recommenders,
   # train_matrix=train_matrix,
  #  test_matrix=test_matrix,
  #  k_values=config.K_VALUES
  #  )

  #  print(results)

    #save_results_csv(
    #    results=results,
    #    k_values=k_values,
    #    output_path=results_csv
    #)
    
    results_csv = (
        config.OUTPUT_DIR /
        "experiment1_results.csv"
    )

    generate_report(
    results_csv=results_csv,
    experiment_name="experiment1",
    model_order=[
        "Popularity", "Matrix Factorization", "LightGCN"
    ]    )
if __name__ == "__main__":
    main()