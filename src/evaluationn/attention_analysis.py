import pandas as pd
import matplotlib.pyplot as plt
import torch
from src import config

from src.evaluationn.recommender_interfaces import (
    recommend_fusion
)

def collect_attention_weights(
    fusion_model,
    user_query_pairs,
    query_embeddings,
    user_embeddings,
    batch_size=2048
):
    """
    Compute attention weights for every
    user-query pair in the evaluation set.

    Parameters
    ----------
    fusion_model : AttentionFusionModel
        Trained Attention-Aligned Fusion model.

    user_query_pairs : pd.DataFrame
        Evaluation user-query pairs.

    query_embeddings : torch.Tensor
        Frozen  query embeddings.

    user_embeddings : torch.Tensor
        Frozen LightGCN user embeddings.

    batch_size : int, default=2048
        Number of user-query pairs processed
        in one forward pass.

    Returns
    -------
    pd.DataFrame
        Original user-query pairs with an
        additional attention_weight column.
    """

    print("\nCollecting attention weights...")

    fusion_model.eval()

    # ------------------------------------------
    # Convert indices to tensors.
    # ------------------------------------------

    user_indices = torch.tensor(
        user_query_pairs["user_idx"].values,
        dtype=torch.long
    )

    query_indices = torch.tensor(
        user_query_pairs["query_id"].values - 1,
        dtype=torch.long
    )

    attention_weights = []

    # ------------------------------------------
    # Batch inference.
    # ------------------------------------------

    with torch.no_grad():

        for start in range(
            0,
            len(user_indices),
            batch_size
        ):

            end = min(
                start + batch_size,
                len(user_indices)
            )

            batch_users = user_indices[start:end]

            batch_queries = query_indices[start:end]

            # Retrieve embeddings.
            batch_user_embeddings = (
                user_embeddings[
                    batch_users
                ]
            )

            batch_query_embeddings = (
                query_embeddings[
                    batch_queries
                ]
            )

            # Forward pass.
            _, batch_attention = fusion_model(
                batch_query_embeddings,
                batch_user_embeddings
            )

            attention_weights.extend(
                batch_attention
                .squeeze(1)
                .cpu()
                .tolist()
            )

    # ------------------------------------------
    # Build results DataFrame.
    # ------------------------------------------

    attention_df = (
        user_query_pairs.copy()
    )

    attention_df[
        "attention_weight"
    ] = attention_weights

    print(
        f"Collected attention weights for "
        f"{len(attention_df):,} "
        f"user-query pairs."
    )

    return attention_df

def summarize_attention_weights(
    attention_df
):
    """
    Compute descriptive statistics for the
    learned attention weights.

    Parameters
    ----------
    attention_df : pd.DataFrame
        DataFrame containing the attention
        weights for every user-query pair.

    Returns
    -------
    dict
        Dictionary containing summary
        statistics.
    """

    print("\nAttention Weight Summary")
    print("-" * 35)

    summary = {
        "mean": float(
            attention_df["attention_weight"].mean()
        ),

        "median": float(
            attention_df["attention_weight"].median()
        ),

        "std": float(
            attention_df["attention_weight"].std()
        ),

        "min": float(
            attention_df["attention_weight"].min()
        ),

        "max": float(
            attention_df["attention_weight"].max()
        ),

        "q1": float(
            attention_df["attention_weight"].quantile(0.25)
        ),

        "q3": float(
            attention_df["attention_weight"].quantile(0.75)
        )
    }

    print(
        f"Mean   : {summary['mean']:.4f}"
    )

    print(
        f"Median : {summary['median']:.4f}"
    )

    print(
        f"Std    : {summary['std']:.4f}"
    )

    print(
        f"Min    : {summary['min']:.4f}"
    )

    print(
        f"Q1     : {summary['q1']:.4f}"
    )

    print(
        f"Q3     : {summary['q3']:.4f}"
    )

    print(
        f"Max    : {summary['max']:.4f}"
    )

    return summary

def create_attention_distribution(
    attention_df,
    figures_dir
):
    """
    Create a histogram, mean, median figures showing the distribution
    of learned attention weights.

    Parameters
    ----------
    attention_df : pd.DataFrame
        DataFrame containing the attention
        weights for every user-query pair.

    figures_dir : Path
        Directory where the figure will
        be saved.
    """

    print(
        "\nCreating attention distribution..."
    )

    plt.figure(figsize=(8, 6))

    # ------------------------------------------
    # Histogram attention weight
    # ------------------------------------------

    plt.hist(
        attention_df["attention_weight"],
        bins=30,
        edgecolor="black"
    )

    # ------------------------------------------
    # Mean attention weight
    # ------------------------------------------

    plt.axvline(
        attention_df["attention_weight"].mean(),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean = {attention_df['attention_weight'].mean():.3f}"
    )

    # ------------------------------------------
    # Median attention weight
    # ------------------------------------------

    plt.axvline(
        attention_df["attention_weight"].median(),
        color="green",
        linestyle=":",
        linewidth=2,
        label=f"Median = {attention_df['attention_weight'].median():.3f}"
    )


    plt.title(
        "Distribution of Attention Weights",
        fontsize=18,
        fontweight="bold"
    )

    plt.xlabel(
        "Attention Weight",
        fontsize=14
    )

    plt.ylabel(
        "Frequency",
        fontsize=14
    )

    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.5
    )

    plt.legend(

    loc="upper right",

    fontsize=12
    )

    output_path = (
        figures_dir /
        "attention_distribution.png"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"✓ Saved {output_path.name}"
    )

def get_movie_titles(
    movie_indices,
    movie_lookup
):
    """
    Convert movie indices into movie titles.

    Parameters
    ----------
    movie_indices : list[int]
        List of movie indices.

    movie_lookup : dict
        Mapping:
            movie_idx -> movie title

    Returns
    -------
    list[str]
        Movie titles.
    """

    return [
        movie_lookup.get(
            movie_idx,
            f"Unknown ({movie_idx})"
        )
        for movie_idx in movie_indices
    ]

def generate_case_studies(
    attention_df,
    fusion_model,
    train_matrix,
    user_embeddings,
    movie_embeddings,
    query_embeddings,
    query_movie_candidates,
    movie_lookup
):
    """
    Generate representative qualitative
    case studies for the attention-based
    fusion recommender.

    Three representative scenarios are selected:

    1. Highest attention weight
    2. Attention weight closest to 0.5
    3. Lowest attention weight

    Parameters
    ----------
    attention_df : pd.DataFrame
        Output of collect_attention_weights().

    fusion_model : AttentionFusionModel
        Trained fusion model.

    train_matrix
        Training interaction matrix.

    user_embeddings : torch.Tensor
        Frozen LightGCN user embeddings.

    movie_embeddings : torch.Tensor
        Frozen LightGCN movie embeddings.

    query_embeddings : torch.Tensor
        Frozen query embeddings.

    query_movie_candidates : pd.DataFrame
        Candidate movies for every query.
    
    movie_lookup : pd.DataFrame
        History movies titles.
        

    Returns
    -------
    pd.DataFrame
        Representative case studies.
    """

    print("\nGenerating qualitative case studies...")

    # ------------------------------------------
    # Select representative examples.
    # ------------------------------------------

    highest = attention_df.nlargest(
        1,
        "attention_weight"
    )

    balanced = attention_df.iloc[
        (
            attention_df["attention_weight"] - 0.5
        ).abs().argsort()[:1]
    ]

    lowest = attention_df.nsmallest(
        1,
        "attention_weight"
    )

    selected_cases = [
        ("High Query Attention", highest),
        ("Balanced Attention", balanced),
        ("High User-History Influence", lowest)
    ]

    case_studies = []

    # ------------------------------------------
    # Generate recommendations.
    # ------------------------------------------

    for case_name, case_df in selected_cases:

        sample = case_df.iloc[0]

        user_idx = int(sample["user_idx"])
        query_id = int(sample["query_id"])
        query = sample["query"]

        candidate_movie_indices = (
            query_movie_candidates[
                query_movie_candidates["query_id"] == query_id
            ]["movie_idx"]
            .tolist()
        )

        recommendations, attention_weight = (
            recommend_fusion(
                fusion_model=fusion_model,
                query_embeddings=query_embeddings,
                user_embeddings=user_embeddings,
                movie_embeddings=movie_embeddings,
                train_matrix=train_matrix,
                user_idx=user_idx,
                query_index=query_id - 1,
                candidate_movie_indices=candidate_movie_indices,
                k=10
            )
        )

        # User history
        user_history = (
            train_matrix[user_idx]
            .indices
            .tolist()
        )

        history_titles = get_movie_titles(
            user_history[:20],
            movie_lookup
        )

        recommendation_titles = get_movie_titles(
            recommendations,
            movie_lookup
        )

        

        case_studies.append(
            {
                "Case": case_name,
                "User": user_idx,
                "Query ID": query_id,
                "Query": query,
                "Query Attention Weight": round(
                    attention_weight,
                    4
                ),
                "User History": "; ".join(
                    history_titles
                ),
                "Fusion Recommendations": "; ".join(
                    recommendation_titles
                )
            }
        )

    case_studies = pd.DataFrame(case_studies)

    print(
        f"Generated {len(case_studies)} case studies."
    )

    case_studies.to_csv(
        config.REPORTS_DIR /"case_studies.csv",index=False
    )

    print("✓ Saved case_studies.csv")

    return case_studies