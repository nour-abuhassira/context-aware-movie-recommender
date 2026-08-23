"""
Training script for the Query Aligned Fusion Model.

The fusion model combines:
1. Query embeddings
2. Frozen LightGCN user embeddings

LightGCN user and movie embeddings are kept frozen.
Only the query projection and attention gate are trained.
"""

import random

import pandas as pd
import torch

from src import config
from src.retrieval.attention_fusion_model import (
    AttentionFusionModel
)

from src.datasets.query_aligned_fusion_dataset import (
    QueryAlignedFusionDataset
)

from torch.utils.data import DataLoader
from sklearn.model_selection import (
    train_test_split
)


def load_training_assets():
    """
    Load all assets required for
    query_aligned fusion model training.

    Returns
    -------
    tuple
        Training assets.
    """

    # Load train interactions.
    train_df = pd.read_csv(
        config.PROCESSED_DATA_DIR / "train.csv"
    )

    # Load user-query pairs.
    user_query_pairs = pd.read_csv(
        config.OUTPUT_DIR / "user_query_pairs.csv"
    )

    # Load query_relevance labels.
    query_relevance_labels = pd.read_csv(
        config.OUTPUT_DIR /
        "query_relevance_labels.csv"
    )

    # Load frozen query embeddings.
    query_embeddings = torch.load(
        config.EMBEDDING_OUT_DIR /
        "query_embeddings.pt"
    )

    # Load frozen LightGCN user embeddings.
    user_embeddings = torch.load(
        config.MODELS_OUT_DIR /
        "lightgcn_user_embeddings.pt"
    )

    # Load frozen LightGCN movie embeddings.
    movie_embeddings = torch.load(
        config.MODELS_OUT_DIR /
        "lightgcn_movie_embeddings.pt"
    )

    return (
        train_df,
        user_query_pairs,
        query_relevance_labels,
        query_embeddings,
        user_embeddings,
        movie_embeddings
    )

def create_dataloader(
    user_query_pairs,
    query_relevance_labels
):
    """
    Create DataLoader for
    query-aligned fusion training.
    """

    print(
        "\nCreating Query-Aligned DataLoader..."
    )

    dataset = (
        QueryAlignedFusionDataset(
            user_query_pairs=user_query_pairs,
            query_relevance_labels=query_relevance_labels
        )
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    print(
        f"Training Samples: {len(dataset):,}"
    )

    print(
        f"Batch Size: {config.BATCH_SIZE}"
    )
    return dataloader


def compute_batch_loss(
    users,
    query_ids,
    positive_movies,
    negative_movies,
    fusion_model,
    query_embeddings,
    user_embeddings,
    movie_embeddings,
    user_positive_movies
):
    """

    Compute BPR loss for one batch using

    query-aware positive and negative movies.

    Parameters

    ----------

    users : torch.Tensor

        User indices.

    query_ids : torch.Tensor

        Query indices.

    positive_movies : torch.Tensor

        Positive movie indices.

    negative_movies : torch.Tensor

        Negative movie indices.

    fusion_model : AttentionFusionModel

        Fusion model.

    query_embeddings : torch.Tensor

        Frozen query embeddings.

    user_embeddings : torch.Tensor

        Frozen LightGCN user embeddings.

    movie_embeddings : torch.Tensor

        Frozen LightGCN movie embeddings.

    Returns

    -------

    torch.Tensor

        Batch loss.

    """

    # Keep everything on CPU for now
    # to avoid device mismatch issues.
    users = users.cpu()
    query_ids = query_ids.cpu()
    positive_movies = positive_movies.cpu()
    negative_movies = negative_movies.cpu()


    # Retrieve query embeddings for the batch.
    query_batch_embeddings = query_embeddings[
        query_ids - 1   
    ].cpu()

    # Retrieve frozen LightGCN user embeddings.
    user_batch_embeddings = user_embeddings[
        users
    ].cpu()

    # Retrieve positive movie embeddings.
    positive_movie_embeddings = movie_embeddings[
        positive_movies
    ].cpu()

    # Retrieve negative movie embeddings.
    negative_movie_embeddings = movie_embeddings[
        negative_movies
    ].cpu()

    # Create fused user-query representation.
    fused_embeddings, attention_weights = fusion_model(
        query_batch_embeddings,
        user_batch_embeddings
    )

    # Compute qyery scores 
    query_positive_scores = compute_movie_scores(
        fused_embeddings,
        positive_movie_embeddings
    )
    query_negative_scores = compute_movie_scores(
        fused_embeddings,
        negative_movie_embeddings
    )

    # Compute query loss.
    query_loss = compute_bpr_loss(
        query_positive_scores,
        query_negative_scores
    )

    # Compute user scores 
    user_positive_batch = torch.tensor(
    [
        sample_positive_movie(
            user.item(),
            user_positive_movies
        )
        for user in users
    ],
    dtype=torch.long
    )

    user_negative_batch = torch.randint(
    0,
    movie_embeddings.shape[0],
    (len(users),),
    dtype=torch.long
    )   
    
    user_positive_embeddings = movie_embeddings[
    user_positive_batch
    ].cpu()

    user_negative_embeddings = movie_embeddings[
        user_negative_batch
    ].cpu()

    user_positive_scores = compute_movie_scores(
    fused_embeddings,
    user_positive_embeddings
    )

    user_negative_scores = compute_movie_scores(
        fused_embeddings,
        user_negative_embeddings
    )

    # Compute user loss 
    user_loss = compute_bpr_loss(
    user_positive_scores,
    user_negative_scores
    )

    # focus more on the query
    query_weight = 0.7
    user_weight = 0.3

    total_loss = (
        query_weight * query_loss
        +
        user_weight * user_loss
    )

    return total_loss    




def compute_bpr_loss(
    positive_scores,
    negative_scores
):
    """
    Compute Bayesian Personalized Ranking loss.

    The model is trained to give a higher score
    to the positive movie than to the negative movie.

    Parameters
    ----------
    positive_scores : torch.Tensor
        Scores for positive movies.

    negative_scores : torch.Tensor
        Scores for negative movies.

    Returns
    -------
    torch.Tensor
        BPR loss.
    """

    # Difference between positive and negative scores.
    score_difference = (
        positive_scores
        - negative_scores
    )

    # BPR loss.
    loss = -torch.mean(
        torch.log(
            torch.sigmoid(
                score_difference
            ) + 1e-8
        )
    )

    return loss

def compute_movie_scores(
    fused_embeddings,
    movie_embeddings
):
    """
    Compute interaction scores between
    fused user-query representations
    and movie embeddings.

    Parameters
    ----------
    fused_embeddings : torch.Tensor
        Shape:
        [batch_size, 64]

    movie_embeddings : torch.Tensor
        Shape:
        [batch_size, 64]

    Returns
    -------
    torch.Tensor
        Movie scores.
    """

    scores = torch.sum(
        fused_embeddings
        * movie_embeddings,
        dim=1
    )

    return scores


def split_user_query_pairs(
    user_query_pairs
):
    """
    Split user-query pairs into
    train and validation sets.
    """

    train_pairs, valid_pairs = (
        train_test_split(
            user_query_pairs,
            test_size=0.2,
            random_state=42
        )
    )

    print(
        "\nTrain Pairs:",
        len(train_pairs)
    )

    print(
        "Validation Pairs:",
        len(valid_pairs)
    )

    return (
        train_pairs,
        valid_pairs
    )

def compute_validation_loss(
    fusion_model,
    validation_loader,
    query_embeddings,
    user_embeddings,
    movie_embeddings,
    user_positive_movies
):
    """
    Compute average validation loss.
    """

    fusion_model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for (users, query_ids, positive_movies, negative_movies) in validation_loader:

            loss = compute_batch_loss(
                users=users,
                query_ids=query_ids,
                positive_movies=positive_movies,
                negative_movies=negative_movies,
                fusion_model=fusion_model,
                query_embeddings=query_embeddings,
                user_embeddings=user_embeddings,
                movie_embeddings=movie_embeddings,
                user_positive_movies=user_positive_movies
            )

            total_loss += loss.item()

    return (
        total_loss /
        len(validation_loader)
    )

def build_user_positive_movie_lookup(
    train_df
):
    """
    Build a lookup table mapping each
    user to the movies they interacted
    with in the training set.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training interactions.

    Returns
    -------
    dict
        {
            user_idx: [movie_idx, ...]
        }
    """

    user_positive_movies = (
        train_df
        .groupby("user_idx")["movie_idx"]
        .apply(list)
        .to_dict()
    )

    return user_positive_movies

def sample_positive_movie(
    user_idx,
    user_positive_movies
):
    """
    Sample a positive movie from
    the user's interaction history.

    Parameters
    ----------
    user_idx : int
        User index.

    user_positive_movies : dict
        Mapping:
        user_idx -> list[movie_idx]

    Returns
    -------
    int
        Positive movie index.
    """

    positive_movie = random.choice(
        user_positive_movies[
            user_idx
        ]
    )

    return positive_movie

def sample_negative_movie(
    user_idx,
    user_positive_movies,
    n_movies
):
    """
    Sample a movie that the user
    has not interacted with.
    """

    positive_movies = set(
        user_positive_movies[user_idx]
    )

    negative_movie = random.randint(
        0,
        n_movies - 1
    )

    while negative_movie in positive_movies:

        negative_movie = random.randint(
            0,
            n_movies - 1
        )

    return negative_movie


def train_fusion_model(
    fusion_model,
    train_loader,
    validation_loader,
    query_embeddings,
    user_embeddings,
    movie_embeddings,
    user_positive_movies
):
    """
    Train the Attention Fusion Model.
    """

    print(
        "\nTraining Fusion Model..."
    )

    # Use CPU for now.
    device = torch.device(
        "cpu"
    )

    fusion_model = fusion_model.to(
        device
    )

    # Optimizer only updates:
    # - query projection
    # - attention gate
    optimizer = torch.optim.Adam(
        fusion_model.parameters(),
        lr=config.LEARNING_RATE
    )

    best_validation_loss = float(
        "inf"
    )

    epochs_without_improvement = 0

    for epoch in range(
        config.EPOCHS
    ):

        fusion_model.train()

        total_train_loss = 0.0

        # -------------------------
        # Training Loop
        # -------------------------
        for (users, query_ids, positive_movies, negative_movies) in train_loader:

            optimizer.zero_grad()

            loss = compute_batch_loss(
                users=users,
                query_ids=query_ids,
                positive_movies=positive_movies,
                negative_movies=negative_movies,
                fusion_model=fusion_model,
                query_embeddings=query_embeddings,
                user_embeddings=user_embeddings,
                movie_embeddings=movie_embeddings,
                user_positive_movies=user_positive_movies
            )

            loss.backward()

            optimizer.step()

            total_train_loss += (
                loss.item()
            )

        average_train_loss = (
            total_train_loss
            /
            len(train_loader)
        )

        # -------------------------
        # Validation
        # -------------------------
        validation_loss = (
            compute_validation_loss(
                fusion_model=fusion_model,
                validation_loader=validation_loader,
                query_embeddings=query_embeddings,
                user_embeddings=user_embeddings,
                movie_embeddings=movie_embeddings,
                user_positive_movies=user_positive_movies
            )
        )

        # -------------------------
        # Early Stopping
        # -------------------------
        if (
            validation_loss
            <
            best_validation_loss
        ):

            best_validation_loss = (
                validation_loss
            )

            epochs_without_improvement = 0

            best_model_path = (
                config.MODELS_OUT_DIR
                /
                "attention_aligned_fusion_best.pt"
            )

            torch.save(
                fusion_model.state_dict(),
                best_model_path
            )

        else:

            epochs_without_improvement += 1

        print(
            f"Epoch {epoch+1}/{config.EPOCHS} "
            f"- Train Loss: {average_train_loss:.6f} "
            f"- Validation Loss: {validation_loss:.6f}"
        )

        if (
            epochs_without_improvement
            >=
            config.PATIENCE
        ):

            print(
                "\nEarly stopping triggered."
            )

            break

    # Load best model.
    fusion_model.load_state_dict(
        torch.load(
            config.MODELS_OUT_DIR
            /
            "attention_aligned_fusion_best.pt"
        )
    )

    return fusion_model
def main():

    print(
        "Loading training assets..."
    )

    (
        train_df,
        user_query_pairs,
        query_relevance_labels,
        query_embeddings,
        user_embeddings,
        movie_embeddings
    ) = load_training_assets()

    # Build lookup table.
    user_positive_movies = (
        build_user_positive_movie_lookup(
            train_df
        )
    )

    train_pairs, valid_pairs = (
        split_user_query_pairs(
            user_query_pairs
        )
    )

    train_loader = create_dataloader(
        train_pairs,
        query_relevance_labels
    )

    validation_loader = create_dataloader(
        valid_pairs,
        query_relevance_labels
    )

    fusion_model = (
        AttentionFusionModel()
    )

    fusion_model = train_fusion_model(
    fusion_model=fusion_model,
    train_loader=train_loader,
    validation_loader=validation_loader,
    query_embeddings=query_embeddings,
    user_embeddings=user_embeddings,
    movie_embeddings=movie_embeddings,
    user_positive_movies=user_positive_movies
)

if __name__ == "__main__":
    main()