
from pathlib import Path

import pandas as pd
import torch

from src import config
from src.retrieval.attention_fusion_model import AttentionFusionModel

from src.context_representation.generate_context_embeddings import (
    load_embedding_model,
    generate_embeddings,
)


def load_assets():
    """
    Load all trained models and assets required
    for production recommendation inference.
    """

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("Loading recommendation system...")

    # 1. Load frozen LightGCN embeddings
    user_embeddings = torch.load(
        config.MODELS_OUT_DIR / "lightgcn_user_embeddings.pt",
        map_location=device,
        weights_only=True,
    )

    movie_embeddings = torch.load(
        config.MODELS_OUT_DIR / "lightgcn_movie_embeddings.pt",
        map_location=device,
        weights_only=True,
    )

    # 2. Load the final trained attention fusion model
    fusion_model = AttentionFusionModel(
        query_dim=config.QUERY_DIM,
        user_dim=config.EMBEDDING_DIM,
    )

    checkpoint_path = (
        config.MODELS_OUT_DIR
        / "attention_aligned_fusion_best_balance.pt"
    )

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    fusion_model.load_state_dict(state_dict)

    # Move the fusion model to the selected device
    fusion_model = fusion_model.to(device)

    fusion_model.eval()

    # 3. Load the BGE semantic embedding model
    embedding_model = load_embedding_model()
    embedding_model = embedding_model.to(device)

    # 4. Load movie metadata
    movie_metadata = pd.read_csv(
        config.PROCESSED_DATA_DIR / "movie_metadata.csv"
    )

    print("\nDevice verification:")
    print("Selected device:", device)
    print("Fusion model:", next(fusion_model.parameters()).device)
    print("User embeddings:", user_embeddings.device)
    print("Movie embeddings:", movie_embeddings.device)
    print("BGE model:", next(embedding_model.parameters()).device)
    print("All assets loaded successfully.")

    return {
        "device": device,
        "user_embeddings": user_embeddings,
        "movie_embeddings": movie_embeddings,
        "fusion_model": fusion_model,
        "embedding_model": embedding_model,
        "movie_metadata": movie_metadata,
    }


def encode_query(query, embedding_model):

    embeddings = generate_embeddings(
        [query],
        embedding_model
    )

    if not isinstance(embeddings, torch.Tensor):
        embeddings = torch.tensor(embeddings)

    embeddings = embeddings.float()

    device = next(embedding_model.parameters()).device
    embeddings = embeddings.to(device)

    if embeddings.shape != (1, config.QUERY_DIM):
        raise ValueError(
            f"Unexpected query embedding shape: {embeddings.shape}"
        )

    return embeddings