import numpy as np
import pandas as pd
import os
import sys
import torch 

from sentence_transformers import SentenceTransformer
# Allow imports from src/
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

SRC_DIR = os.path.join(PROJECT_ROOT, "src")

sys.path.append(SRC_DIR)

from src import config

def load_context_representation():
    """
    Load context representation.
    """

    df = pd.read_csv(
        config.OUTPUT_DIR/"context_representation.csv"
    )
    print("Shape:", df.shape)

    return df

def load_embedding_model():
    """
    Load semantic embedding model.
    """

    print("Loading embedding model...")

    model = SentenceTransformer(
        config.SEMANTIC_MODEL_NAME
    )

    print("Model loaded.")

    return model


def load_movie_metadata():
    """
    Load processed movie metadata containing item_text.
    """

    movie_metadata = pd.read_csv(
        config.PROCESSED_DATA_DIR / "movie_metadata.csv"
    )

    print("Movie metadata loaded.")
    print(f"Shape: {movie_metadata.shape}")
    return movie_metadata


def generate_embeddings(
    query,
    model
):
    """
    Generate query embedding.
    """

    embedding = model.encode(
        query,
        convert_to_tensor=True,
        show_progress_bar=True
    )

    return embedding
def main():

    context_representation = load_context_representation()
    model = load_embedding_model()
    movie_metadata = load_movie_metadata()

    # query embeddings
    query_embeddings = generate_embeddings(
        context_representation["query"].to_list(),
        model
    )
    print("Query embeddings shape:",query_embeddings.shape)

    print("Generating context embeddings...")

    # context embeddings
    context_embeddings = generate_embeddings(
        context_representation["context_text"].to_list(),
        model
    )
    print("Context embeddings shape:",context_embeddings.shape)


    # movie embeddings
    movie_embeddings = generate_embeddings(
        movie_metadata,
        model
    )
    print("Movie embeddings shape:",movie_embeddings.shape)


    

    torch.save(
    query_embeddings,
    config.EMBEDDING_OUT_DIR/"query_embeddings.pt"
    )

    torch.save(
        context_embeddings,
        config.EMBEDDING_OUT_DIR/"context_embeddings.pt"
    )

    torch.save(
        movie_embeddings,
        config.EMBEDDING_OUT_DIR/"movie_embeddings.pt"
    )

    context_representation["query_id"].to_csv(
        config.EMBEDDING_OUT_DIR/"query_ids.csv",
        index=False
    )

if __name__ == "__main__":
    main()