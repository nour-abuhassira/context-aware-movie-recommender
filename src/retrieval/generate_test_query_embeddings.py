import os
import sys
import pandas as pd
import torch

from src.context_representation.generate_context_embeddings import (
    load_embedding_model,
    generate_embeddings
)

from sentence_transformers import (

    SentenceTransformer

)

# Allow imports from src/
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

SRC_DIR = os.path.join(PROJECT_ROOT, "src")

sys.path.append(SRC_DIR)

from src import config

def load_test_queries():
    """
    Load held-out test queries.
    """

    test_queries = pd.read_csv(
        config.PROJECT_ROOT / "data"/ 
        "test_queries.csv"
    )

    print(
        "Test Queries Shape:",
        test_queries.shape
    )
    return test_queries

def main():

    test_queries = (
        load_test_queries()
    )

    model = (
        load_embedding_model()
    )

    test_query_embeddings = (
        generate_embeddings(
            test_queries["query"].tolist(),
            model
        )
    )

    print(
        "Test Query Embeddings Shape:",
        test_query_embeddings.shape
    )

    torch.save(
        test_query_embeddings,
        config.EMBEDDING_OUT_DIR/
        "test_query_embeddings.pt"
    )

    test_queries["query_id"].to_csv(
        config.EMBEDDING_OUT_DIR/
        "test_query_ids.csv",
        index=False
    )

    print(
        "\nTest query embeddings saved."
    )

if __name__ == "__main__":
    main()