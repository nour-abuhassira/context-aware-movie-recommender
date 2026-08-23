import pandas as pd
import torch

from src import config
import torch.nn.functional as F

def load_assets():
    """
    Load test_query embeddings,
    movie embeddings,
    and metadata.
    """

    test_query_embeddings = torch.load(
        config.EMBEDDING_OUT_DIR /
        "test_query_embeddings.pt"
    )

    movie_embeddings = torch.load(
        config.EMBEDDING_OUT_DIR /
        "movie_embeddings.pt"
    )

    test_queries_df = pd.read_csv(
        config.PROJECT_ROOT / "data"/
        "test_queries.csv"
    )

    movie_metadata = pd.read_csv(
        config.PROCESSED_DATA_DIR /
        "movie_metadata.csv"
    )

    return (
        test_query_embeddings,
        movie_embeddings,
        test_queries_df,
        movie_metadata
    )

def retrieve_top_k_movies(
    test_query_embedding,
    movie_embeddings,
    k
):
    """
    Retrieve Top-K movies using
    cosine similarity.
    """

    similarities = F.cosine_similarity(
        test_query_embedding.unsqueeze(0),
        movie_embeddings,
        dim=1
    )

    top_scores, top_indices = torch.topk(
        similarities,
        k=k
    )

    return (
        top_indices,
        top_scores
    )

def build_candidate_dataframe(
    test_query_embeddings,
    movie_embeddings,
    test_queries_df,
    movie_metadata
):
    """
    Build Top-K movie candidates for each query.
    """

    rows = []

    for query_row_idx, query_row in test_queries_df.iterrows():

        query_id = query_row["query_id"]
        query_text = query_row["query"]

        top_indices, top_scores = retrieve_top_k_movies(
            test_query_embeddings[query_row_idx],
            movie_embeddings,
            config.TOP_K_CANDIDATES
        )

        for rank, (movie_idx, score) in enumerate(
            zip(top_indices.tolist(), top_scores.tolist()),
            start=1
        ):

            movie_row = movie_metadata.iloc[movie_idx]

            rows.append(
                {
                    "query_id": query_id,
                    "query": query_text,
                    "rank": rank,
                    "movie_idx": movie_row["movie_idx"],
                    "title": movie_row["title"],
                    "genres": movie_row["genres"],
                    "similarity": score
                }
            )

    candidates_df = pd.DataFrame(rows)

    return candidates_df


def main():

    (
        test_query_embeddings,
        movie_embeddings,
        test_queries_df,
        movie_metadata
    ) = load_assets()

    test_query_embeddings = test_query_embeddings.cpu()
    movie_embeddings = movie_embeddings.cpu()
    candidates_df = build_candidate_dataframe(
    test_query_embeddings=test_query_embeddings,
    movie_embeddings=movie_embeddings,
    test_queries_df=test_queries_df,
    movie_metadata=movie_metadata
    )

    print(candidates_df.shape)
    print(candidates_df.head())

    candidates_df.to_csv(
        config.OUTPUT_DIR / "test_query_movie_candidates.csv",
        index=False
    )

    print("Saved test_query_movie_candidates.csv")

if __name__ == "__main__":
    main()