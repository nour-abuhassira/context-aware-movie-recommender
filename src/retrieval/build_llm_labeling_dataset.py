import pandas as pd

from src import config


def load_candidates():

    candidates_df = pd.read_csv(
        config.OUTPUT_DIR /
        "query_movie_candidates.csv"
    )

    return candidates_df

def build_prompt(
    query,
    candidate_movies
):
    """
    Build LLM prompt.
    """

    movie_list = []

    for _, row in candidate_movies.iterrows():

        movie_list.append(
            f"{row['movie_idx']} | "
            f"{row['title']} |"
            f"{row['genres']}"
        )

    movie_text = "\n".join(
        movie_list
    )

    prompt = f"""
Query:
{query}

Candidate Movies:

{movie_text}

Task:

1. Select the 10 movies that best satisfy the query.
2. Select the 10 movies that are clearly poor matches for the query and would likely disappoint a user making this request.
3. When selecting negatives, prefer movies that differ substantially from the user's intent.
4. Return ONLY valid movie_idx values in JSON format:

{{
    "positives": [],
    "negatives": []
}}
"""

    return prompt

def build_labeling_dataset(
    candidates_df
):
    """
    Create one prompt
    per query.
    """

    rows = []

    for query_id, group in (
        candidates_df.groupby(
            "query_id"
        )
    ):

        query = (
            group["query"]
            .iloc[0]
        )

        prompt = build_prompt(
            query=query,
            candidate_movies=group
        )

        rows.append(
            {
                "query_id": query_id,
                "query": query,
                "prompt": prompt
            }
        )

    return pd.DataFrame(
        rows
    )

def main():

    candidates_df = (
        load_candidates()
    )

    labeling_df = (
       build_labeling_dataset(
        candidates_df
       )
    )

    print(
        labeling_df.shape
    )

    #print(
    #    labeling_df.iloc[0]["prompt"]
    #)

    labeling_df.to_csv(
        config.OUTPUT_DIR /
        "llm_labeling_dataset.csv",
        index=False
    )

    print(
        "\nSaved:"
    )

    print(
        config.OUTPUT_DIR /
        "llm_labeling_dataset.csv"
    )  


if __name__ == "__main__":
    main()