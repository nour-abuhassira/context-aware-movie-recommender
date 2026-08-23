import pandas as pd
import sys
import os

import ast

# Allow imports from src/
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

SRC_DIR = os.path.join(PROJECT_ROOT, "src")

sys.path.append(SRC_DIR)

from src import config

def context_to_text(row):

    parts = []

    if pd.notna(row["genres"]) and row["genres"]:
        parts.append(f"Genres: {row['genres']}")

    if pd.notna(row["moods"]) and row["moods"]:
        parts.append(f"Moods: {row['moods']}")

    if pd.notna(row["social_context"]) and row["social_context"]:
        parts.append(
            f"Social Context: {row['social_context']}"
        )

    if pd.notna(row["time_context"]) and row["time_context"]:
        parts.append(
            f"Time Context: {row['time_context']}"
        )

    if pd.notna(row["intent"]) and row["intent"]:
        parts.append(
            f"Intent: {row['intent']}"
        )

    return ". ".join(parts)

def parse_list(value):

    #print("BEFORE:", value)
    #print("BEFORE TYPE:", type(value))

    result = ast.literal_eval(value)

    #print("AFTER:", result)
    #print("AFTER TYPE:", type(result))

    return result

def context_to_text(row):

    parts = []

    reference_movies = parse_list(row["reference_movies"])
    genres = parse_list(row["genres"])
    moods = parse_list(row["moods"])
    social = parse_list(row["social_context"])
    time_ctx = parse_list(row["time_context"])
    decade = parse_list(row["decade"])
    query_style = parse_list(row["query_style"])


    # Reference Movies
    if reference_movies:
        parts.append(
            f"Reference Movies: {', '.join(reference_movies)}"
        )
    # Genres  
    if genres:
        parts.append(
            f"Genres: {', '.join(genres)}"
        )
    # Moods
    if moods:
        parts.append(
            f"Moods: {', '.join(moods)}"
        )
    # Social Context
    if social:
        parts.append(
            f"Social Context: {', '.join(social)}"
        )

    # Time Context
    if time_ctx:
        parts.append(
            f"Time Context: {', '.join(time_ctx)}"
        )

    # Decade
    if decade:
        parts.append(
            f"Decade: {', '.join(decade)}"
        )
    # Intent
    if row["intent"]:
        parts.append(
            f"Intent: {row['intent']}"
        )

    # Sentiment Strength
    if (
        pd.notna(row["sentiment_strength"])
        and row["sentiment_strength"]
    ):
        parts.append(
            f"Sentiment Strength: {row['sentiment_strength']}"
        )
    # Query Style    
    if query_style:
        parts.append(
            f"Query Style: {', '.join(query_style)}"
        )

    return ". ".join(parts)


def main():

    df = pd.read_csv(config.OUTPUT_DIR/"context_extraction_predictions.csv")
    df["context_text"] = df.apply(
        context_to_text,
        axis=1
    )
    df.to_csv(
    config.OUTPUT_DIR/ "context_representation.csv",
    index=False
)

if __name__ == "__main__":
    main()