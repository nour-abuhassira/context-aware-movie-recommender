"""
Data preprocessing pipeline for the MovieLens 20M recommendation project.

This script prepares raw MovieLens data for modelling by:
- Loading ratings, movies, and tags
- Cleaning and filtering user-generated tags
- Aggregating tags into movie-level semantic descriptions
- Creating a merged movie metadata table
- Saving processed outputs
"""

import pandas as pd
import config

def load_raw_data():
    """
    Load the core MovieLens 20M datasets.

    Returns
    -------
    ratings : pandas.DataFrame
        User-movie rating interactions.
    movies : pandas.DataFrame
        Movie titles and genres.
    tags : pandas.DataFrame
        User-generated descriptive tags.
    """
    print("Loading raw datasets...")

    ratings = pd.read_csv(config.RAW_DATA_DIR / "ratings.csv")
    movies = pd.read_csv(config.RAW_DATA_DIR / "movies.csv")
    tags = pd.read_csv(config.RAW_DATA_DIR / "tags.csv")

    print(f"Ratings shape: {ratings.shape}")
    print(f"Movies shape: {movies.shape}")
    print(f"Tags shape: {tags.shape}")

    return ratings, movies, tags

def clean_tags(tags: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and filter user-generated tags.

    The cleaning process:
    - Removes missing tags
    - Normalizes text to lowercase
    - Removes leading/trailing whitespace
    - Filters administrative and systemic noise using regex
    - Removes manually identified noise tags
    - Removes year-based metadata
    - Removes corrupted/non-ASCII tags
    - Removes duplicate movie-tag pairs
    """
    print("Cleaning tags...")

    # Remove rows where the tag is missing
    clean_tags_df = tags.dropna(subset=["tag"]).copy()
    
    # Create a normalized version of the tag:
    # - convert to lowercase
    # - remove leading/trailing spaces
    clean_tags_df["tag_clean"] = clean_tags_df["tag"].str.lower().str.strip()
    
    # Regex patterns representing clearly non-contextual noise
    noise_patterns = [
        r"\bbd-r\b",
        r"\bdvd\b",
        r"\bblu[- ]?ray\b",
        r"\bcriterion\b",
        r"\b70mm\b",
        r"\bmy collection\b",
        r"\bowned\b",
        r"\bto watch\b",
        r"\bimdb top\b",
        r"\btop 250\b",
        r"\bless than \d+ ratings\b",
    ]
    # Combine all patterns into one OR-based regex
    combined_noise_pattern = "|".join(noise_patterns)

    # Mark tags that match any noise pattern
    clean_tags_df["is_noise"] = clean_tags_df["tag_clean"].str.contains(
        combined_noise_pattern,
        regex=True,
        na=False,
    )

    # Keep only tags that are not marked as noise
    clean_tags_df = clean_tags_df[
        ~clean_tags_df["is_noise"]
    ].copy()

    # Exact tags identified manually as noise
    manual_noise_tags = ["clv", "3d", "bd-r"]

    # Remove tags that exactly match the manual noise list
    clean_tags_df = clean_tags_df[
        ~clean_tags_df["tag_clean"].isin(manual_noise_tags)
    ].copy()

    # Remove tags containing years such as 1900 or 2099
    clean_tags_df = clean_tags_df[
            ~clean_tags_df["tag_clean"].str.contains(
                r"\b(?:19|20)\d{2}\b",
                regex=True,
                na=False,
            )
        ].copy()
    
    # Remove corrupted or non-ASCII tags
    clean_tags_df = clean_tags_df[
        clean_tags_df["tag_clean"].str.isascii()
    ].copy()

    # Remove duplicate movie-tag pairs
    clean_tags_df = clean_tags_df.drop_duplicates(
        subset=["movieId", "tag_clean"]
    ).copy()

    # Print the number of remaining cleaned tag rows
    print(f"Cleaned tag rows: {len(clean_tags_df):,}")

    # Return the cleaned DataFrame
    return clean_tags_df

def aggregate_tags(clean_tags_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate cleaned tags into a single text field for each movie.

    Parameters
    ----------
    clean_tags_df : pandas.DataFrame
        Cleaned tag DataFrame containing `movieId` and `tag_clean`.

    Returns
    -------
    pandas.DataFrame
        DataFrame with:
        - movieId
        - tag_text
    """
    print("Aggregating tags by movie...")

    # Group tags by movie and combine unique tags into one string
    movie_tag_text = (
        clean_tags_df
        .groupby("movieId")["tag_clean"]
        .apply(lambda x: " ".join(sorted(set(x))))
        .reset_index(name="tag_text")
    )

    # Print the number of movies that have semantic tag descriptions
    print(f"Movies with aggregated tag text: {len(movie_tag_text):,}")

    return movie_tag_text

def filter_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Filter ratings to keep positive user-item interactions.

    Returns
    -------
    pandas.DataFrame
        Filtered ratings containing only ratings greater than or
        equal to config.MIN_RATING.
    """
  
    print(f"Filtering ratings with rating >= {config.MIN_RATING}...")

    # Keep only ratings that represent positive user preference
    filtered_ratings = ratings[
        ratings["rating"] >= config.MIN_RATING
        ].copy()

    print(f"Original ratings: {len(ratings):,}")
    print(f"Filtered ratings: {len(filtered_ratings):,}")

    return filtered_ratings

def filter_users(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Keep users with at least the configured minimum number of interactions.

    MovieLens 20M already contains users with at least 20 ratings, so this
    step mainly confirms consistency and keeps the preprocessing pipeline
    explicit.
    """
    print(
        f"Filtering users with at least "
        f"{config.MIN_USER_INTERACTIONS} interactions..."
    )

    user_counts = ratings["userId"].value_counts()
    valid_users = user_counts[
        user_counts >= config.MIN_USER_INTERACTIONS
    ].index

    filtered_ratings = ratings[
        ratings["userId"].isin(valid_users)
    ].copy()

    print(f"Users before filtering: {ratings['userId'].nunique():,}")
    print(f"Users after filtering: {filtered_ratings['userId'].nunique():,}")
    print(f"Ratings after user filtering: {len(filtered_ratings):,}")

    return filtered_ratings

def encode_ids(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    Encode userId and movieId into continuous integer indices.

    This creates:
    - user_idx for model-ready user identifiers
    - movie_idx for model-ready movie identifiers
    """
    print("Encoding user and movie IDs...")

    ratings = ratings.copy()

    ratings["user_idx"] = ratings["userId"].astype("category").cat.codes
    ratings["movie_idx"] = ratings["movieId"].astype("category").cat.codes

    print(f"Encoded users: {ratings['user_idx'].nunique():,}")
    print(f"Encoded movies: {ratings['movie_idx'].nunique():,}")

    return ratings

def build_movie_metadata(
    movies: pd.DataFrame,
    movie_tag_text: pd.DataFrame,
    encoded_ratings: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge movie metadata, aggregated tag text, encoded movie indices,
    and construct item-level text representations.

    Parameters
    ----------
    movies : pandas.DataFrame
        Movie metadata containing movieId, title, and genres.
    movie_tag_text : pandas.DataFrame
        Aggregated tag text containing movieId and tag_text.
    encoded_ratings : pandas.DataFrame
        Encoded interaction data containing movieId and movie_idx.

    Returns
    -------
    pandas.DataFrame
        Movie metadata table containing movieId, movie_idx, title,
        genres, tag_text, and item_text.
    """
    print("Building movie metadata...")

     # Extract unique movieId to movie_idx mapping from encoded interactions
    movie_mapping = (
        encoded_ratings[["movieId", "movie_idx"]]
        .drop_duplicates()
        .copy()
    )

    # Keep only movies that exist in the processed interaction data
    movie_metadata = movies.merge(
        movie_mapping,
        on="movieId",
        how="inner"
    )

    # Add cleaned aggregated tag text
    movie_metadata = movie_metadata.merge(
        movie_tag_text,
        on="movieId",
        how="left"
    )
    
    # Replace missing tag text with empty string
    movie_metadata["tag_text"] = movie_metadata["tag_text"].fillna("")

    # Convert genres from "Action|Sci-Fi" to "Action Sci-Fi"
    movie_metadata["genres_text"] = (
        movie_metadata["genres"]
        .fillna("")
        .str.replace("|", " ", regex=False)
    )

    # Create the final text representation used later for embeddings
    movie_metadata["item_text"] = (
        movie_metadata["title"].fillna("") +
        ". Genres: " +
        movie_metadata["genres_text"] +
        ". Tags: " +
        movie_metadata["tag_text"] +
        "."
    )

    # Keep final columns only
    movie_metadata = movie_metadata[
        ["movieId", "movie_idx", "title", "genres", "tag_text", "item_text"]
    ]
    
    # Sort by movie_idx so row order matches embedding order later
    movie_metadata = (
        movie_metadata
        .sort_values("movie_idx")
        .reset_index(drop=True)
    )

    print(f"Movie metadata shape: {movie_metadata.shape}")

    return movie_metadata

def split_interactions(ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split interactions into train, validation, and test sets.

    The split is random but reproducible using config.RANDOM_SEED.
    """
    print("Splitting interactions into train, validation, and test sets...")

    # Shuffle the ratings randomly
    ratings = ratings.sample(
        frac=1,
        random_state=config.RANDOM_SEED
    ).reset_index(drop=True)

    n_total = len(ratings)
    n_train = int(n_total * config.TRAIN_RATIO)
    n_valid = int(n_total * config.VALID_RATIO)

    train = ratings.iloc[:n_train].copy()
    valid = ratings.iloc[n_train:n_train + n_valid].copy()
    test = ratings.iloc[n_train + n_valid:].copy()

    print(f"Train interactions: {len(train):,}")
    print(f"Validation interactions: {len(valid):,}")
    print(f"Test interactions: {len(test):,}")

    return train, valid, test


def save_processed_data(
    movie_metadata: pd.DataFrame,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    """
    Save all processed datasets to the processed data directory.
    """
    print("Saving processed datasets...")

    # Create the output directory if it does not already exist
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Save movie metadata
    movie_metadata.to_csv(
        config.PROCESSED_DATA_DIR / "movie_metadata.csv",
        index=False
    )

    # Save interaction splits
    train.to_csv(
        config.PROCESSED_DATA_DIR / "train.csv",
        index=False
    )

    valid.to_csv(
        config.PROCESSED_DATA_DIR / "valid.csv",
        index=False
    )

    test.to_csv(
        config.PROCESSED_DATA_DIR / "test.csv",
        index=False
    )

    print(f"Processed files saved to: {config.PROCESSED_DATA_DIR}")

def main() -> None:
    """
    Run the full preprocessing pipeline.
    """
    ratings, movies, tags = load_raw_data()

    clean_tags_df = clean_tags(tags)
    movie_tag_text = aggregate_tags(clean_tags_df)

    positive_ratings = filter_ratings(ratings)
    user_filtered_ratings = filter_users(positive_ratings)
    encoded_ratings = encode_ids(user_filtered_ratings)

    movie_metadata = build_movie_metadata(movies, movie_tag_text, encoded_ratings)

    train, valid, test = split_interactions(encoded_ratings)

    save_processed_data(
        movie_metadata=movie_metadata,
        train=train,
        valid=valid,
        test=test,
    )

    print("Preprocessing completed successfully.")


if __name__ == "__main__":
    main()