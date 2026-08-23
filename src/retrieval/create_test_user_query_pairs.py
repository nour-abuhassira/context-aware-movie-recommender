import pandas as pd

from src.retrieval.build_user_query_pairs import (
    create_user_query_pairs
)

from src import config


def main():

    print("Loading data...")

    test_df = pd.read_csv(
        config.PROCESSED_DATA_DIR / "test.csv"
    )

    queries_df = pd.read_csv(
        config.PROJECT_ROOT/"data"/"test_queries.csv"
    )

    user_activity = (
    test_df.groupby("user_idx")
    .size()
    .reset_index(name="n_test_movies")
    )  
    
    # Keep only users with at least 10 movies
    # in the test set so evaluation is meaningful.
    eligible_users = user_activity[
        user_activity["n_test_movies"] >= 10
    ]

    # Randomly sample users for the experiment.
    # Using a fixed random seed ensures
    # reproducibility.
    #sampled_users = eligible_users.sample(
    #    n=1000,
    #    random_state=42
    #)


    # Create all user-query pairs.
    user_query_pairs = create_user_query_pairs(
        eligible_users,
        queries_df
    )

    print(
    "Eligible Users:",
    len(eligible_users)
    )
   

    # Save the user-query experiment dataset.
    user_query_pairs.to_csv(
        config.OUTPUT_DIR / "test_user_query_pairs.csv",
        index=False
    )

    print(user_query_pairs.shape)
    print(user_query_pairs.head())
    print(
        "\nSaved:",
        config.OUTPUT_DIR / "test_user_query_pairs.csv"
    )


if __name__ == "__main__":
    main()