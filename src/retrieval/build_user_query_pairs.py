import pandas as pd

from src import config

def create_user_query_pairs(
    sampled_users,
    queries_df
):
    """
    Create all user-query combinations.

    Parameters
    ----------
    sampled_users : pd.DataFrame
        Sampled users for the experiment.

    queries_df : pd.DataFrame
        Query dataset.

    Returns
    -------
    pd.DataFrame
        Cartesian product of users and queries.
    """

    user_query_pairs = (
        sampled_users[
            ["user_idx"]
        ]
        .merge(
            queries_df[
                ["query_id", "query"]
            ],
            how="cross"
        )
    )

    return user_query_pairs

def main():

    print("Loading data...")

    test_df = pd.read_csv(
        config.PROCESSED_DATA_DIR / "test.csv"
    )

    queries_df = pd.read_csv(
        config.OUTPUT_DIR / "context_representation.csv"
    )

    user_activity = (
    test_df.groupby("user_idx")
    .size()
    .reset_index(name="n_test_movies")
    )  

    #print("\nUser Activity Statistics")
    #print(user_activity["n_test_movies"].describe())

    # Keep only users with at least 10 movies
    # in the test set so evaluation is meaningful.
    eligible_users = user_activity[
        user_activity["n_test_movies"] >= 10
    ]

    # Display how many users satisfy the criterion.
    #print(
    #    "\nEligible Users:",
    #    len(eligible_users)
    #)
    
    # Randomly sample users for the experiment.
    # Using a fixed random seed ensures
    # reproducibility.
    #sampled_users = eligible_users.sample(
    #    n=1000,
    #    random_state=42
    #)

    # Inspect a few sampled users.
    #print(
    #    "\nSample Users:"
    #)

    #print(
    #    sampled_users.head()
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
    
    #print(
    #    "\nUser-Query Pairs Shape:",
    #    user_query_pairs.shape
    #)
    #print(
    #    "\nUser-Query Pair Examples:"
    #)
    #print(
    #    user_query_pairs.head()
    #)

    # Save the user-query experiment dataset.
    user_query_pairs.to_csv(
        config.OUTPUT_DIR / "user_query_pairs.csv",
        index=False
    )

    print(
        "\nSaved:",
        config.OUTPUT_DIR / "user_query_pairs.csv"
    )


if __name__ == "__main__":
    main()