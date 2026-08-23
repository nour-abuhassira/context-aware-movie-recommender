"""
Dataset for training the
Attention Fusion Model.

Each sample contains:

(user_idx, query_id)

"""

import random
import torch
from torch.utils.data import Dataset
import pandas as pd
from src import config

class QueryAlignedFusionDataset(Dataset):
    """
    Dataset for query_aware fusion model training.
    """

    def __init__(
    self,
    user_query_pairs,
    query_relevance_labels
):
        """
        Initialize the Dataset.

        Parameters
        ----------
        user_query_pairs : pd.DataFrame
            DataFrame containing:
            - user_idx
            - query_id
            - query
        query_relevance_labels : pd.DataFrame
            DataFrame containing:
            - query_id
            - movie_idx
            - label
        """

        self.user_query_pairs = (
            user_query_pairs
        )
        self.query_relevance_labels = (
            query_relevance_labels
        )
        self.positive_lookup = (
            self.build_positive_lookup()
        )
        self.negative_lookup = (
            self.build_negative_lookup()
        )

    def build_positive_lookup(self):
        """
        Build query -> positive movies lookup.
        Returns
        -------
        dict
        """

        positive_df = (self.query_relevance_labels[
                        self.query_relevance_labels["label"]==1
                        ]
        )
        positive_lookup = (
            positive_df
            .groupby("query_id")[
                "movie_idx"
            ]
            .apply(list)
            .to_dict()
        )

        return positive_lookup
    
    def build_negative_lookup(self):
        """
        Build query -> negative movies lookup.
        Returns
        -------
        dict
        """

        negative_df = (self.query_relevance_labels[
                        self.query_relevance_labels["label"]==0
                        ]
        )
        negative_lookup = (
            negative_df
            .groupby("query_id")[
                "movie_idx"
            ]
            .apply(list)
            .to_dict()
        )

        return negative_lookup

    def __len__(self):
        """
        Return the total number of
        user-query pairs available
        for training.

        Returns
        -------
        int
            Dataset size.
        """

        return len(
            self.user_query_pairs
        )


    def __getitem__(
    self,
    idx
):
        """
        Return one training sample.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        tuple
            (
                user_idx,
                query_id,
                positive_movie_idx,
                negative_movie_idx
            )
        """

        # Retrieve the row corresponding
        # to the requested sample.
        row = self.user_query_pairs.iloc[
            idx
        ]

        # Extract user identifier.
        user_idx = row["user_idx"]

        # Extract query identifier.
        query_id = row["query_id"]

        # Extract positive movie.
        positive_movie = random.choice(
            self.positive_lookup[
                query_id
            ]
        )

        # Extract negative movie.
        negative_movie = random.choice(
            self.negative_lookup[
                query_id
            ]
        )


        return (
            torch.tensor(
                user_idx,
                dtype=torch.long
            ),
            torch.tensor(
                query_id,
                dtype=torch.long
            ),
            torch.tensor(
                positive_movie,
                dtype=torch.long
            ),
            torch.tensor(
                negative_movie,
                dtype=torch.long
            )
        )
    
if __name__ == "__main__":

    user_query_pairs = pd.read_csv( config.OUTPUT_DIR /"user_query_pairs.csv" )

    query_relevance_labels = pd.read_csv(

        config.OUTPUT_DIR /

        "query_relevance_labels.csv"

    )

    dataset = QueryAlignedFusionDataset(

        user_query_pairs=user_query_pairs,

        query_relevance_labels=query_relevance_labels

    )

    

    user_idx, query_id, positive_movie, negative_movie = (
    dataset[0]
    )

    print(
        "\nUser:",
        user_idx.item()
    )

    print(
        "Query:",
        query_id.item()
    )

    print(
        "Positive Movie:",
        positive_movie.item()
    )

    print(
        "Negative Movie:",
        negative_movie.item()
    )