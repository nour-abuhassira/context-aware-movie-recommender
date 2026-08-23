import numpy as np
import torch
import torch.nn.functional as F

def compute_item_popularity(
    train_matrix
):
    """
    Compute the popularity of every movie
    in the training set.

    Research Motivation
    -------------------
    Many beyond-accuracy metrics quantify how
    recommendation algorithms treat popular
    versus niche items.

    Item popularity serves as the foundation
    for metrics such as:

    - Average Recommendation Popularity
    - Novelty
    - Long-tail Coverage

    To avoid information leakage, popularity
    is computed exclusively from the training
    interactions.

    Parameters
    ----------
    train_matrix
        Sparse user-item interaction matrix.

    Returns
    -------
    np.ndarray
        Popularity count for every movie.

        popularity[i] equals the number of
        users who interacted with movie i
        in the training set.
    """

    # --------------------------------------------------
    # Algorithm
    #
    # Count the number of non-zero entries
    # in each movie column.
    #
    # In implicit-feedback recommender systems,
    # every non-zero entry corresponds to one
    # observed user interaction.
    #
    # SciPy's sparse implementation performs
    # this computation efficiently without
    # explicitly iterating over users.
    # --------------------------------------------------

    popularity = np.asarray(
        train_matrix.getnnz(axis=0)
    )

    return popularity


def catalog_coverage(
    recommended_items,
    n_movies
):
    """
    Compute Catalog Coverage.

    Research Motivation
    -------------------
    Catalog Coverage measures the proportion of
    the item catalog that is recommended across
    all users.

    Unlike accuracy metrics, which evaluate
    recommendation relevance for individual
    users, Catalog Coverage evaluates the
    recommender as a whole by quantifying how
    broadly it utilizes the available catalog.

    Higher coverage indicates that recommendations
    are distributed across a larger portion of the
    catalog rather than concentrating on a small
    set of popular items.

    Parameters
    ----------
    recommended_items : iterable
        Recommended movie indices collected
        across all evaluated users.

    n_movies : int
        Total number of movies in the catalog.

    Returns
    -------
    float
        Catalog Coverage in the range [0, 1].
    """

    # --------------------------------------------------
    # Algorithm
    #
    # Coverage measures unique exposure.
    #
    # A Python set automatically removes duplicate
    # movie recommendations, ensuring that each
    # recommended movie contributes only once,
    # regardless of how many users received it.
    # --------------------------------------------------

    unique_movies = set(
        recommended_items
    )

    return len(unique_movies) / n_movies


def get_recommendation_popularity(
    recommended_items,
    item_popularity
):
    """
    Retrieve the popularity values of
    a recommendation list.

    Research Motivation
    -------------------
    Several beyond-accuracy metrics begin by
    retrieving the popularity of the recommended
    items.

    This helper centralizes that operation,
    avoiding duplicated code and ensuring
    consistency across all popularity-based
    evaluation metrics.

    Parameters
    ----------
    recommended_items : np.ndarray
        Recommended movie indices.

    item_popularity : np.ndarray
        Popularity of every movie computed
        from the training interactions.

    Returns
    -------
    np.ndarray
        Popularity values corresponding
        to the recommended movies.
    """

    # --------------------------------------------------
    # Algorithm
    #
    # NumPy supports vectorized indexing,
    # allowing the popularity of all
    # recommended movies to be retrieved
    # in a single operation.
    #
    # This is considerably more efficient
    # than iterating through the
    # recommendation list in Python.
    # --------------------------------------------------

    return item_popularity[
        recommended_items
    ]


def average_recommendation_popularity(
    recommended_items,
    item_popularity
):
    """
    Compute the Average Recommendation Popularity (ARP)
    for one user's recommendation list.

    Research Motivation
    -------------------
    Popularity bias is one of the most widely studied
    issues in recommender systems.

    Average Recommendation Popularity quantifies how
    popular the recommended items are on average.

    Lower ARP values generally indicate that the
    recommender exposes users to less popular
    (potentially more novel) items.

    Parameters
    ----------
    recommended_items : np.ndarray
        Ranked recommendation list for one user.

    item_popularity : np.ndarray
        Popularity count of every movie,
        computed from the training interactions.

    Returns
    -------
    float
        Average popularity of the recommended movies.
    """

    # --------------------------------------------------
    # Algorithm
    #
    # Retrieve the popularity of every recommended
    # movie and compute the arithmetic mean.
    #
    # Popularity values are precomputed once from
    # the training interaction matrix, making each
    # lookup an O(1) operation.
    #
    # This implementation follows the standard
    # definition of Average Recommendation
    # Popularity used in recommender-system
    # evaluation.
    # --------------------------------------------------

    popularity_scores = (
    get_recommendation_popularity(
        recommended_items,
        item_popularity
    )
    )

    return float(
        np.mean(
            popularity_scores
        )
    )


def novelty_at_k(
    recommended_items,
    item_popularity,
    total_interactions
):
    """
    Compute the Self-Information Novelty
    of one recommendation list.

    Research Motivation
    -------------------
    Novelty measures how unexpected the
    recommended items are.

    Following the information-theoretic
    definition, rarer items contain more
    information than popular items.

    This implementation follows the
    self-information formulation commonly
    adopted in recommender-system literature.

    Parameters
    ----------
    recommended_items : np.ndarray
        Recommended movie indices.

    item_popularity : np.ndarray
        Popularity of every movie computed
        from the training interactions.

    total_interactions : int
        Total number of interactions in the
        training set.

    Returns
    -------
    float
        Average Self-Information Novelty.
    """

    # --------------------------------------------------
    # Algorithm
    #
    # Step 1:
    # Retrieve the popularity of each
    # recommended movie.
    #
    # Step 2:
    # Convert popularity into an empirical
    # probability by dividing by the total
    # number of training interactions.
    #
    # Step 3:
    # Compute the self-information
    #
    #     -log2(P)
    #
    # Step 4:
    # Average the novelty values across
    # all recommended movies.
    #
    # Movies with lower popularity have
    # lower probability and therefore
    # higher novelty.
    # --------------------------------------------------

    popularity_scores = (
    get_recommendation_popularity(
        recommended_items,
        item_popularity
    )
)

    probabilities = (
        popularity_scores /
        total_interactions
    )

    novelty_scores = -np.log2(
        probabilities + 1e-12
    )

    return float(
        np.mean(
            novelty_scores
        )
    )


def build_long_tail_items(
    item_popularity,
    head_fraction=0.80
):
    """
    Identify long-tail movies based on the
    cumulative interaction distribution.

    Research Motivation
    -------------------
    Movie popularity typically follows a
    long-tail distribution in which a small
    number of highly popular movies account
    for most user interactions.

    Rather than using an arbitrary popularity
    threshold (e.g., the median), this function
    defines the popularity head as the smallest
    subset of movies responsible for a specified
    fraction of all interactions.

    The remaining movies are considered
    long-tail items.

    Parameters
    ----------
    item_popularity : np.ndarray
        Popularity of every movie computed
        from the training interactions.

    head_fraction : float, default=0.80
        Fraction of interactions defining
        the popularity head.

    Returns
    -------
    set
        Set containing the movie indices
        belonging to the long tail.
    """

    # --------------------------------------------------
    # Algorithm
    #
    # 1. Sort movies by popularity in descending order.
    # 2. Compute the cumulative interaction count.
    # 3. Find the smallest set of movies accounting
    #    for 'head_fraction' of all interactions.
    # 4. Everything after this point is considered
    #    part of the long tail.
    #
    # This approach follows the long-tail principle
    # commonly adopted in recommender-system
    # evaluation and adapts naturally to different
    # popularity distributions.
    # --------------------------------------------------

    # Total number of interactions.
    total_interactions = np.sum(
        item_popularity
    )

    # Movies sorted from most to least popular.
    sorted_indices = np.argsort(
        -item_popularity
    )

    sorted_popularity = item_popularity[
        sorted_indices
    ]

    # Running total of interactions.
    cumulative_interactions = np.cumsum(
        sorted_popularity
    )

    # Interaction threshold defining the head.
    interaction_threshold = (
        head_fraction *
        total_interactions
    )

    # First movie where the cumulative
    # interactions exceed the threshold.
    head_end = np.searchsorted(
        cumulative_interactions,
        interaction_threshold
    )

    # Movies after the head belong
    # to the long tail.
    long_tail_movies = set(
        sorted_indices[
            head_end + 1:
        ]
    )

    head_movies = set(
        sorted_indices[
            :head_end + 1
        ]
    )

    return head_movies, long_tail_movies


def long_tail_coverage(
    recommended_items,
    long_tail_movies
):
    """
    Compute the proportion of recommended
    movies belonging to the long tail.

    Parameters
    ----------
    recommended_items : np.ndarray
        Recommendation list for one user.

    long_tail_movies : set
        Movie indices identified as
        long-tail items.

    Returns
    -------
    float
        Fraction of recommendations
        belonging to the long tail.
    """

    long_tail_flags = [
        movie in long_tail_movies
        for movie in recommended_items
    ]

    return float(
        np.mean(
            long_tail_flags
        )
    )


def intra_list_diversity(
    recommended_items,
    movie_embeddings
):
    """
    Compute Intra-List Diversity (ILD)
    for a recommendation list.

    Research Motivation
    -------------------
    Intra-List Diversity (ILD) measures how
    different the recommended movies are
    from one another.

    Unlike accuracy metrics, which compare
    recommendations against relevant items,
    ILD evaluates the internal diversity of
    the recommendation list itself.

    In this dissertation, similarity is
    computed using the learned LightGCN
    movie embeddings rather than metadata
    (e.g., genres). These embeddings capture
    collaborative relationships learned from
    user interactions and therefore provide
    a richer representation of semantic
    similarity between movies.

    A higher ILD indicates that the
    recommendation list contains a broader
    variety of movies.

    Parameters
    ----------
    recommended_items : list[int]
        Ranked recommendation list.

    movie_embeddings : torch.Tensor
        Learned LightGCN movie embeddings.

    Returns
    -------
    float
        Intra-List Diversity.
    """

    # --------------------------------------------------
    # Algorithm
    #
    # Step 1
    # Retrieve the embeddings of the
    # recommended movies.
    #
    # Step 2
    # Normalize every embedding to have
    # unit L2 norm.
    #
    # After normalization,
    #
    #     cosine_similarity(x, y)
    #
    # becomes equivalent to
    #
    #     x · y
    #
    # allowing cosine similarities to be
    # computed efficiently using matrix
    # multiplication.
    #
    # Step 3
    # Compute the complete pairwise cosine
    # similarity matrix.
    #
    # Step 4
    # Extract only the upper triangular
    # portion of the matrix (excluding the
    # diagonal) so that every unique movie
    # pair contributes exactly once.
    #
    # Step 5
    # Compute the average pairwise
    # similarity.
    #
    # Step 6
    # Convert similarity into diversity:
    #
    #     ILD = 1 − Average Similarity
    #
    # Higher values therefore indicate more
    # diverse recommendation lists.
    # --------------------------------------------------

    # Retrieve the embeddings of the
    # recommended movies.
    recommendation_embeddings = movie_embeddings[
        recommended_items
    ]

    # Normalize embeddings so cosine
    # similarity equals the dot product.
    recommendation_embeddings = F.normalize(
        recommendation_embeddings,
        p=2,
        dim=1
    )

    # Compute pairwise cosine similarities
    # using matrix multiplication.
    similarity_matrix = torch.matmul(
        recommendation_embeddings,
        recommendation_embeddings.T
    )

    # Extract only the unique movie pairs.
    upper_triangle = torch.triu_indices(
        similarity_matrix.size(0),
        similarity_matrix.size(1),
        offset=1
    )

    pairwise_similarities = similarity_matrix[
        upper_triangle[0],
        upper_triangle[1]
    ]

    # Average pairwise similarity.
    average_similarity = pairwise_similarities.mean()

    # Convert similarity into diversity.
    ild = 1.0 - average_similarity

    return ild.item()


def evaluate_user_ethics(
    recommended_items,
    item_popularity,
    long_tail_items,
    movie_embeddings
):
    """
    Compute user-level ethical metrics
    for a single recommendation list.

    Research Motivation
    -------------------
    Ethical recommendation quality is
    evaluated at two different levels.

    User-level metrics measure the
    properties of an individual user's
    recommendation list, whereas global
    metrics evaluate the recommender
    across all users.

    This function computes only the
    user-level metrics.

    Global metrics such as Catalog
    Coverage are computed later by
    evaluate_ethical_model().

    Parameters
    ----------
    recommended_items : list[int]
        Ranked recommendation list.

    item_popularity : np.ndarray
        Popularity of every movie.

    long_tail_items : set
        Movies belonging to the long tail.

    movie_embeddings : torch.Tensor
        Learned LightGCN movie embeddings.

    Returns
    -------
    dict
        Dictionary containing the
        user-level ethical metrics.
    """

    # -----------------------------------------
    # Algorithm
    #
    # Step 1
    # Compute Average Recommendation
    # Popularity.
    #
    # Step 2
    # Compute Self-Information
    # Novelty.
    #
    # Step 3
    # Compute Long-Tail Coverage.
    #
    # Step 4
    # Compute Intra-List Diversity.
    #
    # Step 5
    # Return all metrics as a
    # dictionary.
    # -----------------------------------------

    # Total number of interactions.
    total_interactions = np.sum(
        item_popularity
    )
    results = {

        "average_recommendation_popularity":
            average_recommendation_popularity(
                recommended_items,
                item_popularity
            ),

        "novelty":
            novelty_at_k(
                recommended_items,
                item_popularity,
                total_interactions
            ),

        "long_tail_coverage":
            long_tail_coverage(
                recommended_items,
                long_tail_items
            ),

        "intra_list_diversity":
            intra_list_diversity(
                recommended_items,
                movie_embeddings
            )
    }

    return results


def evaluate_ethical_model(
    recommend_fn,
    test_user_query_pairs,
    item_popularity,
    long_tail_items,
    movie_embeddings,
    k_values
):
    """
    Evaluate the ethical performance of
    a recommender model.

    Research Motivation
    -------------------
    Ethical evaluation differs from
    traditional recommendation accuracy
    evaluation.

    Rather than comparing recommendations
    against relevant items, this function
    evaluates recommendation quality using
    beyond-accuracy metrics describing
    popularity bias, novelty, diversity
    and catalog exposure.

    User-level metrics are first computed
    for every recommendation list and are
    then averaged across all evaluation
    samples.

    Global metrics, such as Catalog
    Coverage, are computed after every
    recommendation list has been generated.

    Parameters
    ----------
    recommend_fn : callable
        Function that returns Top-K
        recommendations.

    test_user_query_pairs : pandas.DataFrame
        Evaluation dataset containing
        test_user-query pairs.

    item_popularity : np.ndarray
        Popularity of every movie.

    long_tail_items : set
        Movie indices belonging to
        the long tail.

    movie_embeddings : torch.Tensor
        Learned LightGCN movie embeddings.

    k_values : list[int]
        Recommendation cutoffs to evaluate.

        Recommendations are generated once
        using the maximum cutoff and then
        truncated for each smaller K. This
        avoids recomputing recommendation
        rankings multiple times and ensures
        identical recommendations across
        evaluation cutoffs.

    Returns
    -------
    dict
        Ethical evaluation metrics.
    """

    # --------------------------------------------------
    # Algorithm
    #
    # Step 1
    # Initialize storage for all
    # user-level ethical metrics.
    #
    # Step 2
    # Initialize a set containing every
    # unique recommended movie.
    #
    # Step 3
    # Iterate through every evaluation
    # user-query pair.
    #
    # Step 4
    # Generate Top-K recommendations.
    #
    # Step 5
    # Compute user-level ethical metrics.
    #
    # Step 6
    # Store the metric values.
    #
    # Step 7
    # Update the global recommendation
    # set for Catalog Coverage.
    #
    # Step 8
    # Average all user-level metrics.
    #
    # Step 9
    # Compute Catalog Coverage.
    #
    # Step 10
    # Return the final evaluation results.
    # --------------------------------------------------

    # --------------------------------------------------
    # Generate recommendations only once using the
    # largest evaluation cutoff.
    #
    # Smaller recommendation lists are obtained by
    # truncating the Top-max(K) ranking.
    # --------------------------------------------------

    max_k = max(k_values)

    # --------------------------------------------------
    # Store user-level ethical metrics separately for
    # every evaluation cutoff.
    # --------------------------------------------------

    metric_scores = {
        k: {
            "average_recommendation_popularity": [],
            "novelty": [],
            "long_tail_coverage": [],
            "intra_list_diversity": []
        }
        for k in k_values

    }

    # --------------------------------------------------
    # Store the unique recommended movies separately
    # for each evaluation cutoff.
    #
    # This is required because Catalog Coverage depends
    # on K.
    # --------------------------------------------------

    recommended_movies = {
        k: set()
        for k in k_values
    }

    # -----------------------------------------
    # Evaluate every recommendation task.
    # -----------------------------------------

    for i, row in enumerate(test_user_query_pairs.itertuples()):
        
        if i % 1000 == 0:
            print(f"Processed {i}/{len(test_user_query_pairs)}")

        recommended_items = recommend_fn(
            row.user_idx,
            row.query_id,
            max_k
        )

        # --------------------------------------------------
        # Compute ethical metrics for every evaluation
        # cutoff using progressively larger prefixes of
        # the same recommendation ranking.
        # --------------------------------------------------

        for k in k_values:

            current_recommendations = recommended_items[:k]

            user_metrics = evaluate_user_ethics(
                recommended_items=current_recommendations,
                item_popularity=item_popularity,
                long_tail_items=long_tail_items,
                movie_embeddings=movie_embeddings
            )

            for metric_name, metric_value in user_metrics.items():
                metric_scores[k][metric_name].append(
                    metric_value
                )
            recommended_movies[k].update(
                current_recommendations
            )

    results = {}

    for k in k_values:

        average_metrics = {
            metric: float(np.mean(values))
            for metric, values in metric_scores[k].items()
        }

        average_metrics["catalog_coverage"] = (
            catalog_coverage(
                recommended_movies[k],
                len(item_popularity)
            )
        )

        results[k] = {
            "metrics": average_metrics,
            "raw_scores": metric_scores[k]
        }

    return results


def evaluate_ethical_model_user_level(
    recommend_fn,
    test_user_query_pairs,
    item_popularity,
    long_tail_items,
    movie_embeddings,
    k_values,
    contextual_model
):
    """
    Evaluate the ethical performance of a
    recommender at the user level.

    Research Motivation
    -------------------
    Unlike the task-level evaluation, where
    every user-query pair is treated as an
    independent recommendation task, this
    evaluation considers each user as the
    unit of analysis.

    For non-contextual recommenders (e.g.,
    LightGCN), recommendations are generated
    once for each user.

    For contextual recommenders (e.g., the
    Attention-Aligned Fusion model),
    recommendations are generated for every
    query associated with the user and the
    resulting ethical metrics are averaged
    before contributing to the overall
    evaluation.

    This protocol ensures that every user
    contributes equally to the final ethical
    evaluation while still allowing
    contextual recommenders to express their
    behaviour across multiple user intents.

    Returns
    -------
    dict
        User-level ethical evaluation
        results.
    """

    # --------------------------------------------------
    # Generate recommendations once using the largest
    # evaluation cutoff.
    # --------------------------------------------------

    max_k = max(k_values)

    # --------------------------------------------------
    # Group all evaluation queries belonging to the
    # same user.
    #
    # Each iteration therefore processes one user.
    # --------------------------------------------------

    grouped_users = (
        test_user_query_pairs
        .groupby("user_idx")
    )

    # test
    print(
            f"Evaluating {len(grouped_users)} users."
        )

    # --------------------------------------------------
    # Store user-level ethical metrics separately for
    # every evaluation cutoff.
    # --------------------------------------------------

    metric_scores = {
        k: {
            "average_recommendation_popularity": [],
            "novelty": [],
            "long_tail_coverage": [],
            "intra_list_diversity": []
        }
        for k in k_values
    }

    # --------------------------------------------------
    # Store the unique recommended movies separately
    # for every evaluation cutoff.
    #
    # Required later for Catalog Coverage.
    # --------------------------------------------------

    recommended_movies = {
        k: set()
        for k in k_values
    }

    # --------------------------------------------------
    # Evaluate one user at a time.
    # --------------------------------------------------

    for i, (user_idx, user_queries) in enumerate(
        grouped_users
    ):

        if i % 1000 == 0:
            print(
                f"Processed {i}/{len(grouped_users)} users"
            )

        # ==============================================
        # Non-contextual recommender
        # ==============================================

        if not contextual_model:

            # ------------------------------------------
            # Generate one recommendation list for the
            # current user.
            #
            # Since non-contextual recommenders ignore
            # the query, a single recommendation list is
            # sufficient for all user intents.
            # ------------------------------------------

            recommended_items = recommend_fn(
                user_idx,
                None,
                max_k
            )

            # ------------------------------------------
            # Compute ethical metrics for every
            # evaluation cutoff.
            # ------------------------------------------

            for k in k_values:

                current_recommendations = (
                    recommended_items[:k]
                )

                user_metrics = (
                    evaluate_user_ethics(
                        recommended_items=
                            current_recommendations,
                        item_popularity=
                            item_popularity,
                        long_tail_items=
                            long_tail_items,
                        movie_embeddings=
                            movie_embeddings
                    )
                )

                # Store one metric value for this user.
                for (
                    metric_name,
                    metric_value
                ) in user_metrics.items():

                    metric_scores[k][
                        metric_name
                    ].append(
                        metric_value
                    )

                # Update Catalog Coverage.
                recommended_movies[k].update(
                    current_recommendations
                )   
        
        # ==============================================
        # Contextual recommender
        # ==============================================

        else:

            # ------------------------------------------
            # Store the ethical metrics computed for
            # every query associated with the current
            # user.
            #
            # These temporary values will later be
            # averaged so that each user contributes
            # exactly one metric vector to the final
            # evaluation.
            # ------------------------------------------

            # test
            if i == 0:
                print(
                    f"User {user_idx} has "
                    f"{len(user_queries)} queries."
                    )
            user_metric_scores = {
                k: {
                    "average_recommendation_popularity": [],
                    "novelty": [],
                    "long_tail_coverage": [],
                    "intra_list_diversity": []
                }
                for k in k_values
            }

            # ------------------------------------------
            # Evaluate every query belonging to the
            # current user.
            # ------------------------------------------

            for row in user_queries.itertuples():

                recommended_items = recommend_fn(
                    user_idx,
                    row.query_id,
                    max_k
                )

                # --------------------------------------
                # Compute ethical metrics for every
                # evaluation cutoff.
                # --------------------------------------

                for k in k_values:

                    current_recommendations = (
                        recommended_items[:k]
                    )

                    query_metrics = (
                        evaluate_user_ethics(
                            recommended_items=
                                current_recommendations,
                            item_popularity=
                                item_popularity,
                            long_tail_items=
                                long_tail_items,
                            movie_embeddings=
                                movie_embeddings
                        )
                    )

                    # Store the metrics computed for
                    # the current query.
                    for (
                        metric_name,
                        metric_value
                    ) in query_metrics.items():

                        user_metric_scores[k][
                            metric_name
                        ].append(
                            metric_value
                        )

                    # Update the global recommendation
                    # set used later to compute Catalog
                    # Coverage.
                    recommended_movies[k].update(
                        current_recommendations
                    )

            # ------------------------------------------
            # Average the ethical metrics across all
            # queries belonging to the current user.
            #
            # This produces one ethical metric vector
            # for the current user.
            # ------------------------------------------

            for k in k_values:

                for metric_name, values in (
                    user_metric_scores[k].items()
                ):

                    metric_scores[k][
                        metric_name
                    ].append(
                        float(
                            np.mean(values)
                        )
                    )
    
    results = {}

    for k in k_values:

        average_metrics = {
            metric: float(np.mean(values))
            for metric, values in metric_scores[k].items()
        }

        average_metrics["catalog_coverage"] = (
            catalog_coverage(
                recommended_movies[k],
                len(item_popularity)
            )
        )

        results[k] = {
            "metrics": average_metrics,
            "raw_scores": metric_scores[k]
        }

    return results

            

