"""
Reporting utilities for evaluation experiments.

This module converts evaluation results into
publication-ready outputs such as CSV files,
tables, and figures.
"""
from src import config
from pathlib import Path
import pandas as pd

import matplotlib.pyplot as plt

def save_results_csv(
    results: dict,
    k_values: list[int],
    output_path: Path
) -> None:
    """
    Save evaluation results as a tidy CSV file.

    Parameters
    ----------
    results
        Nested dictionary containing the evaluation
        results for every recommender model.

    output_path
        Location where the CSV file will be saved.

    The output CSV follows the structure:

        Model | K | Precision | Recall | NDCG |
        HitRate | MAP | MRR
    """

    rows = []

    # Iterate over every recommender model.
    for model_name, model_results in results.items():

        # Every K value becomes one row.
        for k in k_values:

            rows.append(
                {
                    "Model": model_name,
                    "K": k,
                    "Precision": model_results[f"precision@{k}"],
                    "Recall": model_results[f"recall@{k}"],
                    "NDCG": model_results[f"ndcg@{k}"],
                    "HitRate": model_results[f"hitrate@{k}"],
                    "MAP": model_results[f"map@{k}"],
                    "MRR": model_results[f"mrr@{k}"]
                }
            )

    # Convert rows into a DataFrame.
    results_csv = pd.DataFrame(rows)

    # Save the DataFrame as a CSV file.
    results_csv.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nResults saved to:\n{output_path}"
    )


def create_results_tables(
    results_csv: pd.DataFrame,
    reports_dir: Path,
    experiment_name: str,
    model_order: list[str]
) -> None:
    """
    Create publication-ready tables from the evaluation CSV.

    Parameters
    ----------
    results_csv
        DataFrame containing evaluation results.

    reports_dir
        Directory where the generated tables
        will be saved.

    experiment_name
        Name of the experiment
        (e.g. experiment1).

    model_order
        Order in which models should appear
        in the dissertation tables.
    """

    # =================================================
    # Accuracy metrics table
    # =================================================

    accuracy_table = (
        results_csv
        .pivot(
            index="Model",
            columns="K",
            values=[
                "Precision",
                "Recall"
            ]
        )
    )

    accuracy_table.columns = [

        f"P@{k}"
        if metric == "Precision"
        else f"R@{k}"

        for metric, k
        in accuracy_table.columns
    ]

    accuracy_table = (
        accuracy_table
        .reindex(model_order)
        .dropna(how="all")
        .round(4)
    )

    accuracy_table.to_csv(
        reports_dir /
        f"{experiment_name}_accuracy_table.csv"
    )

    print(
        f"✓ Saved {experiment_name}_accuracy_table.csv"
    )

    # =================================================
    # Ranking metrics table
    # =================================================

    ranking_table = (
        results_csv
        .pivot(
            index="Model",
            columns="K",
            values=[
                "NDCG",
                "HitRate",
                "MAP",
                "MRR"
            ]
        )
    )

    metric_names = {
        "NDCG": "NDCG",
        "HitRate": "HR",
        "MAP": "MAP",
        "MRR": "MRR"
    }

    ranking_table.columns = [

        f"{metric_names[metric]}@{k}"

        for metric, k
        in ranking_table.columns
    ]

    ranking_table = (
        ranking_table
        .reindex(model_order)
        .dropna(how="all")
        .round(4)
    )

    ranking_table.to_csv(
        reports_dir /
        f"{experiment_name}_ranking_table.csv"
    )

    print(
        f"✓ Saved {experiment_name}_ranking_table.csv"
    )


def create_metric_figures(
    results_csv: pd.DataFrame,
    figures_dir: Path,
    model_order: list[str]
) -> None:
    """
    Create publication-ready figures for every evaluation metric.
    """

    print("\nCreating evaluation figures...")

    metrics = [
        "Precision",
        "Recall",
        "NDCG",
        "HitRate",
        "MAP",
        "MRR"
    ]

    for metric in metrics:

        plt.figure(figsize=(8, 6))

        for model_name in model_order:

            model_df = results_csv[
                results_csv["Model"] == model_name
            ]

            if model_df.empty:
                continue

            plt.plot(
                model_df["K"],
                model_df[metric],
                marker="o",
                markersize=7,
                linewidth=2.5,
                label=model_name
            )

        plt.title(
            f"{metric} vs K",
            fontsize=18,
            fontweight="bold"
        )

        plt.xlabel(
            "K",
            fontsize=14
        )

        plt.ylabel(
            metric,
            fontsize=14
        )

        plt.xticks(
            sorted(results_csv["K"].unique()),
            fontsize=12
        )

        plt.yticks(
            fontsize=12
        )

        plt.grid(
            True,
            linestyle="--",
            alpha=0.5
        )

        plt.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            ncol=max(1, len(model_order)),
            fontsize=11
        )

        output_path = (
            figures_dir /
            f"{metric.lower()}.png"
        )

        plt.tight_layout()

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(
            f"✓ Saved {output_path.name}"
        )



def generate_report(
    results_csv: Path,
    experiment_name: str,
    model_order: list[str]
) -> None:
    """
    Generate publication-ready outputs for an experiment.

    Parameters
    ----------
    results_csv
        Path to the experiment results CSV.

    experiment_name
        Name of the experiment.

    model_order
        Order in which models should appear
        in the generated tables and figures.
    """

    print("\nGenerating experiment report...")

    reports_dir = config.REPORTS_DIR
    figures_dir = config.FIGURES_DIR

    # Load evaluation results.
    results_csv = pd.read_csv(
        results_csv
    )

    # Create dissertation tables.
    create_results_tables(
        results_csv=results_csv,
        reports_dir=reports_dir,
        experiment_name=experiment_name,
        model_order=model_order
    )

    # Create dissertation figures.
    create_metric_figures(
        results_csv=results_csv,
        figures_dir=figures_dir,
        model_order=model_order
    )

    print("\nReport generation complete.")


def save_ethical_results_csv(
    results: dict,
    k_values: list[int],
    output_path: Path
) -> None:
    """
    Save the ethical evaluation results as a
    tidy CSV file.

    Research Motivation
    -------------------
    Experiment 3 evaluates recommendation
    quality using beyond-accuracy metrics.

    Unlike Experiments 1 and 2, which report
    recommendation accuracy, this function
    stores the ethical characteristics of the
    generated recommendation lists.

    Parameters
    ----------
    results
        Nested dictionary containing the
        ethical evaluation results for every
        recommender model.

    k_values
        Recommendation cutoffs evaluated.

    output_path
        Location where the CSV file will be
        saved.

    The output CSV follows the structure:

        Model | K |
        Average Recommendation Popularity |
        Novelty |
        Long-Tail Coverage |
        Intra-List Diversity |
        Catalog Coverage
    """

    # -----------------------------------------
    # Convert the nested results dictionary
    # into a tidy table where each row
    # corresponds to one recommender model
    # evaluated at one recommendation cutoff.
    # -----------------------------------------

    rows = []

    # Iterate over every recommender model.
    for model_name, model_results in results.items():

        # Create one row for every K value.
        for k in k_values:

            rows.append(
                {
                    "Model": model_name,
                    "K": k,
                    "average_recommendation_popularity":
                        model_results[
                            f"average_recommendation_popularity@{k}"
                        ],
                    "Novelty":
                        model_results[
                            f"novelty@{k}"
                        ],
                    "Long-Tail Coverage":
                        model_results[
                            f"long_tail_coverage@{k}"
                        ],
                    "Intra-List Diversity":
                        model_results[
                            f"intra_list_diversity@{k}"
                        ],
                    "Catalog Coverage":
                        model_results[
                            f"catalog_coverage@{k}"
                        ]
                }
            )

    # -----------------------------------------
    # Convert the rows into a DataFrame.
    # -----------------------------------------

    results_csv = pd.DataFrame(rows)

    # -----------------------------------------
    # Save the DataFrame as a CSV file.
    # -----------------------------------------

    results_csv.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nEthical evaluation results saved to:\n"
        f"{output_path}"
    )


def create_ethical_results_table(
    results_csv: pd.DataFrame,
    reports_dir: Path,
    experiment_name: str,
    model_order: list[str]
) -> None:
    """
    Create a publication-ready ethical
    evaluation table.

    Research Motivation
    -------------------
    Unlike Experiments 1 and 2, which
    separate accuracy and ranking metrics,
    Experiment 3 evaluates recommendation
    quality using a single family of
    beyond-accuracy metrics.

    Therefore, all ethical metrics are
    presented together in one table.

    Parameters
    ----------
    results_csv
        DataFrame containing the ethical
        evaluation results.

    reports_dir
        Directory where the generated table
        will be saved.

    experiment_name
        Name of the experiment
        (e.g. experiment3).

    model_order
        Order in which recommender models
        should appear in the dissertation.
    """

    # -----------------------------------------
    # Create one publication-ready table where
    # each metric is reported for every
    # recommendation cutoff.
    # -----------------------------------------

    ethical_table = (
        results_csv
        .pivot(
            index="Model",
            columns="K",
            values=[
                "average_recommendation_popularity",
                "novelty",
                "long_tail_coverage",
                "intra_list_diversity",
                "catalog_coverage"
            ]
        )
    )

    # -----------------------------------------
    # Rename columns into dissertation-friendly
    # abbreviations.
    # -----------------------------------------

    metric_names = {
        "average_recommendation_popularity": "ARP",
        "novelty": "Novealty",
        "long_tail_coverage": "LTC",
        "intra_list_diversity": "ILD",
        "catalog_coverage": "CC"
    }

    ethical_table.columns = [

        f"{metric_names[metric]}@{k}"
        for metric, k
        in ethical_table.columns

    ]

    # -----------------------------------------
    # Order recommender models consistently
    # across all experiments.
    # -----------------------------------------

    ethical_table = (
        ethical_table
        .reindex(model_order)
        .dropna(how="all")
        .round(4)
    )

    # -----------------------------------------
    # Save the publication-ready table.
    # -----------------------------------------

    ethical_table.to_csv(
        reports_dir /
        f"{experiment_name}_ethical_table.csv"
    )

    print(
        f"✓ Saved "
        f"{experiment_name}_ethical_table.csv"
    )


def create_ethical_metric_figures(
    results_csv: pd.DataFrame,
    figures_dir: Path,
    model_order: list[str]
) -> None:
    """
    Create publication-ready figures for the
    ethical evaluation metrics.

    Research Motivation
    -------------------
    Experiment 3 evaluates recommendation
    quality using beyond-accuracy metrics.

    For each ethical metric, a line plot is
    generated showing how recommendation
    quality changes across different
    recommendation cutoffs (K).

    Parameters
    ----------
    results_csv
        DataFrame containing the ethical
        evaluation results.

    figures_dir
        Directory where the generated
        figures will be saved.

    model_order
        Order in which recommender models
        should appear in the figures.
    """

    print("\nCreating ethical evaluation figures...")

    metrics = [
        "average_recommendation_popularity",
        "novelty",
        "long_tail_coverage",
        "intra_list_diversity",
        "catalog_coverage"
    ]

    metric_titles = {
        "average_recommendation_popularity":
            "Average Recommendation Popularity",
        "novelty":
            "Novelty",
        "long_tail_coverage":
            "Long-Tail Coverage",
        "intra_list_diversity":
            "Intra-List Diversity",
        "catalog_coverage":
            "Catalog Coverage"
    }

    for metric in metrics:

        plt.figure(figsize=(8, 6))

        for model_name in model_order:

            model_df = results_csv[
                results_csv["Model"] == model_name
            ]

            if model_df.empty:
                continue

            plt.plot(
                model_df["K"],
                model_df[metric],
                marker="o",
                markersize=7,
                linewidth=2.5,
                label=model_name
            )

        plt.title(
            f"{metric_titles[metric]} vs K",
            fontsize=18,
            fontweight="bold"
        )

        plt.xlabel(
            "K",
            fontsize=14
        )

        plt.ylabel(
            metric_titles[metric],
            fontsize=14
        )

        plt.xticks(
            sorted(results_csv["K"].unique()),
            fontsize=12
        )

        plt.yticks(
            fontsize=12
        )

        plt.grid(
            True,
            linestyle="--",
            alpha=0.5
        )

        plt.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            ncol=max(1, len(model_order)),
            fontsize=11
        )

        output_path = (
            figures_dir /
            f"{metric}.png"
        )

        plt.tight_layout()

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(
            f"✓ Saved {output_path.name}"
        )


def generate_ethical_report(
    results_csv: Path,
    experiment_name: str,
    model_order: list[str]
) -> None:
    """
    Generate publication-ready outputs for
    Experiment 3.

    Research Motivation
    -------------------
    Experiment 3 evaluates recommendation
    quality using beyond-accuracy metrics.

    This function generates the publication-
    ready outputs required for the dissertation,
    including:

    - Ethical evaluation table
    - Ethical evaluation figures

    Parameters
    ----------
    results_csv
        Path to the ethical evaluation
        results CSV.

    experiment_name
        Name of the experiment
        (e.g. experiment3).

    model_order
        Order in which recommender models
        should appear in the generated
        table and figures.
    """

    print("\nGenerating ethical evaluation report...")

    reports_dir = config.REPORTS_DIR
    figures_dir = config.FIGURES_DIR

    # -----------------------------------------
    # Load the ethical evaluation results.
    # -----------------------------------------

    #results_csv = pd.read_csv(
    #    results_csv
    #)

    # -----------------------------------------
    # Create the publication-ready ethical
    # evaluation table.
    # -----------------------------------------

    create_ethical_results_table(
        results_csv=results_csv,
        reports_dir=reports_dir,
        experiment_name=experiment_name,
        model_order=model_order
    )

    # -----------------------------------------
    # Create the publication-ready ethical
    # evaluation figures.
    # -----------------------------------------

    create_ethical_metric_figures(
        results_csv=results_csv,
        figures_dir=figures_dir,
        model_order=model_order
    )

    print("\nEthical evaluation report generation complete.")