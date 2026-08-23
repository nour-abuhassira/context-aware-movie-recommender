from openai import OpenAI 
import os
import pandas as pd
from src import config
import json
from dotenv import load_dotenv

load_dotenv()

def load_labeling_dataset():
    """
    Load prompts used for
    query relevance labeling.

    Returns
    -------
    pd.DataFrame
        Query prompts dataset.
    """

    labeling_df = pd.read_csv(
        config.OUTPUT_DIR /
        "test_llm_labeling_dataset.csv"
    )
    print(
        "Shape:",
        labeling_df.shape
    )

    return labeling_df

def get_labels_from_llm(
    prompt,
    client
):
    """
    Generate positive and negative
    movie labels using OpenAI.

    Parameters
    ----------
    prompt : str
        LLM prompt.

    client : OpenAI
        OpenAI client.

    Returns
    -------
    str
        Raw OpenAI response.
    """

    response = (
        client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0
        )
    )

    response_text = (
        response
        .choices[0]
        .message
        .content
    )

    return response_text


def parse_labels(
    response_text
):
    """
    Parse OpenAI JSON response.

    Parameters
    ----------
    response_text : str
        Raw OpenAI response.

    Returns
    -------
    tuple
        positives,
        negatives
    """
    response_text = (

        response_text
        .strip()
        .replace("```json", "")
        .replace("```", "")
        .strip()
    )
    labels = json.loads(
        response_text
    )
    positives = (
        labels["positives"]
    )
    negatives = (
        labels["negatives"]
    )

    return (
        positives,
        negatives
    )

def create_label_rows(
    query_id,
    positives,
    negatives
):
    """
    Convert labels into rows.

    Returns
    -------
    list[dict]
    """

    rows = []

    for movie_idx in positives:

        rows.append(
            {
                "query_id": query_id,
                "movie_idx": movie_idx,
                "label": 1
            }
        )

    for movie_idx in negatives:

        rows.append(
            {
                "query_id": query_id,
                "movie_idx": movie_idx,
                "label": 0
            }
        )

    return rows

def build_query_labels(
    labeling_df,
    client
):
    """
    Generate labels for all queries.

    Parameters
    ----------
    labeling_df : pd.DataFrame
        LLM labeling prompts.

    client : OpenAI
        OpenAI client.

    Returns
    -------
    pd.DataFrame
        Query relevance labels.
    """

    all_rows = []

    for _, row in labeling_df.iterrows():

        query_id = row["query_id"]

        prompt = row["prompt"]

        print(
            f"Processing Query {query_id}"
        )

        response_text = (
            get_labels_from_llm(
                prompt,
                client
            )
        )

        print(
            "\nRAW RESPONSE:"
        )

        print(
            response_text
        )
        positives, negatives = (
            parse_labels(
                response_text
            )
        )

        label_rows = (
            create_label_rows(
                query_id=query_id,
                positives=positives,
                negatives=negatives
            )
        )

        all_rows.extend(
            label_rows
        )

    labels_df = pd.DataFrame(
        all_rows
    )

    return labels_df

def save_query_labels(
    labels_df
):
    """
    Save query labels.
    """

    output_path = (
        config.OUTPUT_DIR /
        "test_query_relevance_labels.csv"
    )
    labels_df.to_csv(
        output_path,
        index=False
    )
    print(
        "\nSaved:"
    )
    print(
        output_path
    )

def main():

    print(
        "Loading labeling dataset..."
    )

    labeling_df = (
        load_labeling_dataset()
    )

    print(
        "\nCreating OpenAI client..."
    )

    client = OpenAI(
        api_key=os.getenv(
            "OPENAI_API_KEY"
        )
    )
    print(
        "\nGenerating labels..."
    )

    labels_df = (
        build_query_labels(
            labeling_df=labeling_df,
            client=client
        )
    )
    print(
        "\nGenerated Labels Shape:"
    )
    print(
        labels_df.shape
    )
    print(
        "\nLabel Examples:"
    )
    print(
        labels_df.head()
    )
    save_query_labels(
    labels_df
    )


    


if __name__ == "__main__":
    main()

