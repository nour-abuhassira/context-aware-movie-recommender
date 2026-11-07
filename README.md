# CINÉMA — Hybrid Context-Aware and Ethical Movie Recommendation

**A personalised movie recommendation system combining collaborative filtering, semantic understanding and attention-based fusion.**

[**Live Demo**](https://context-aware-movie-recommender-nfk3ppqywczo9gifhehjxu.streamlit.app/) · [Deployment Guide](DEPLOYMENT.md) · [GitHub Repository](https://github.com/nour-abuhassira/context-aware-movie-recommender)

CINÉMA is a hybrid movie recommendation framework that combines historical user preferences with contextual intent expressed through natural-language queries. It uses LightGCN to learn collaborative user–movie representations, BGE embeddings to capture semantic context, and an attention-based fusion mechanism to dynamically combine both sources of information.

Developed as part of an MSc dissertation in Data Science and Artificial Intelligence at Goldsmiths, University of London.

---

## Live Application

**Try CINÉMA:** https://context-aware-movie-recommender-nfk3ppqywczo9gifhehjxu.streamlit.app/

CINÉMA provides an interactive interface where users can:

- Describe the type of film they would like to watch in natural language.
- Select a user index to represent historical preferences.
- Choose the number of recommendations.
- Receive personalised movie recommendations based on collaborative preferences and contextual intent.

The application is publicly hosted using Streamlit Community Cloud.

*Note: The free hosting environment may sleep after inactivity, so the first request after a period of inactivity may take longer.*

---

## Overview

Traditional recommender systems primarily rely on users' historical interactions with items. While effective, these systems may struggle to capture a user's current intent or situational context.

For example, a user may historically enjoy science fiction films but currently want a light-hearted comedy.

CINÉMA investigates how collaborative preferences and natural-language contextual information can be combined to produce more context-aware recommendations.

The framework integrates:

- Historical user preferences learned from a user–movie interaction graph.
- Natural-language queries representing current contextual intent.
- LightGCN for graph-based collaborative filtering.
- BGE sentence embeddings for semantic query representation.
- Attention-based fusion to combine collaborative and contextual preferences.
- Beyond-accuracy evaluation, including diversity, novelty, catalogue coverage and popularity bias.

---

## System Architecture

The proposed framework combines two main information sources.

### 1. Collaborative preference representation

LightGCN models historical user–movie interactions as a bipartite graph and learns collaborative representations for users and movies.

### 2. Contextual intent representation

The BGE sentence embedding model encodes natural-language queries into semantic representations, capturing the user's current viewing intent.

### 3. Attention-based fusion

An attention-based fusion mechanism combines the collaborative and contextual representations to produce recommendations that account for both historical preferences and current intent.

```mermaid
flowchart TD
    A[Historical User-Movie Interactions] --> B[LightGCN]
    B --> C[User and Movie Embeddings]

    D[Natural Language Query] --> E[BGE Sentence Transformer]
    E --> F[Semantic Query Embedding]

    C --> G[Attention-Based Fusion]
    F --> G

    G --> H[Hybrid Recommendation]
    H --> I[Ranked Movie Recommendations]
```

### Query Supervision Pipeline

Natural-language queries were generated using ChatGPT to simulate realistic movie recommendation requests.

A total of 497 queries were created:

- 397 training queries.
- 100 testing queries.

For each query, the BGE encoder retrieved the Top-50 semantically similar movies. These candidates were then provided to ChatGPT for relevance annotation, resulting in:

- 10 positive movies.
- 10 negative movies.

The generated relevance annotations were also manually reviewed to assess their semantic relevance to the corresponding queries.

The Top-50 candidates were used for the LLM-assisted annotation and query-supervision process; they do not represent a restriction on the final recommendation catalogue.

---

## Dataset

The project uses the MovieLens 20M dataset, containing large-scale user–movie interaction data.

After preprocessing and filtering:

| Dataset characteristic | Value |
|---|---:|
| Users | 101,745 |
| Movies | 20,664 |
| Graph nodes | 122,409 |
| Test interactions | 952,941 |

Users with fewer than 20 positive interactions were removed during preprocessing.

Movie metadata and tags were also processed to construct textual movie representations for semantic retrieval.

---

## Models

### Popularity Baseline

A non-personalised baseline that ranks movies according to their popularity in the training data.

### Matrix Factorization

A collaborative filtering baseline using learnable user and movie embeddings. User–movie preference scores are calculated using the dot product between the corresponding embeddings.

### LightGCN

A graph-based collaborative filtering model that represents users and movies as nodes in a bipartite interaction graph.

The final LightGCN configuration uses:

- Embedding dimension: 64.
- Graph convolution layers: 2.
- Learning rate: 0.001.
- Batch size: 4096.
- Negative samples: 1.

### Proposed Hybrid Model

The proposed framework combines:

**LightGCN collaborative representations + BGE semantic query representations + attention-based fusion**

The attention mechanism dynamically balances historical preferences and the user's current contextual intent.

---

## Deployment Architecture

CINÉMA is deployed as a Streamlit application using Streamlit Community Cloud.

The hosted application loads the trained recommendation assets directly and performs inference without requiring a separate FastAPI service.

### Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Application interface | Streamlit |
| Cloud hosting | Streamlit Community Cloud |
| Source control | Git and GitHub |
| Deep learning | PyTorch |
| Collaborative filtering | LightGCN |
| Semantic embeddings | BAAI/bge-base-en-v1.5 |
| Fusion mechanism | Attention-based fusion |
| Data processing | Pandas, NumPy |

### Deployment workflow

```mermaid
flowchart LR
    A[Source Code and Model Assets] --> B[GitHub Repository]
    B --> C[Streamlit Community Cloud]
    C --> D[Dependency Installation]
    D --> E[Model Initialisation]
    E --> F[Public CINÉMA Application]
    F --> G[User Recommendations]
```

The deployed application runs inference on CPU. The local development environment can use Apple's MPS accelerator when available.

For the full deployment procedure, environment configuration, model loading and validation details, see **[DEPLOYMENT.md](DEPLOYMENT.md)**.

---

## Running Locally

### Requirements

- Python 3.11 or a compatible Python version.
- Git.
- The required project dependencies.
- The trained model assets and processed movie metadata.

### Installation

Clone the repository:

```bash
git clone https://github.com/nour-abuhassira/context-aware-movie-recommender.git

cd context-aware-movie-recommender
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
streamlit run app/streamlit_app.py
```

The application should be available at:

```text
http://localhost:8501
```

The local development environment also retains the FastAPI and Docker Compose configuration used during development.

---

## Experiments and Evaluation

The dissertation investigates recommendation performance through three experiments.

### Experiment 1 — Classical Evaluation

Establishes the collaborative filtering performance of the baseline models.

The following models are evaluated:

- Popularity.
- Neural Matrix Factorization.
- LightGCN.

Evaluation metrics:

- Precision@K.
- Recall@K.
- NDCG@K.
- Hit Rate@K.
- MAP@K.
- MRR@K.

For:

K = 5, 10, 20

All models are evaluated using the same train/test split and shared evaluation pipeline.

### Experiment 2 — Accuracy Evaluation

Evaluates the proposed hybrid recommendation framework against the LightGCN baseline using ranking-based recommendation metrics.

### Experiment 3 — Beyond-Accuracy Evaluation

Investigates the ethical and qualitative characteristics of the recommendations, including:

- Diversity.
- Novelty.
- Catalogue coverage.
- Popularity bias.
- Exposure-related characteristics.

---

## Repository Structure

```text
context-aware-movie-recommender/
│
├── app/
│   ├── streamlit_app.py
│   ├── inference.py
│   ├── model_loader.py
│   └── requirements.txt
│
├── src/
│   ├── config.py
│   ├── context_representation/
│   ├── datasets/
│   ├── evaluationn/
│   ├── retrieval/
│   └── utils/
│
├── data/
│   └── processed/
│       └── movie_metadata.csv
│
├── outputs/
│   └── models/
│       ├── lightgcn_user_embeddings.pt
│       ├── lightgcn_movie_embeddings.pt
│       └── attention_aligned_fusion_best_balance.pt
│
├── notebooks/
│
├── requirements.txt
├── requirements-cloud.txt
├── DEPLOYMENT.md
└── README.md
```

The repository contains the research implementation, model assets, inference application and deployment configuration. Some research datasets and intermediate training outputs are excluded from version control.

---

## Future Work

Potential future improvements include:

- Optimising model initialisation and inference latency.
- Improving contextual query understanding.
- Exploring additional fusion strategies.
- Extending beyond-accuracy and ethical evaluation.
- Improving monitoring and deployment observability.
- Evaluating scalable hosting options for production use.

---

## About

This project was developed as part of an MSc dissertation in Data Science and Artificial Intelligence at Goldsmiths, University of London.

**Author:** Nour AbuHassira

**Project:** A Hybrid Context-Aware and Ethical Recommender System for Personalised Movie Recommendation

**Live Demo:** https://context-aware-movie-recommender-nfk3ppqywczo9gifhehjxu.streamlit.app/

**Repository:** https://github.com/nour-abuhassira/context-aware-movie-recommender