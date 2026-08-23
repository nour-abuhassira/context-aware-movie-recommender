# Hybrid Context-Aware and Ethical Recommender System for Personalised Movie Recommendation

A hybrid movie recommendation framework that combines historical user preferences from collaborative filtering with semantic representations of natural-language user queries. The system uses LightGCN to model user–movie interactions, BGE embeddings to represent contextual user intent, and an attention-based fusion mechanism to dynamically combine collaborative and semantic preferences.

This project was developed as part of an MSc dissertation in Data Science and Artificial Intelligence at Goldsmiths, University of London.

---

## Overview

Traditional recommender systems primarily rely on users' historical interactions with items. While effective, these systems may struggle to capture a user's current intent or situational context.

This project investigates a hybrid recommendation framework that combines:

- **Historical user preferences** learned from a user–movie interaction graph
- **Natural-language user queries** representing current contextual intent
- **LightGCN** for graph-based collaborative filtering
- **BGE sentence embeddings** for semantic query representation
- **Attention-based fusion** to combine collaborative and contextual preferences
- **Beyond-accuracy evaluation** including diversity, novelty, catalogue coverage, and popularity bias

The framework is evaluated against conventional recommendation baselines and LightGCN to investigate whether incorporating natural-language contextual information can improve personalised movie recommendation.

---

## System Architecture

The proposed framework consists of two main information sources:

1. **Historical user–movie interactions**
   - Modelled using LightGCN
   - Produces collaborative user and movie representations

2. **Natural-language user queries**
   - Encoded using a BGE sentence embedding model
   - Represents the user's current intent and contextual preferences

The two representations are combined using an **attention-based fusion mechanism**, producing the final recommendation representation.

### Query Supervision Pipeline

Natural-language queries were generated using ChatGPT to simulate realistic movie recommendation requests. A total of **497 queries** were created:

- 397 training queries
- 100 testing queries

For each query, the BGE encoder retrieved the **Top-50 semantically similar movies**. These candidates were then provided to ChatGPT for relevance annotation, resulting in:

- 10 positive movies
- 10 negative movies

The generated relevance annotations were also manually reviewed to assess their semantic relevance to the corresponding queries.

The Top-50 candidates were used for the **LLM-assisted annotation and query-supervision process**; they do not represent a restriction on the final recommendation catalogue.

---

## Dataset

The project uses the **MovieLens 20M dataset**, containing large-scale user–movie interaction data.

After preprocessing and filtering:

- **Users:** 101,745
- **Movies:** 20,664
- **Graph nodes:** 122,409
- **Test interactions:** 952,941

Users with fewer than 20 positive interactions were removed during preprocessing.

Movie metadata and tags were also processed to construct textual movie representations for semantic retrieval.

---

## Models

### Popularity Baseline

A non-personalised baseline that ranks movies according to their popularity in the training data.

### Neural Matrix Factorization

A collaborative filtering baseline using learnable user and movie embeddings. User–movie preference scores are calculated using the dot product between the corresponding embeddings.

### LightGCN

A graph-based collaborative filtering model that represents users and movies as nodes in a bipartite interaction graph.

The final LightGCN configuration uses:

- Embedding dimension: 64
- Graph convolution layers: 2
- Learning rate: 0.001
- Batch size: 4096
- Negative samples: 1

### Proposed Hybrid Model

The proposed framework combines:

**LightGCN collaborative representations + BGE semantic query representations + attention-based fusion**

The attention mechanism dynamically balances historical preferences and the user's current contextual intent.

---

## Experiments

### Experiment 1 — Classical Evaluation

The first experiment establishes the collaborative filtering performance of the baseline models.

The following models are evaluated:

- Popularity
- Neural Matrix Factorization
- LightGCN

The models are evaluated using:

- Precision@K
- Recall@K
- NDCG@K
- Hit Rate@K
- MAP@K
- MRR@K

for:

**K = 5, 10, 20**

All models are evaluated using the same train/test split and shared evaluation pipeline.

### Experiment 2 — Accuracy Evaluation

The second experiment evaluates the proposed hybrid recommendation framework against the LightGCN baseline using ranking-based recommendation metrics.

### Experiment 3 — Beyond-Accuracy Evaluation

The third experiment investigates the ethical and qualitative characteristics of the recommendations, including:

- Diversity
- Novelty
- Catalogue coverage
- Popularity bias
- Exposure-related characteristics

---
