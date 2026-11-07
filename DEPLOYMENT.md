# CINÉMA — Deployment Documentation

## 1. Overview

CINÉMA is a hybrid, context-aware movie recommendation system developed as part of an MSc dissertation in Data Science and Artificial Intelligence at Goldsmiths, University of London.

The application combines historical user preferences with natural-language descriptions of current viewing intent. It uses LightGCN collaborative representations, BGE semantic embeddings and an attention-based fusion model to generate personalised movie recommendations.

This document describes the deployment of CINÉMA as a publicly accessible Streamlit application using Streamlit Community Cloud and GitHub.

**Live application:** https://context-aware-movie-recommender-nfk3ppqywczo9gifhehjxu.streamlit.app/

**Source repository:** https://github.com/nour-abuhassira/context-aware-movie-recommender

## 2. Deployment Architecture

### 2.1 Hosting platform

The application is hosted using Streamlit Community Cloud, a Platform-as-a-Service (PaaS) hosting solution.

The deployment uses:
- GitHub for source code and model asset version control.
- Streamlit Community Cloud for application hosting.
- Python 3.13 for the runtime environment.
- PyTorch for model inference.
- Hugging Face for downloading the BGE sentence embedding model.

The deployment does not require a separately hosted FastAPI service. Streamlit loads and invokes the recommendation pipeline directly.

### 2.2 Architecture diagram

```mermaid
flowchart TD
    A[User] --> B[Public Streamlit Application]
    B --> C[Streamlit Interface]
    C --> D[MovieRecommender]
    D --> E[Query Encoding]
    E --> F[BGE Sentence Transformer]
    D --> G[Pre-trained LightGCN Embeddings]
    D --> H[Attention Fusion Model]
    F --> H
    G --> H
    H --> I[Recommendation Ranking]
    I --> J[Movie Metadata]
    J --> K[Personalised Recommendations]

    L[GitHub Repository] --> M[Streamlit Community Cloud]
    M --> B
    N[Hugging Face Model Hub] --> F
```

### 2.3 Application architecture

The deployed application consists of three main components:

**Presentation layer**
- `app/streamlit_app.py`
- Provides the interactive movie recommendation interface.
- Collects the user's natural-language query, user index and requested number of recommendations.
- Displays the resulting movie recommendations.

**Inference layer**
- `app/inference.py`
- Implements the `MovieRecommender` class.
- Coordinates query encoding, model inference and recommendation generation.

**Model loading layer**
- `app/model_loader.py`
- Loads trained LightGCN user and movie embeddings.
- Loads the trained attention fusion model.
- Initialises the BGE sentence embedding model.
- Loads the processed movie metadata.

The recommendation system is initialised using Streamlit's `st.cache_resource` mechanism so that the loaded model resources can be reused across interactions within the running application.

## 3. Deployment Components

| Component | Technology |
|---|---|
| Application interface | Streamlit |
| Application hosting | Streamlit Community Cloud |
| Source control | Git / GitHub |
| Programming language | Python 3.13 |
| Deep learning framework | PyTorch |
| Semantic embedding model | BAAI/bge-base-en-v1.5 |
| Collaborative filtering | LightGCN |
| Fusion architecture | Attention-based fusion |
| Data processing | Pandas, NumPy |

### 3.1 Production model assets

The following trained model assets are included in the repository:

| File | Description |
|---|---|
| `outputs/models/lightgcn_user_embeddings.pt` | Pre-trained user embeddings |
| `outputs/models/lightgcn_movie_embeddings.pt` | Pre-trained movie embeddings |
| `outputs/models/attention_aligned_fusion_best_balance.pt` | Trained attention fusion checkpoint |

Movie metadata is loaded from:

`data/processed/movie_metadata.csv`

The BGE model is downloaded from Hugging Face using the model identifier:

`BAAI/bge-base-en-v1.5`

It is not necessary to include a separate local copy of the BGE model in the repository.

## 4. Repository Structure

The main deployment-related files are organised as follows:

```text
context-aware-movie-recommender/
│
├── app/
│   ├── __init__.py
│   ├── streamlit_app.py
│   ├── inference.py
│   ├── model_loader.py
│   └── requirements.txt
│
├── src/
│   ├── config.py
│   ├── context_representation/
│   │   └── generate_context_embeddings.py
│   └── retrieval/
│       └── attention_fusion_model.py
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
├── requirements.txt
├── requirements-cloud.txt
├── .gitignore
└── README.md
```

The repository also retains the original research code, evaluation scripts and local Docker/FastAPI configuration.

## 5. Environment and Dependencies

The hosted application uses Python 3.13.

Its deployment dependencies are defined separately in:

`app/requirements.txt`

```text
streamlit
torch
sentence-transformers
numpy
pandas
```

This file contains the direct dependencies required by the Streamlit inference application.

The separate cloud requirements file avoids installing the complete local development and backend environment unnecessarily.

### 5.1 Dependency installation

Streamlit Community Cloud detects the dependency file in the application directory and installs the required packages during deployment.

The deployment logs confirmed that the application dependencies were installed successfully.

The deployed environment used Python 3.13.18.

## 6. Deployment Procedure

The application was deployed through the Streamlit Community Cloud interface.

### Step 1 — Prepare the GitHub repository

The production application code, required model checkpoints, movie metadata and cloud dependency file were committed and pushed to the public GitHub repository.

Repository:

https://github.com/nour-abuhassira/context-aware-movie-recommender

### Step 2 — Connect Streamlit Community Cloud

1. Open https://share.streamlit.io/
2. Sign in using GitHub.
3. Select Create App.
4. Connect the repository:
   `nour-abuhassira/context-aware-movie-recommender`
5. Select the `main` branch.

### Step 3 — Configure the application entry point

The main application file is:

`app/streamlit_app.py`

Python version:

`3.13`

The application-specific dependency file is:

`app/requirements.txt`

No application secrets or Hugging Face authentication token were required because the BGE model is publicly accessible.

### Step 4 — Deploy

Streamlit Community Cloud:
- Clones the GitHub repository.
- Installs the dependencies.
- Creates the Python application environment.
- Starts the Streamlit application.
- Makes the application available through a public `streamlit.app` URL.

### Step 5 — Verify deployment

The deployment was checked through the application interface and Streamlit logs.

The logs confirmed successful model initialisation and recommendation inference.

## 7. Model Loading and Inference

When a user submits a recommendation request, the application follows this process:

1. The application retrieves the user's selected user index and natural-language query.
2. The `MovieRecommender` instance is retrieved through `get_recommender()`.
3. The BGE model encodes the natural-language query into a semantic embedding.
4. The pre-trained LightGCN user and movie embeddings provide collaborative representations.
5. The attention fusion model combines the collaborative and contextual representations.
6. The recommendation pipeline generates and ranks movie recommendations.
7. Movie metadata is used to present the recommended films in the Streamlit interface.

### 7.1 Resource caching

The recommendation system is loaded using:

```python
@st.cache_resource
def get_recommender():
    return MovieRecommender()
```

This avoids reloading the full recommendation system on every interaction during the lifetime of the application process.

### 7.2 Device configuration

The model loader selects the available device:

```python
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
```

On the developer's Mac, the local application uses Apple's Metal Performance Shaders (MPS) when available.

On Streamlit Community Cloud, the application uses CPU inference because MPS is unavailable in the Linux hosting environment.

The cloud logs confirmed that the fusion model, user embeddings, movie embeddings and BGE model were loaded on CPU.

## 8. Deployment Validation

The deployed application was tested through its public interface.

The following checks were completed:

| Validation | Result |
|---|---|
| GitHub repository connection | Successful |
| Dependency installation | Successful |
| Streamlit application startup | Successful |
| BGE model download and initialisation | Successful |
| LightGCN user embeddings loaded | Successful |
| LightGCN movie embeddings loaded | Successful |
| Attention fusion checkpoint loaded | Successful |
| Movie metadata loaded | Successful |
| CPU inference | Successful |
| Recommendation generation | Successful |
| Public application access | Successful |

The deployment logs confirmed:

```text
Loading recommendation system...
Loading embedding model...
Model loaded.

Device verification:
Selected device: cpu
Fusion model: cpu
User embeddings: cpu
Movie embeddings: cpu
BGE model: cpu

All assets loaded successfully.
```

The application subsequently generated recommendations successfully through the public interface.

## 9. Troubleshooting and Deployment Considerations

### 9.1 Application loading delay

The first recommendation request can take longer because the application needs to initialise the recommendation system and download the BGE model.

The local environment already contained the downloaded BGE model, whereas the cloud environment required its own download.

### 9.2 CPU inference

The hosted environment uses CPU rather than the MPS accelerator available locally.

Consequently, inference performance may differ between local and hosted environments.

### 9.3 Hugging Face authentication warning

The deployment logs displayed a warning about unauthenticated Hugging Face Hub requests.

This did not prevent the public BGE model from downloading or loading successfully. A Hugging Face token was not required for the deployment.

### 9.4 Streamlit HTML deprecation warnings

The logs also displayed deprecation warnings related to `st.components.v1.html`.

These warnings did not prevent the application from running. They indicate an opportunity to update the HTML rendering implementation in a future maintenance release.

### 9.5 Application availability

Streamlit Community Cloud is a free hosting service with resource and usage limitations.

Applications may sleep after periods of inactivity and take longer to respond when starting again.

This deployment is intended as a publicly accessible demonstration rather than a guaranteed continuously available production service.

## 10. Security and Repository Considerations

The GitHub repository is public.

The deployed application and its required model assets are therefore publicly accessible through the repository.

No private API keys, passwords or authentication tokens are required by the current application.

Any future integration involving private APIs or credentials should use Streamlit's secrets management rather than committing credentials to GitHub.

## 11. Future Improvements

Potential improvements include:

- Optimising model loading and application startup time.
- Improving model caching and resource utilisation.
- Replacing deprecated HTML rendering calls.
- Adding automated deployment validation.
- Introducing monitoring and application performance logging.
- Evaluating additional hosting options if production-scale availability is required.
- Separating the inference service from the presentation layer if the application evolves into a multi-service deployment.

## 12. Summary

CINÉMA was successfully deployed as a public Streamlit application using GitHub and Streamlit Community Cloud.

The deployment demonstrates the transition from a locally developed hybrid recommendation model to a working, publicly accessible AI application.

It includes dependency management, version-controlled model assets, cloud application configuration, model initialisation, CPU-based inference and end-to-end validation of recommendation generation.

**Live application:** https://context-aware-movie-recommender-nfk3ppqywczo9gifhehjxu.streamlit.app/

**GitHub repository:** https://github.com/nour-abuhassira/context-aware-movie-recommender