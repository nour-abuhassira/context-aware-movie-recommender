
import torch

from app.model_loader import load_assets, encode_query


class MovieRecommender:

    def __init__(self):
        self.assets = load_assets()

        self.user_embeddings = self.assets["user_embeddings"]
        self.movie_embeddings = self.assets["movie_embeddings"]
        self.fusion_model = self.assets["fusion_model"]
        self.embedding_model = self.assets["embedding_model"]
        self.movie_metadata = self.assets["movie_metadata"]

    def recommend(self, user_idx, query, k=10):

        # Validate inputs
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not isinstance(user_idx, int) or isinstance(user_idx, bool):
            raise ValueError("User index must be an integer.")

        if not 0 <= user_idx < len(self.user_embeddings):
            raise ValueError("Invalid user index.")

        if not 1 <= k <= len(self.movie_embeddings):
            raise ValueError("Invalid recommendation count.")

        # Generate query embedding
        query_embedding = encode_query(
            query.strip(),
            self.embedding_model
        )

        # Retrieve user embedding
        user_embedding = (self.user_embeddings[user_idx].unsqueeze(0).to(self.assets["device"]))

        # Perform attention fusion and rank movies
        with torch.inference_mode():

            fused_embedding, attention_weight = self.fusion_model(
                query_embedding,
                user_embedding
            )

            scores = torch.matmul(
                self.movie_embeddings,
                fused_embedding.squeeze(0)
            )

            top_scores, top_indices = torch.topk(scores, k=k)

        # Retrieve movie information
        recommendations = self.movie_metadata[
            self.movie_metadata["movie_idx"].isin(
                top_indices.tolist()
            )
        ].copy()

        # Preserve recommendation ranking
        recommendations["score"] = recommendations["movie_idx"].map(
            dict(zip(top_indices.tolist(), top_scores.tolist()))
        )

        recommendations = (
            recommendations
            .sort_values("score", ascending=False)
            .reset_index(drop=True)
        )

        recommendations.insert(
            0, "rank", range(1, len(recommendations) + 1)
        )

        return {
            "query": query,
            "user_idx": user_idx,
            "attention_weight": attention_weight.item(),
            "recommendations": recommendations,
        }
