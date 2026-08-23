# src/retrieval/attention_fusion_model.py

import torch
import torch.nn as nn


class AttentionFusionModel(nn.Module):
    """
    Attention-based fusion of query embeddings
    and LightGCN user embeddings.

    Query Embedding:
        768 dimensions

    User Embedding:
        64 dimensions

    Output:
        64-dimensional fused representation
    """

    def __init__(
        self,
        query_dim=768,
        user_dim=64
    ):
        super().__init__()

        # Project query embeddings
        # into the LightGCN embedding space.
        self.query_projection = nn.Linear(
            query_dim,
            user_dim
        )

        # Attention / gating network.
        #
        # Input:
        # [projected_query ; user_embedding]
        #
        # Dimension:
        # 64 + 64 = 128
        #
        # Output:
        # single scalar attention weight.
        self.gate = nn.Linear(
            user_dim * 2,
            1
        )

    def project_query(
    self,
    query_embedding
):
        """
        Project query embeddings
        from 768 dimensions into the
        64-dimensional LightGCN space.

        Parameters
        ----------
        query_embedding : torch.Tensor
            Query embedding(s).

        Returns
        -------
        torch.Tensor
            Projected query embedding(s).
        """

        return self.query_projection(
            query_embedding
    )

    def compute_attention_weight(
    self,
    projected_query,
    user_embedding
):
        """
        Compute an attention weight
        that determines how much
        the model should trust the
        query versus the user history.

        Parameters
        ----------
        projected_query : torch.Tensor
            Query embedding projected
            into the LightGCN space.

        user_embedding : torch.Tensor
            LightGCN user embedding.

        Returns
        -------
        torch.Tensor
            Attention weight in [0, 1].
        """

        # Combine query intent and
        # user preference information.
        combined_representation = torch.cat(
            [
                projected_query,
                user_embedding
            ],
            dim=-1
        )

        # Compute gating score.
        attention_weight = torch.sigmoid(
            self.gate(
                combined_representation
            )
        )
        return attention_weight

    def fuse_embeddings(
    self,
    projected_query,
    user_embedding,
    attention_weight
):
        """
        Fuse the projected query embedding
        and the LightGCN user embedding.

        The attention weight controls how much
        the model relies on the query versus
        the user history.

        Formula:
            fused = alpha * query + (1 - alpha) * user

        Parameters
        ----------
        projected_query : torch.Tensor
            Query embedding after projection to 64 dimensions.

        user_embedding : torch.Tensor
            LightGCN user embedding.

        attention_weight : torch.Tensor
            Learned gate value between 0 and 1.

        Returns
        -------
        torch.Tensor
            Fused user-query embedding.
        """

        fused_embedding = (
            attention_weight * projected_query
            + (1 - attention_weight) * user_embedding
        )
        return fused_embedding


    def forward(
    self,
    query_embedding,
    user_embedding
):
        """
        Forward pass of the attention-based
        fusion model.

        Parameters
        ----------
        query_embedding : torch.Tensor
            query embedding(s).

        user_embedding : torch.Tensor
            LightGCN user embedding(s).

        Returns
        -------
        fused_embedding : torch.Tensor
            Personalized query representation.

        attention_weight : torch.Tensor
            Learned gate value.
        """

        # Project the query into the
        # LightGCN embedding space.
        projected_query = self.project_query(
            query_embedding
        )

        # Compute how much attention
        # should be given to the query
        # versus the user history.
        attention_weight = (
            self.compute_attention_weight(
                projected_query,
                user_embedding
            )
        )

        # Fuse both representations.
        fused_embedding = (
            self.fuse_embeddings(
                projected_query,
                user_embedding,
                attention_weight
            )
        )

        return (
            fused_embedding,
            attention_weight
        )