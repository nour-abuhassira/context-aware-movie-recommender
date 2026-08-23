"""
Graph utilities for LightGCN.
"""

import numpy as np
import scipy.sparse as sp
import torch


def build_normalized_adjacency_matrix(
    interaction_matrix
) -> torch.sparse.FloatTensor:
    """
    Build the normalized adjacency matrix for LightGCN.

    Parameters
    ----------
    interaction_matrix : scipy sparse matrix
        User-item interaction matrix.

    Returns
    -------
    normalized_adjacency : torch sparse tensor
        Symmetric normalized adjacency matrix.
    """

    print("Building normalized adjacency matrix...")

    # Get number of users and movies
    n_users, n_movies = interaction_matrix.shape

    # Total nodes in bipartite graph
    n_nodes = n_users + n_movies

    # Convert interaction matrix to COO format
    interaction_matrix = interaction_matrix.tocoo()

    # Create empty adjacency matrix
    adjacency_matrix = sp.dok_matrix(
        (n_nodes, n_nodes),
        dtype=np.float32
    )

    # User indices
    users = interaction_matrix.row

    # Movie indices shifted by number of users
    movies = interaction_matrix.col + n_users

    # Add user -> movie edges
    adjacency_matrix[users, movies] = 1.0

    # Add movie -> user edges (symmetric graph)
    adjacency_matrix[movies, users] = 1.0

    # Convert to CSR format for efficient operations
    adjacency_matrix = adjacency_matrix.tocsr()

    # Compute node degrees(number of neighbors)
    degree = np.array(adjacency_matrix.sum(axis=1)).flatten()

    # Compute D^(-1/2)
    degree_inv_sqrt = np.power(degree, -0.5)

    # Replace infinities caused by isolated nodes
    degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0.0

    # Create diagonal degree matrix
    degree_matrix_inv_sqrt = sp.diags(degree_inv_sqrt)

    # Compute normalized adjacency matrix
    normalized_adjacency = (
        degree_matrix_inv_sqrt
        @ adjacency_matrix
        @ degree_matrix_inv_sqrt
    )

    # Convert to COO format
    normalized_adjacency = normalized_adjacency.tocoo()

    # Convert indices to PyTorch tensors
    indices = torch.LongTensor([
        normalized_adjacency.row,
        normalized_adjacency.col
    ])

    # Convert values to PyTorch tensor
    values = torch.FloatTensor(normalized_adjacency.data)

    # Shape of sparse matrix
    shape = torch.Size(normalized_adjacency.shape)

    # Create sparse PyTorch tensor
    normalized_adjacency = torch.sparse.FloatTensor(
        indices,
        values,
        shape
    )

    print("Normalized adjacency matrix created.")
    print(f"Matrix shape: {shape}")

    return normalized_adjacency