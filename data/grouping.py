"""
Grouping Module for K-Means Patch Clustering

Adapted from GMMamba for spatial-based patch grouping.
"""

import numpy as np
import torch
from sklearn.cluster import KMeans


class PatchGrouping:
    """
    K-Means based patch grouping using spatial coordinates.

    Groups patches into regions based on their spatial locations in the WSI.

    Args:
        num_groups: Number of groups (K-Means clusters)
        random_state: Random seed for reproducibility
    """

    def __init__(self, num_groups=10, random_state=0):
        self.num_groups = num_groups
        self.random_state = random_state

    def group_by_coords(self, coords, features=None):
        """
        Group patches by spatial coordinates using K-Means.

        Args:
            coords: (N, 2) or (N, 3) spatial coordinates
            features: (N, D) patch features (optional, for weighted grouping)

        Returns:
            group_indices: (N,) cluster assignments
            centroids: (K, 2) cluster centroids
        """
        if isinstance(coords, torch.Tensor):
            coords_np = coords.cpu().numpy()
        else:
            coords_np = coords

        # Normalize coordinates to [0, 1]
        coords_norm = (coords_np - coords_np.min(axis=0)) / \
                     (coords_np.max(axis=0) - coords_np.min(axis=0) + 1e-8)

        # K-Means clustering
        kmeans = KMeans(
            n_clusters=self.num_groups,
            random_state=self.random_state,
            n_init='auto'
        )
        group_indices = kmeans.fit_predict(coords_norm)
        centroids = kmeans.cluster_centers_

        return torch.from_numpy(group_indices).long(), centroids

    def group_by_features(self, features, coords=None):
        """
        Group patches by feature embeddings using K-Means.

        Args:
            features: (N, D) patch features
            coords: (N, 2) coordinates (optional, for weighted grouping)

        Returns:
            group_indices: (N,) cluster assignments
        """
        if isinstance(features, torch.Tensor):
            features_np = features.cpu().numpy()
        else:
            features_np = features

        # Normalize features
        features_norm = features_np / (np.linalg.norm(features_np, axis=1, keepdims=True) + 1e-8)

        kmeans = KMeans(
            n_clusters=self.num_groups,
            random_state=self.random_state,
            n_init='auto'
        )
        group_indices = kmeans.fit_predict(features_norm)

        return torch.from_numpy(group_indices).long()

    def __call__(self, coords, features=None):
        """Default: group by coordinates."""
        return self.group_by_coords(coords, features)


def precompute_groupings(data_dir, num_groups=10, save_path=None):
    """
    Precompute groupings for all slides in a dataset.

    Args:
        data_dir: Directory containing h5 files with coords
        num_groups: Number of groups
        save_path: Path to save precomputed groupings

    Returns:
        Dictionary mapping slide_id -> group_indices
    """
    import os
    import h5py
    import pickle

    grouper = PatchGrouping(num_groups=num_groups)
    groupings = {}

    h5_dir = os.path.join(data_dir, 'h5_files')
    if not os.path.exists(h5_dir):
        h5_dir = data_dir

    for filename in os.listdir(h5_dir):
        if not filename.endswith('.h5'):
            continue

        slide_id = filename.replace('.h5', '')
        h5_path = os.path.join(h5_dir, filename)

        try:
            with h5py.File(h5_path, 'r') as f:
                coords = f['coords'][:]
            group_indices, _ = grouper.group_by_coords(coords)
            groupings[slide_id] = group_indices.numpy()
        except Exception as e:
            print(f"Error processing {slide_id}: {e}")

    if save_path:
        with open(save_path, 'wb') as f:
            pickle.dump(groupings, f)

    return groupings
