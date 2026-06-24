"""
Survival Dataset for HyperGP

Adapted from PIBD dataset_survival.py with additions for:
- Patch coordinate loading for K-Means grouping
- Integrated grouping logic from GMMamba
"""

import os
import pickle
import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .grouping import PatchGrouping


class SurvivalDataset(Dataset):
    """
    Dataset for survival prediction with pathology and genomics.

    Loads:
    - Patch features from h5 files
    - Patch coordinates for K-Means grouping
    - Pathway-level genomics data
    - Survival labels and censorship

    Args:
        df: DataFrame with slide_id, survival info, and genomics
        data_dir: Directory containing patch feature h5 files
        omic_df: DataFrame with pathway gene expressions
        omic_names: List of pathway names
        num_groups: Number of K-Means groups
        n_bins: Number of survival time bins
        max_patches: Maximum patches per slide
        precomputed_groups: Path to precomputed groupings
    """

    def __init__(self,
                 df,
                 data_dir,
                 omic_df=None,
                 omic_names=None,
                 num_groups=10,
                 n_bins=4,
                 max_patches=4096,
                 precomputed_groups=None):
        super().__init__()

        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.omic_df = omic_df
        self.omic_names = omic_names or []
        self.num_groups = num_groups
        self.n_bins = n_bins
        self.max_patches = max_patches

        # Initialize grouper
        self.grouper = PatchGrouping(num_groups=num_groups)

        # Load precomputed groupings if available
        self.precomputed_groups = {}
        if precomputed_groups and os.path.exists(precomputed_groups):
            with open(precomputed_groups, 'rb') as f:
                self.precomputed_groups = pickle.load(f)

        # Discretize survival times
        self._discretize_survival()

    def _discretize_survival(self):
        """Discretize survival times into bins using quantiles."""
        if 'survival_months' in self.df.columns:
            # Use quantile-based binning
            _, bins = pd.qcut(
                self.df['survival_months'],
                q=self.n_bins,
                retbins=True,
                labels=False,
                duplicates='drop'
            )
            self.df['disc_label'] = pd.cut(
                self.df['survival_months'],
                bins=bins,
                labels=False,
                include_lowest=True
            ).fillna(0).astype(int)
        elif 'disc_label' not in self.df.columns:
            # Assume labels are already provided
            self.df['disc_label'] = 0

    def _load_patch_features(self, slide_id):
        """Load patch features from h5 file."""
        h5_path = os.path.join(self.data_dir, f'{slide_id}.h5')

        if not os.path.exists(h5_path):
            h5_path = os.path.join(self.data_dir, 'h5_files', f'{slide_id}.h5')

        if not os.path.exists(h5_path):
            # Try without .svs extension
            slide_id_clean = slide_id.replace('.svs', '')
            h5_path = os.path.join(self.data_dir, f'{slide_id_clean}.h5')

        with h5py.File(h5_path, 'r') as f:
            features = f['features'][:]
            coords = f['coords'][:] if 'coords' in f else None

        # Subsample if too many patches
        if features.shape[0] > self.max_patches:
            indices = np.random.choice(features.shape[0], self.max_patches, replace=False)
            features = features[indices]
            if coords is not None:
                coords = coords[indices]

        return torch.from_numpy(features).float(), coords

    def _get_group_indices(self, coords, slide_id):
        """Get K-Means group indices for patches."""
        # Check precomputed
        if slide_id in self.precomputed_groups:
            indices = self.precomputed_groups[slide_id]
            if len(indices) == len(coords) if coords is not None else True:
                return torch.from_numpy(indices).long()

        # Compute on-the-fly
        if coords is not None:
            group_indices, _ = self.grouper.group_by_coords(coords)
        else:
            # Random grouping if no coordinates
            n_patches = self.max_patches
            group_indices = torch.randint(0, self.num_groups, (n_patches,))

        return group_indices

    def _load_omics(self, idx):
        """Load pathway genomics data."""
        if self.omic_df is None or len(self.omic_names) == 0:
            return None

        case_id = self.df.iloc[idx]['case_id']

        omic_list = []
        for pathway_name in self.omic_names:
            if pathway_name in self.omic_df.columns:
                # Single column pathway
                omic = self.omic_df.loc[case_id, pathway_name]
                if isinstance(omic, pd.Series):
                    omic = omic.values
                omic_list.append(torch.tensor(omic).float())
            elif hasattr(self.omic_df, 'xs'):
                # Multi-column pathway (hierarchical index)
                try:
                    omic = self.omic_df.xs(pathway_name, axis=1, level=0).loc[case_id].values
                    omic_list.append(torch.tensor(omic).float())
                except:
                    pass

        return omic_list if omic_list else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Load slide info
        slide_id = row['slide_id']
        case_id = row.get('case_id', slide_id)

        # Load patch features and coordinates
        features, coords = self._load_patch_features(slide_id)

        # Get group indices
        group_indices = self._get_group_indices(coords, slide_id)

        # Ensure group indices match features length
        if len(group_indices) != features.shape[0]:
            group_indices = torch.randint(0, self.num_groups, (features.shape[0],))

        # Load omics
        omic_list = self._load_omics(idx)

        # Survival info
        y = row.get('disc_label', 0)
        event_time = row.get('survival_months', 0)
        c = row.get('censorship', 0)  # 0=event, 1=censored

        return {
            'features': features,
            'group_indices': group_indices,
            'omic_list': omic_list,
            'y': torch.tensor(y).long(),
            'event_time': torch.tensor(event_time).float(),
            'c': torch.tensor(c).long(),
            'slide_id': slide_id,
            'case_id': case_id,
        }


def collate_survival(batch):
    """
    Custom collate function for variable-length patch sequences.

    Pads features and group_indices to max length in batch.
    """
    max_patches = max(item['features'].shape[0] for item in batch)
    patch_dim = batch[0]['features'].shape[1]

    features_padded = []
    group_indices_padded = []
    masks = []

    for item in batch:
        n_patches = item['features'].shape[0]
        pad_len = max_patches - n_patches

        # Pad features
        feat = item['features']
        if pad_len > 0:
            feat = torch.cat([feat, torch.zeros(pad_len, patch_dim)], dim=0)
        features_padded.append(feat)

        # Pad group indices
        gi = item['group_indices']
        if pad_len > 0:
            gi = torch.cat([gi, torch.zeros(pad_len, dtype=torch.long)], dim=0)
        group_indices_padded.append(gi)

        # Mask for valid patches
        mask = torch.zeros(max_patches, dtype=torch.bool)
        mask[:n_patches] = True
        masks.append(mask)

    # Stack batch
    features = torch.stack(features_padded, dim=0)
    group_indices = torch.stack(group_indices_padded, dim=0)
    masks = torch.stack(masks, dim=0)

    # Omics: stack if all have same structure
    omic_list = None
    if batch[0]['omic_list'] is not None:
        n_pathways = len(batch[0]['omic_list'])
        omic_list = []
        for i in range(n_pathways):
            pathway_batch = torch.stack([item['omic_list'][i] for item in batch], dim=0)
            omic_list.append(pathway_batch)

    return {
        'features': features,
        'group_indices': group_indices,
        'masks': masks,
        'omic_list': omic_list,
        'y': torch.stack([item['y'] for item in batch]),
        'event_time': torch.stack([item['event_time'] for item in batch]),
        'c': torch.stack([item['c'] for item in batch]),
        'slide_ids': [item['slide_id'] for item in batch],
        'case_ids': [item['case_id'] for item in batch],
    }


class SurvivalDatasetFactory:
    """
    Factory for creating train/val/test datasets.

    Args:
        csv_path: Path to clinical/survival CSV
        data_dir: Directory with h5 feature files
        omics_dir: Directory with genomics data
        signature_path: Path to pathway signature CSV
        n_bins: Number of survival time bins
        num_groups: Number of K-Means groups
    """

    def __init__(self,
                 csv_path,
                 data_dir,
                 omics_dir=None,
                 signature_path=None,
                 n_bins=4,
                 num_groups=10):
        self.csv_path = csv_path
        self.data_dir = data_dir
        self.omics_dir = omics_dir
        self.signature_path = signature_path
        self.n_bins = n_bins
        self.num_groups = num_groups

        # Load clinical data
        self.df = pd.read_csv(csv_path)

        # Load genomics if available
        self.omic_df = None
        self.omic_names = []
        self.omic_sizes = []
        if omics_dir and signature_path:
            self._load_omics_data()

    def _load_omics_data(self):
        """Load genomics data and pathway signatures."""
        # Load signature file
        sig_df = pd.read_csv(self.signature_path)

        # Parse pathways
        self.omic_names = sig_df['pathway'].unique().tolist()

        # Load gene expression data
        # This depends on your data format - adapt as needed
        pass

    def get_split(self, split_df, fold=0):
        """
        Create dataset for a specific split.

        Args:
            split_df: DataFrame with train/val/test split info
            fold: Cross-validation fold number

        Returns:
            SurvivalDataset
        """
        return SurvivalDataset(
            df=split_df,
            data_dir=self.data_dir,
            omic_df=self.omic_df,
            omic_names=self.omic_names,
            num_groups=self.num_groups,
            n_bins=self.n_bins,
        )

    def get_train_val_test(self, train_df, val_df, test_df=None):
        """Create train, val, and optionally test datasets."""
        train_ds = self.get_split(train_df)
        val_ds = self.get_split(val_df)
        test_ds = self.get_split(test_df) if test_df is not None else None
        return train_ds, val_ds, test_ds
