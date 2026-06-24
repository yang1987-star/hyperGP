from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch

from .grouping import PatchGrouping


ID_COLUMNS = {"case_id", "slide_id", "feature_path", "event_time", "censorship", "disc_label", "split"}


def load_feature_file(path: str | Path) -> tuple[torch.Tensor, np.ndarray | None]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Feature file not found: {path}")

    if path.suffix.lower() in {".pt", ".pth"}:
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, dict):
            features = obj.get("features", obj.get("feats"))
            coords = obj.get("coords")
        else:
            features = obj
            coords = None
        if features is None:
            raise ValueError(f"Cannot find 'features' or 'feats' in {path}")
        features = torch.as_tensor(features).float()
        coords = None if coords is None else np.asarray(coords)
        return features, coords

    if path.suffix.lower() in {".h5", ".hdf5"}:
        with h5py.File(path, "r") as f:
            if "features" not in f:
                raise ValueError(f"HDF5 feature file missing 'features': {path}")
            features = torch.from_numpy(f["features"][:]).float()
            coords = f["coords"][:] if "coords" in f else None
        return features, coords

    raise ValueError(f"Unsupported feature file suffix: {path.suffix}")


def subsample_features(
    features: torch.Tensor,
    coords: np.ndarray | None,
    max_patches: int,
) -> tuple[torch.Tensor, np.ndarray | None]:
    if max_patches <= 0 or features.shape[0] <= max_patches:
        return features, coords
    idx = np.linspace(0, features.shape[0] - 1, num=max_patches, dtype=np.int64)
    features = features[idx]
    if coords is not None:
        coords = coords[idx]
    return features, coords


def build_group_indices(
    features: torch.Tensor,
    coords: np.ndarray | None,
    num_groups: int,
) -> torch.Tensor:
    n_patches = int(features.shape[0])
    if coords is not None and len(coords) >= num_groups:
        group_indices, _ = PatchGrouping(num_groups=num_groups).group_by_coords(coords)
        return group_indices.long()
    return (torch.arange(n_patches) % max(1, num_groups)).long()


def load_single_feature_batch(
    feature_file: str | Path,
    num_groups: int,
    max_patches: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features, coords = load_feature_file(feature_file)
    features, coords = subsample_features(features, coords, max_patches)
    group_indices = build_group_indices(features, coords, num_groups)
    masks = torch.ones(features.shape[0], dtype=torch.bool)
    return (
        features.unsqueeze(0).to(device),
        group_indices.unsqueeze(0).to(device),
        masks.unsqueeze(0).to(device),
    )


def load_manifest(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"case_id", "slide_id", "feature_path", "event_time", "censorship"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")
    return df


def load_omics_row(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Omics row not found: {path}")
    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, dict):
            raise ValueError("Omics JSON must contain one object")
        return obj
    df = pd.read_csv(path)
    if len(df) != 1:
        raise ValueError("--omics-row CSV must contain exactly one row")
    return df.iloc[0].to_dict()


def load_omics_table(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "case_id" in df.columns:
        df = df.set_index("case_id", drop=False)
    return df


def load_signatures(path: str | Path | None, available_genes: set[str] | None = None) -> list[list[str]]:
    if path is None:
        return []
    signatures = pd.read_csv(path)
    gene_sets: list[list[str]] = []
    for col in signatures.columns:
        genes = [str(g) for g in signatures[col].dropna().tolist()]
        genes = list(dict.fromkeys(genes))
        if available_genes is not None:
            genes = [g for g in genes if g in available_genes]
        if genes:
            gene_sets.append(genes)
    return gene_sets


def numeric_gene_values(row: dict[str, Any] | pd.Series) -> dict[str, float]:
    if isinstance(row, pd.Series):
        row = row.to_dict()
    values: dict[str, float] = {}
    for key, value in row.items():
        if key in ID_COLUMNS:
            continue
        try:
            if pd.isna(value):
                continue
            values[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return values


def infer_omic_sizes(row: dict[str, Any] | pd.Series, signature_path: str | Path | None = None) -> list[int]:
    values = numeric_gene_values(row)
    if signature_path:
        gene_sets = load_signatures(signature_path, set(values.keys()))
        return [len(genes) for genes in gene_sets]
    return [len(values)] if values else []


def build_omic_list(
    row: dict[str, Any] | pd.Series | None,
    signature_path: str | Path | None,
    device: torch.device | str,
) -> list[torch.Tensor] | None:
    if row is None:
        return None
    values = numeric_gene_values(row)
    if not values:
        return None

    if signature_path:
        gene_sets = load_signatures(signature_path, set(values.keys()))
        tensors = [
            torch.tensor([[values.get(g, 0.0) for g in genes]], dtype=torch.float32, device=device)
            for genes in gene_sets
        ]
        return tensors or None

    genes = sorted(values)
    return [torch.tensor([[values[g] for g in genes]], dtype=torch.float32, device=device)]
