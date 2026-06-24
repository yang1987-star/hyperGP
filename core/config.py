from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml


@dataclass
class HyperGPConfig:
    patch_dim: int = 768
    hidden_dim: int = 512
    pathway_dim: int = 256
    z_dim: int = 256
    hyper_dim: int = 512
    n_classes: int = 4
    num_groups: int = 10
    max_patches: int = 4096
    mask_ratio: float = 0.2
    topk_ratio_omics: float = 0.5
    curv_init: float = 1.0
    dropout: float = 0.35
    aggregation_mode: str = "cls"
    ablation_imm: bool = False
    ablation_hyperbolic: bool = False
    omic_sizes: list[int] | None = None
    training: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: str | Path) -> "HyperGPConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "HyperGPConfig":
        model = raw.get("model", {}) or {}
        imm = raw.get("imm", {}) or {}
        pib = raw.get("pib", {}) or {}
        hyperbolic = raw.get("hyperbolic", {}) or {}
        training = raw.get("training", {}) or {}
        ablation = raw.get("ablation", {}) or {}

        omic_sizes = model.get("omic_sizes")
        if omic_sizes == []:
            omic_sizes = None

        return cls(
            patch_dim=int(model.get("patch_dim", 768)),
            hidden_dim=int(model.get("hidden_dim", 512)),
            pathway_dim=int(model.get("pathway_dim", 256)),
            z_dim=int(model.get("z_dim", 256)),
            hyper_dim=int(model.get("hyper_dim", 512)),
            n_classes=int(model.get("n_classes", 4)),
            num_groups=int(model.get("num_groups", 10)),
            max_patches=int(training.get("max_patches", model.get("max_patches", 4096))),
            mask_ratio=float(imm.get("mask_ratio", 0.2)),
            topk_ratio_omics=float(pib.get("topk_ratio_omics", 0.5)),
            curv_init=float(hyperbolic.get("curv_init", 1.0)),
            dropout=float(model.get("dropout", training.get("dropout", 0.35))),
            aggregation_mode=str(ablation.get("aggregation_mode", model.get("aggregation_mode", "cls"))),
            ablation_imm=bool(ablation.get("ablation_imm", False)),
            ablation_hyperbolic=bool(ablation.get("ablation_hyperbolic", False)),
            omic_sizes=[int(x) for x in omic_sizes] if omic_sizes else None,
            training=training,
            raw=raw,
        )

    def with_omic_sizes(self, omic_sizes: list[int] | None) -> "HyperGPConfig":
        return replace(self, omic_sizes=omic_sizes or None)

    def to_namespace(self) -> SimpleNamespace:
        return SimpleNamespace(
            patch_dim=self.patch_dim,
            hidden_dim=self.hidden_dim,
            pathway_dim=self.pathway_dim,
            z_dim=self.z_dim,
            hyper_dim=self.hyper_dim,
            n_classes=self.n_classes,
            num_groups=self.num_groups,
            max_patches=self.max_patches,
            mask_ratio=self.mask_ratio,
            topk_ratio_omics=self.topk_ratio_omics,
            curv_init=self.curv_init,
            dropout=self.dropout,
            aggregation_mode=self.aggregation_mode,
            ablation_imm=self.ablation_imm,
            ablation_hyperbolic=self.ablation_hyperbolic,
            omic_sizes=self.omic_sizes,
        )
