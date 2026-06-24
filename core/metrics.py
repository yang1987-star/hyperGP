from __future__ import annotations

import numpy as np
import torch


def calculate_risk(logits: torch.Tensor) -> np.ndarray:
    """Convert discrete hazard logits to scalar risk scores."""
    hazards = torch.sigmoid(logits)
    survival = torch.cumprod(1.0 - hazards, dim=1)
    risk = -torch.sum(survival, dim=1)
    return risk.detach().cpu().numpy()


def concordance_index(risk_scores, event_times, censorship) -> float:
    """Harrell C-index for 0=event, 1=censored survival labels."""
    risk = np.asarray(risk_scores, dtype=float)
    times = np.asarray(event_times, dtype=float)
    cens = np.asarray(censorship, dtype=int)
    events = cens == 0

    permissible = 0.0
    concordant = 0.0

    n = len(risk)
    for i in range(n):
        for j in range(i + 1, n):
            if times[i] == times[j]:
                continue

            if events[i] and times[i] < times[j]:
                permissible += 1.0
                if risk[i] > risk[j]:
                    concordant += 1.0
                elif risk[i] == risk[j]:
                    concordant += 0.5
            elif events[j] and times[j] < times[i]:
                permissible += 1.0
                if risk[j] > risk[i]:
                    concordant += 1.0
                elif risk[i] == risk[j]:
                    concordant += 0.5

    if permissible == 0:
        return float("nan")
    return float(concordant / permissible)
