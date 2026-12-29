"""Gumbel-Softmax relaxation over the VOP logits (paper Sec 4.1).

The discrete prompt space P is too large to enumerate under a black-box
objective, so OBJVanish introduces three learnable logit vectors

    w_v in R^|Pv|,  w_o in R^|Po|,  w_p in R^|Pp|

parameterising categorical distributions over the verb / object / pose subsets.
To optimise over discrete choices with gradients, each distribution is relaxed
with the Gumbel-Softmax (Jang et al., 2016):

    pi_x = softmax((w_x + g) / tau),   g ~ Gumbel(0, 1)

and the component latent is the soft-weighted mix  E_x = sum_i pi_x[i] Enc(x_i).
At evaluation / deployment the hard choice is arg max_i w_x[i] (Eq. 7), which
guarantees a physically available object.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VOPSelection:
    """One (soft, hard) selection of the three categorical distributions."""

    pi_v: torch.Tensor
    pi_o: torch.Tensor
    pi_p: torch.Tensor
    idx_v: int
    idx_o: int
    idx_p: int


class VOPLogits(nn.Module):
    """Learnable logits w_v, w_o, w_p with Gumbel-Softmax sampling."""

    def __init__(self, n_verbs: int, n_objects: int, n_poses: int, init_std: float = 0.0):
        super().__init__()
        self.w_v = nn.Parameter(init_std * torch.randn(n_verbs))
        self.w_o = nn.Parameter(init_std * torch.randn(n_objects))
        self.w_p = nn.Parameter(init_std * torch.randn(n_poses))

    def _relax(self, logits: torch.Tensor, tau: float, hard: bool, sample: bool) -> torch.Tensor:
        if sample:
            return F.gumbel_softmax(logits, tau=tau, hard=hard)
        # Deterministic relaxation (no Gumbel noise): plain / straight-through softmax.
        soft = F.softmax(logits / max(tau, 1e-6), dim=-1)
        if not hard:
            return soft
        index = soft.argmax(dim=-1, keepdim=True)
        hard_oh = torch.zeros_like(soft).scatter_(-1, index, 1.0)
        return hard_oh - soft.detach() + soft

    def forward(self, tau: float = 1.0, hard: bool = False, sample: bool = True) -> VOPSelection:
        pi_v = self._relax(self.w_v, tau, hard, sample)
        pi_o = self._relax(self.w_o, tau, hard, sample)
        pi_p = self._relax(self.w_p, tau, hard, sample)
        return VOPSelection(
            pi_v=pi_v,
            pi_o=pi_o,
            pi_p=pi_p,
            idx_v=int(self.w_v.argmax()),
            idx_o=int(self.w_o.argmax()),
            idx_p=int(self.w_p.argmax()),
        )

    @torch.no_grad()
    def hard_indices(self) -> Tuple[int, int, int]:
        """arg max selection used at deployment (Eq. 7)."""
        return int(self.w_v.argmax()), int(self.w_o.argmax()), int(self.w_p.argmax())

    @torch.no_grad()
    def distributions(self) -> Dict[str, list]:
        return {
            "verb": F.softmax(self.w_v, dim=-1).tolist(),
            "object": F.softmax(self.w_o, dim=-1).tolist(),
            "pose": F.softmax(self.w_p, dim=-1).tolist(),
        }


def anneal_tau(step: int, total: int, tau_start: float = 2.0, tau_end: float = 0.3) -> float:
    """Linear temperature anneal from `tau_start` to `tau_end` over `total` steps."""
    if total <= 1:
        return tau_end
    frac = min(max(step / (total - 1), 0.0), 1.0)
    return tau_start + (tau_end - tau_start) * frac
