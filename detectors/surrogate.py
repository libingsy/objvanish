"""Differentiable surrogate for a LiDAR 3D detector, and a frozen text encoder.

The CPU demo runs the full attack loop without CARLA, without KITTI and without
any detector weights. Two pieces make that possible:

* `DeterministicTextEncoder` - a frozen text encoder. Enc(token) is a fixed
  pseudo-random embedding (seeded by the token's hash), so the latent
  composition E_x = sum_i pi_x[i] Enc(x_i) of Eq. 5 is well-defined and
  differentiable in pi. It mirrors the frozen SDXL/CLIP text encoder.

* `SurrogateLidarDetector` - a differentiable confidence model over the VOP
  selection. It encodes the paper's empirical priors (object combinations
  dominate; torso/feet occlusion evade best; verb-only helps little) so that
  Gumbel-Softmax + Adam actually descends toward the evasive compositions the
  paper reports. It exposes:
    - `confidence_soft(selection)`  -> differentiable scalar for L_adv;
    - `score_cloud(points, box, triplet)` -> (confidence, box) for DSR/ASR eval.

A real detector (detectors/openpcdet.py) implements the same `score_cloud`
interface; swapping it in makes the eval path exact. Gradient-based prompt
optimisation then needs this surrogate (or a trained differentiable surrogate)
in place of the non-differentiable detector, exactly as the paper assumes a
"differentiable surrogate LiDAR-based 3D object detector".
"""

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from prompts.vop import Triplet, VOPSpace


def _seed_from(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


class DeterministicTextEncoder:
    """Frozen deterministic text encoder: token -> fixed embedding (no grad)."""

    def __init__(self, dim: int = 64, device: str = "cpu"):
        self.dim = dim
        self.device = device
        self._cache: Dict[str, torch.Tensor] = {}

    def encode(self, token: str) -> torch.Tensor:
        if token not in self._cache:
            rng = np.random.RandomState(_seed_from(token))
            vec = torch.tensor(rng.randn(self.dim), dtype=torch.float32, device=self.device)
            self._cache[token] = vec / vec.norm().clamp_min(1e-8)
        return self._cache[token]

    def encode_pool(self, tokens: Sequence[str]) -> torch.Tensor:
        """(|pool|, dim) matrix of embeddings for one VOP subset."""
        return torch.stack([self.encode(t) for t in tokens], dim=0)


class SurrogateLidarDetector:
    """Differentiable confidence prior over the VOP space (surrogate detector)."""

    name = "surrogate"

    def __init__(
        self,
        space: VOPSpace,
        device: str = "cpu",
        bias: float = 2.2,      # sigmoid(bias) ~ 0.90 benign detection confidence
        gain: float = 6.0,      # how sharply evasion lowers confidence
        w_combo: float = 1.0,   # object x pose occlusion (dominant term, Tab. 1)
        w_verb: float = 0.3,    # verb only unlocks the composition (limited gain, Tab. 2)
        seed: int = 42,
    ):
        self.space = space
        self.device = device
        self.bias = bias
        self.gain = gain
        self.w_combo = w_combo
        self.w_verb = w_verb
        self.seed = seed
        self.obj_w = torch.tensor(space.object_weights(), dtype=torch.float32, device=device)
        self.pose_w = torch.tensor(space.pose_weights(), dtype=torch.float32, device=device)
        self.verb_w = torch.tensor(space.verb_weights(), dtype=torch.float32, device=device)
        self.pair = torch.tensor(space.strong_pair_matrix(), dtype=torch.float32, device=device)

    # -- evasion score ------------------------------------------------------
    def _evasion(self, pi_v: torch.Tensor, pi_o: torch.Tensor, pi_p: torch.Tensor) -> torch.Tensor:
        occ = (pi_o * self.obj_w).sum()
        region = (pi_p * self.pose_w).sum()
        enable = (pi_v * self.verb_w).sum()
        pair_bonus = pi_v @ self.pair @ pi_o
        return self.w_combo * occ * region + self.w_verb * enable * occ + pair_bonus

    def confidence_soft(self, selection) -> torch.Tensor:
        """Differentiable detection confidence in (0, 1) from a soft VOP selection."""
        evasion = self._evasion(selection.pi_v, selection.pi_o, selection.pi_p)
        return torch.sigmoid(self.bias - self.gain * evasion)

    # -- evaluation path ----------------------------------------------------
    def score_cloud(
        self,
        points: np.ndarray,
        target_box: Sequence[float],
        triplet: Optional[Triplet] = None,
        view_key: str = "",
        n_object: Optional[int] = None,
    ) -> Tuple[float, List]:
        """Confidence + detections for one inserted object (DSR/ASR path).

        The confidence matches `confidence_soft` at the hard triplet, with a
        small point-cloud dependence (very sparse object clusters read as less
        pedestrian-like, mirroring the ~40-return finding) and a deterministic
        per-view jitter so yaws/scenes are not identical. `n_object` is the
        number of returns on the inserted object (preferred over `len(points)`,
        which is the whole scene).
        """
        if triplet is None:
            base_conf = 0.9
        else:
            iv = self.space.verbs.index(triplet.verb)
            io = self.space.objects.index(triplet.obj)
            ip = self.space.poses.index(triplet.pose)
            oh_v = torch.zeros(len(self.space.verbs)); oh_v[iv] = 1.0
            oh_o = torch.zeros(len(self.space.objects)); oh_o[io] = 1.0
            oh_p = torch.zeros(len(self.space.poses)); oh_p[ip] = 1.0
            with torch.no_grad():
                evasion = self._evasion(oh_v.to(self.device), oh_o.to(self.device), oh_p.to(self.device))
                base_conf = float(torch.sigmoid(self.bias - self.gain * evasion))

        if n_object is not None:
            n = int(n_object)
        else:
            n = 0 if points is None else int(len(points))
        sparsity = np.clip((n - 20) / 60.0, 0.0, 1.0)  # <20 pts -> faint, >80 -> full
        rng = np.random.RandomState((_seed_from(view_key) ^ self.seed) & 0xFFFFFFFF)
        jitter = float(rng.uniform(-0.04, 0.04))
        conf = float(np.clip(base_conf * (0.5 + 0.5 * sparsity) + jitter, 0.0, 1.0))
        return conf, [(list(target_box), conf)]

    def close(self) -> None:  # parity with the worker-backed real detector
        pass
