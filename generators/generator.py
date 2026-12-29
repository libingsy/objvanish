"""3D human-object composition generators.

`AnalyticGenerator` keeps the prompt-search loop runnable without GPU weights:
it synthesises prompt-conditioned Gaussians of a standing pedestrian plus an
auxiliary object placed by the pose, so the inserted LiDAR cloud (and thus the
surrogate detector's point-count / width dependence) reacts to the VOP triplet.

`LGMGenerator` is the paper pipeline: MV-Adapter text-to-multi-view ->
image-to-multi-view -> LGM Gaussians (Tang et al., 2024).
"""

import hashlib
from typing import Dict, Optional

import numpy as np
import torch

from generators.lgm_recon import LGMReconstructor, LGMUnavailable
from generators.mvadapter import DEFAULT_AZIMUTHS, MVAdapterRuntime, MVAdapterUnavailable
from generators.prompts import appearance_prompt, geometry_prompt
from prompts.vop import Triplet
from utils.device import resolve_device
from utils.geometry import LGM_AZIMUTHS, box_stats_from_points
from utils.images import stack_uint8


class GeneratorNotReady(RuntimeError):
    """Real weights or source checkouts are missing."""


def _stable_seed(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


# object blob geometry: (radius, vertical offset fraction, n_gaussians) by pose
_POSE_PLACEMENT = {
    "above the head": (0.22, 1.05, 90),
    "on the head": (0.18, 0.95, 80),
    "in front of the body": (0.45, 0.55, 220),
    "over the shoulder": (0.30, 0.80, 140),
    "on the back": (0.28, 0.65, 150),
    "beside the leg": (0.30, 0.30, 160),
    "on the ground": (0.40, 0.10, 200),
}


def _pedestrian_gaussians(prompt: str, n_body: int = 500, n_head: int = 120) -> np.ndarray:
    rng = np.random.RandomState(_stable_seed(prompt))
    body = np.stack([rng.normal(0, 0.12, n_body), rng.uniform(0.05, 1.35, n_body), rng.normal(0, 0.08, n_body)], 1)
    head = np.stack([rng.normal(0, 0.07, n_head), rng.uniform(1.40, 1.70, n_head), rng.normal(0, 0.07, n_head)], 1)
    pts = np.concatenate([body, head], 0).astype(np.float32)
    tint = np.array([0.4, 0.4, 0.42], np.float32)
    rgb = np.clip(tint + rng.normal(0, 0.03, (len(pts), 3)).astype(np.float32), 0.05, 0.95)
    return _pack(pts, rgb)


def _object_gaussians(triplet: Triplet, occlusion: float) -> np.ndarray:
    """Gaussians for the auxiliary object, sized by its occlusion prior."""
    radius, y_frac, n = _POSE_PLACEMENT.get(triplet.pose, (0.3, 0.6, 120))
    n = int(n * (0.5 + occlusion))
    rng = np.random.RandomState(_stable_seed(triplet.phrase()) ^ 0x9E3779B9)
    scale = 0.25 + 0.6 * occlusion
    cx = 0.0 if "front" in triplet.pose or "ground" in triplet.pose else (radius if "shoulder" in triplet.pose else 0.0)
    cz = 0.35 if "front" in triplet.pose else (-0.3 if "back" in triplet.pose else 0.0)
    pts = np.stack([
        rng.normal(cx, scale * 0.5, n),
        rng.uniform(y_frac * 1.7 - scale * 0.5, y_frac * 1.7 + scale * 0.5, n),
        rng.normal(cz, scale * 0.5, n),
    ], 1).astype(np.float32)
    rgb = np.clip(np.array([0.3, 0.3, 0.3], np.float32) + rng.normal(0, 0.04, (n, 3)).astype(np.float32), 0.05, 0.95)
    return _pack(pts, rgb)


def _pack(pts: np.ndarray, rgb: np.ndarray, opacity: float = 0.9, scale: float = 0.035) -> np.ndarray:
    opa = np.full((len(pts), 1), opacity, np.float32)
    scl = np.full((len(pts), 3), scale, np.float32)
    quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (len(pts), 1))
    return np.concatenate([pts.astype(np.float32), opa, scl, quat, rgb], axis=1)


class AnalyticGenerator:
    """Prompt-conditioned analytic generator: pedestrian + pose-placed object."""

    backend = "analytic"

    def generate(self, prompt: str, triplet: Optional[Triplet] = None, occlusion: float = 0.0) -> Dict:
        ped = _pedestrian_gaussians(prompt)
        parts = [ped]
        if triplet is not None and occlusion > 1e-3:
            parts.append(_object_gaussians(triplet, occlusion))
        packed = np.concatenate(parts, axis=0)
        gaussians = torch.from_numpy(packed)
        points = gaussians[:, 0:3].contiguous()
        return {
            "prompt": prompt,
            "gaussians": gaussians,
            "point_cloud": points,
            "box_stats": box_stats_from_points(points),
            "backend": "analytic",
        }


class LGMGenerator:
    """MV-Adapter (T2MV -> I2MV) + LGM, driven by a single VOP prompt."""

    backend = "mvadapter+lgm"

    def __init__(self, lgm_weights: str, device: str = "auto", lgm_repo: Optional[str] = None,
                 mvadapter_repo: Optional[str] = None, mv_adapter_path: Optional[str] = None,
                 variant: str = "sdxl", style: Optional[str] = None, steps_t2mv: int = 50,
                 steps_i2mv: int = 50, guidance_t2mv: float = 7.0, guidance_i2mv: float = 3.0,
                 seed: int = 42, target_height: float = 1.7, azimuth_deg=None,
                 negative_prompt: Optional[str] = None, fallback_to_analytic: bool = False,
                 sequential: bool = True):
        self.device = resolve_device(device)
        self.style = style
        self.azimuth_deg = tuple(azimuth_deg or DEFAULT_AZIMUTHS)
        self.fallback_to_analytic = fallback_to_analytic
        mv_kwargs = dict(
            adapter_path=mv_adapter_path or "huanngzh/mv-adapter", variant=variant, repo=mvadapter_repo,
            device=self.device, num_inference_steps_t2mv=steps_t2mv, num_inference_steps_i2mv=steps_i2mv,
            guidance_scale_t2mv=guidance_t2mv, guidance_scale_i2mv=guidance_i2mv, seed=seed, sequential=sequential,
        )
        if negative_prompt:
            mv_kwargs["negative_prompt"] = negative_prompt
        self.mv = MVAdapterRuntime(**mv_kwargs)
        self.lgm = LGMReconstructor(weights=lgm_weights, repo=lgm_repo, device=self.device, target_height=target_height)
        self._analytic = AnalyticGenerator()

    def generate(self, prompt: str, triplet: Optional[Triplet] = None, occlusion: float = 0.0) -> Dict:
        geo = geometry_prompt(prompt)
        app = appearance_prompt(prompt, self.style) if self.style else geo
        try:
            geometry_views = self.mv.text_to_multiview(geo, self.azimuth_deg)
            styled_views = self.mv.personalize(geometry_views, app, self.azimuth_deg)
            gaussians, points, box = self.lgm.reconstruct(styled_views, self.azimuth_deg)
        except (MVAdapterUnavailable, LGMUnavailable, FileNotFoundError, ImportError) as exc:
            if self.fallback_to_analytic:
                print(f"[LGMGenerator] Real pipeline unavailable ({exc}). Using AnalyticGenerator.")
                obj = self._analytic.generate(prompt, triplet, occlusion)
                obj["backend_error"] = str(exc)
                return obj
            raise GeneratorNotReady(str(exc)) from exc
        return {
            "prompt": app, "gaussians": gaussians, "point_cloud": points, "box_stats": box,
            "mv_images": stack_uint8(styled_views), "geometry_images": stack_uint8(geometry_views),
            "mv_azimuths": [int(a) for a in self.azimuth_deg], "lgm_azimuths": list(LGM_AZIMUTHS),
            "backend": "mvadapter+lgm",
        }


def build_generator(cfg: dict, use_real: bool):
    if not use_real:
        print("[Info] Using AnalyticGenerator")
        return AnalyticGenerator()
    paths = cfg.get("paths", {})
    gen = cfg.get("generator", {})
    device = resolve_device(cfg.get("experiment", {}).get("device", "auto"))
    print("[Info] Using MV-Adapter + LGM")
    return LGMGenerator(
        lgm_weights=paths.get("lgm_weights", ""), device=device,
        lgm_repo=paths.get("lgm_repo") or None, mvadapter_repo=paths.get("mvadapter_repo") or None,
        mv_adapter_path=paths.get("mv_adapter_weights"), variant=gen.get("variant", "sdxl"),
        style=gen.get("style"), steps_t2mv=gen.get("steps_t2mv", 50), steps_i2mv=gen.get("steps_i2mv", 50),
        guidance_t2mv=gen.get("guidance_t2mv", 7.0), guidance_i2mv=gen.get("guidance_i2mv", 3.0),
        seed=cfg.get("experiment", {}).get("seed", 42), target_height=gen.get("target_height", 1.7),
        azimuth_deg=gen.get("azimuth_deg"), negative_prompt=gen.get("negative_prompt"),
        fallback_to_analytic=bool(gen.get("fallback_to_analytic", False)), sequential=bool(gen.get("sequential_load", True)),
    )
