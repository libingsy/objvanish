"""Detector-aware adversarial objective L_adv (paper Eq. 3-4).

Given the detector predictions {(b_i, c_i)} on the point cloud P and the
ground-truth box b* of the inserted pedestrian, the adversarial loss is

    L_adv(D(P), Y) = max( max_i [ c_i * 1{IoU(b_i, b*) > delta} ],  eta )

i.e. the highest confidence among boxes overlapping the target (IoU > delta,
e.g. 0.5), clamped below by a margin eta = 0.1 so the optimiser stops deforming
the object once the attack already succeeds. Minimising L_adv drives the target
confidence down until no box matches the pedestrian.
"""

from typing import List, Optional, Sequence, Tuple

import torch


def box_iou_3d_bev(a: Sequence[float], b: Sequence[float]) -> float:
    """BEV IoU of two axis-aligned boxes [x, y, z, w, l, h] (yaw ignored).

    A lightweight proxy for 3D IoU: it uses the bird's-eye-view (x-y)
    overlap, which is what the DSR/ASR thresholds key on in practice. When a
    real detector returns oriented boxes, replace this with its own 3D IoU.
    """
    ax, ay, _, aw, al, _ = a[:6]
    bx, by, _, bw, bl, _ = b[:6]
    ax0, ax1 = ax - aw / 2, ax + aw / 2
    ay0, ay1 = ay - al / 2, ay + al / 2
    bx0, bx1 = bx - bw / 2, bx + bw / 2
    by0, by1 = by - bl / 2, by + bl / 2
    ix = max(min(ax1, bx1) - max(ax0, bx0), 0.0)
    iy = max(min(ay1, by1) - max(ay0, by0), 0.0)
    inter = ix * iy
    union = aw * al + bw * bl - inter
    return float(inter / union) if union > 1e-9 else 0.0


def matched_confidence(
    detections: List[Tuple[Sequence[float], float]],
    target_box: Optional[Sequence[float]],
    iou_delta: float = 0.5,
) -> Tuple[float, Optional[Sequence[float]]]:
    """Highest confidence among boxes overlapping `target_box` with IoU > delta."""
    best, best_box = 0.0, None
    if target_box is None:
        return best, best_box
    for box, conf in detections:
        if box_iou_3d_bev(box, target_box) > iou_delta and conf > best:
            best, best_box = float(conf), box
    return best, best_box


def max_box_iou(
    detections: List[Tuple[Sequence[float], float]],
    target_box: Optional[Sequence[float]],
    score_thresh: float = 0.1,
) -> float:
    """Highest IoU with `target_box` over the boxes the detector outputs.

    Boxes scoring below `score_thresh` are not output; 0.0 means no box is left.
    """
    if target_box is None:
        return 0.0
    return max((box_iou_3d_bev(box, target_box) for box, conf in detections
                if conf >= score_thresh), default=0.0)


def adv_loss_from_confidence(confidence: torch.Tensor, eta: float = 0.1) -> torch.Tensor:
    """L_adv for a single view: max(confidence, eta), differentiable in `confidence`."""
    eta_t = torch.as_tensor(eta, dtype=confidence.dtype, device=confidence.device)
    return torch.maximum(confidence, eta_t)


def adv_loss(confidences: Sequence[torch.Tensor], eta: float = 0.1, reduce: str = "mean") -> torch.Tensor:
    """Aggregate L_adv over several views.

    `reduce="mean"` averages the per-view clamped confidences (smooth for
    gradient descent); `reduce="max"` is the strict worst-view objective.
    """
    per_view = torch.stack([adv_loss_from_confidence(c, eta) for c in confidences])
    return per_view.max() if reduce == "max" else per_view.mean()
