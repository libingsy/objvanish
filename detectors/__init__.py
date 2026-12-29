"""LiDAR 3D detectors for OBJVanish.

A differentiable surrogate (`SurrogateLidarDetector`) for the CPU demo, and the
real OpenPCDet wrapper (`OpenPCDetDetector`) for the full pipeline. Both expose the
same `score_cloud(points, target_box, triplet, view_key) -> (conf, detections)`
interface so the evaluator and the attack loop do not care which is active.
"""

from typing import Dict, List

from detectors.loss import adv_loss, adv_loss_from_confidence, matched_confidence, max_box_iou
from detectors.openpcdet import OpenPCDetDetector, OpenPCDetUnavailable
from detectors.surrogate import DeterministicTextEncoder, SurrogateLidarDetector

__all__ = [
    "SurrogateLidarDetector",
    "DeterministicTextEncoder",
    "OpenPCDetDetector",
    "OpenPCDetUnavailable",
    "adv_loss",
    "adv_loss_from_confidence",
    "matched_confidence",
    "max_box_iou",
    "build_detectors",
]


def build_detectors(cfg: dict, space, use_real: bool, device: str = "cpu") -> List:
    """Construct the detector ensemble selected by the config.

    CPU-demo mode returns one `SurrogateLidarDetector`. Real mode builds one
    `OpenPCDetDetector` per entry in `cfg['detectors']['models']`.
    """
    if not use_real:
        print("[Info] Using SurrogateLidarDetector")
        return [SurrogateLidarDetector(space, device=device,
                                       seed=int(cfg.get("experiment", {}).get("seed", 42)))]
    det_cfg = cfg.get("detectors", {})
    models: Dict[str, dict] = det_cfg.get("models", {}) or {}
    if not models:
        raise OpenPCDetUnavailable(
            "--use_real_models needs detectors.models in the config: a name -> "
            "{cfg_file, ckpt} entry for each OpenPCDet detector to evaluate."
        )
    built = []
    for name, spec in models.items():
        built.append(
            OpenPCDetDetector(
                name=name,
                cfg_file=spec.get("cfg_file", ""),
                ckpt=spec.get("ckpt", ""),
                class_names=spec.get("class_names", det_cfg.get("class_names", ("Car", "Pedestrian", "Cyclist"))),
                point_features=int(spec.get("point_features", det_cfg.get("point_features", 4))),
                device=device,
                score_thresh=float(det_cfg.get("score_thresh", 0.1)),
            )
        )
    print(f"[Info] Using OpenPCDet detectors: {', '.join(m.name for m in built)}")
    return built
