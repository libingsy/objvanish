"""Real LiDAR 3D detector wrapper (OpenPCDet) for the full pipeline.

OBJVanish evaluates six OpenPCDet detectors (paper Sec 5.2):
  point-based      : PointRCNN, IA-SSD
  voxel-based      : SAFDNet, VoxelNeXt
  point-voxel-based: HEDNet, PDV

This module is a thin, lazy wrapper: it only imports `pcdet` when a detector is
actually built, so the CPU demo (which uses SurrogateLidarDetector) needs
neither OpenPCDet nor its CUDA ops installed. When the user provides a config +
checkpoint, `OpenPCDetDetector.score_cloud` runs the network on an inserted
point cloud and returns pedestrian detections in the (confidence, box) format
the evaluator and L_adv expect.

The six detectors map to these OpenPCDet config/ckpt pairs (fill in paths in
configs/full.yaml -> detectors.models):
  PointRCNN  tools/cfgs/kitti_models/pointrcnn.yaml
  IA-SSD     tools/cfgs/kitti_models/IA-SSD.yaml
  SAFDNet    tools/cfgs/kitti_models/safdnet.yaml   (or the author release)
  VoxelNeXt  tools/cfgs/kitti_models/voxelnext.yaml
  HEDNet     tools/cfgs/kitti_models/hednet.yaml
  PDV        tools/cfgs/kitti_models/pdv.yaml
"""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np


class OpenPCDetUnavailable(RuntimeError):
    """Raised when pcdet, a config or a checkpoint cannot be loaded."""


# The KITTI/CARLA pedestrian class names used in OpenPCDet configs.
PEDESTRIAN_CLASSES = ("Pedestrian", "pedestrian")


class OpenPCDetDetector:
    """One OpenPCDet detector scored on an in-memory point cloud."""

    def __init__(
        self,
        name: str,
        cfg_file: str,
        ckpt: str,
        class_names: Sequence[str] = ("Car", "Pedestrian", "Cyclist"),
        point_features: int = 4,
        device: str = "cuda",
        score_thresh: float = 0.1,
    ):
        self.name = name
        self.cfg_file = cfg_file
        self.ckpt = ckpt
        self.class_names = list(class_names)
        self.point_features = point_features
        self.device = device
        self.score_thresh = score_thresh
        self.model = None
        self._dataset = None

    # -- lazy load ----------------------------------------------------------
    def load(self) -> None:
        if self.model is not None:
            return
        for p in (self.cfg_file, self.ckpt):
            if not p or not Path(p).expanduser().is_file():
                raise OpenPCDetUnavailable(f"{self.name}: missing file {p!r}")
        try:
            import torch
            from pcdet.config import cfg, cfg_from_yaml_file
            from pcdet.datasets import DatasetTemplate
            from pcdet.models import build_network, load_data_to_gpu
            from pcdet.utils import common_utils
        except Exception as exc:  # pragma: no cover - requires pcdet install
            raise OpenPCDetUnavailable(
                f"{self.name}: OpenPCDet (pcdet) is not importable. Install it from "
                "https://github.com/open-mmlab/OpenPCDet and build its CUDA ops. "
                f"Import error: {exc}"
            ) from exc

        cfg_from_yaml_file(str(Path(self.cfg_file).expanduser()), cfg)
        logger = common_utils.create_logger()

        class _InMemory(DatasetTemplate):
            def __init__(self, dataset_cfg, class_names, point_feature_encoding):
                super().__init__(dataset_cfg=dataset_cfg, class_names=class_names,
                                 training=False, logger=logger)

        self._cfg = cfg
        self._torch = torch
        self._load_data_to_gpu = load_data_to_gpu
        self._dataset = _InMemory(cfg.DATA_CONFIG, self.class_names, None)
        model = build_network(model_cfg=cfg.MODEL, num_class=len(self.class_names), dataset=self._dataset)
        model.load_params_from_file(filename=str(Path(self.ckpt).expanduser()), logger=logger, to_cpu=False)
        model = model.to(self.device).eval()
        self.model = model

    # -- scoring ------------------------------------------------------------
    def score_cloud(
        self,
        points: np.ndarray,
        target_box: Sequence[float],
        triplet=None,
        view_key: str = "",
        n_object: Optional[int] = None,
    ) -> Tuple[float, List]:
        """Run the detector and return (matched pedestrian confidence, detections).

        `points` is (N, >=4): x, y, z, intensity[, time]. Detections are
        returned as (box7 = [x, y, z, w, l, h, yaw], score) for pedestrian
        boxes; the evaluator matches them to `target_box` by BEV IoU.
        """
        self.load()
        torch = self._torch
        pts = np.asarray(points, dtype=np.float32)
        if pts.shape[1] > self.point_features:
            pts = pts[:, : self.point_features]
        data_dict = self._dataset.prepare_data(data_dict={"points": pts})
        data_dict = self._dataset.collate_batch([data_dict])
        self._load_data_to_gpu(data_dict)
        with torch.no_grad():
            pred_dicts, _ = self.model.forward(data_dict)
        pred = pred_dicts[0]
        boxes = pred["pred_boxes"].cpu().numpy()
        scores = pred["pred_scores"].cpu().numpy()
        labels = pred["pred_labels"].cpu().numpy()
        ped_ids = {i + 1 for i, c in enumerate(self.class_names) if c in PEDESTRIAN_CLASSES}
        dets: List[Tuple[list, float]] = []
        for box, score, label in zip(boxes, scores, labels):
            if int(label) in ped_ids and float(score) >= self.score_thresh:
                dets.append((box.tolist(), float(score)))
        from detectors.loss import matched_confidence

        conf, _ = matched_confidence(dets, target_box, iou_delta=0.5)
        return conf, dets

    def close(self) -> None:
        self.model = None
        self._dataset = None
