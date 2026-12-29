"""Scenes the inserted pedestrian is scored in.

OBJVanish collects LiDAR in CARLA with a KITTI sensor configuration (paper
Sec 5.2) and also on real RS-Ruby 128-beam sweeps. The CPU demo does not run
CARLA, so `synthetic_scene` builds a structured Velodyne-style ground sweep in
the LiDAR frame (z up) with a realistic ring/azimuth grid, which is all the
object-insertion model (scene/object_insert.py) needs to ray-cast the object
into the beams and to drop occluded background returns.

`SceneProvider.synthetic_scene(...)` builds the CPU-demo sweeps, and
`SceneProvider.frame_from_points(...)` wraps a real CARLA / KITTI sweep and its
calibration into the same `Scene`. A scene yields:

    sweeps      : list[LidarSweep]   (one keyframe sweep in the CPU demo)
    beams       : BeamModel          (ring elevations + azimuth step)
    translation : (3,) placement of the pedestrian's feet in the LiDAR frame
    target_box  : [x, y, z, w, l, h] ground-truth box used for IoU matching
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from scene.lidar_sensor import BeamModel, LidarSweep


# KITTI Velodyne HDL-64 vertical field of view, reused for CARLA (paper Sec 5.2).
KITTI_ELEV_DEG = (-24.9, 2.0)
SENSOR_HEIGHT = 1.73  # meters above ground (KITTI)


def _ring_elevations(n_beams: int, elev_deg: Sequence[float]) -> np.ndarray:
    return np.deg2rad(np.linspace(elev_deg[0], elev_deg[1], n_beams))


def synthetic_ground_sweep(
    n_beams: int = 64,
    azimuth_step_deg: float = 0.18,
    sensor_height: float = SENSOR_HEIGHT,
    max_range: float = 70.0,
    elev_deg: Sequence[float] = KITTI_ELEV_DEG,
    jitter: float = 0.01,
    seed: int = 0,
) -> LidarSweep:
    """A ground-plane sweep with a Velodyne ring/azimuth grid (z-up, sensor at origin)."""
    rng = np.random.RandomState(seed)
    elev = _ring_elevations(n_beams, elev_deg)
    az = np.arange(-np.pi, np.pi, np.deg2rad(azimuth_step_deg))
    pts, rings = [], []
    for r_idx, e in enumerate(elev):
        se = np.sin(e)
        if se >= -1e-3:
            continue  # beams at/above horizon never hit the ground
        rng_r = sensor_height / (-se)
        if rng_r > max_range:
            continue
        ce = np.cos(e)
        rr = rng_r + rng.normal(0.0, jitter, len(az))
        x = rr * ce * np.cos(az)
        y = rr * ce * np.sin(az)
        z = rr * se
        inten = np.clip(0.3 + rng.normal(0.0, 0.05, len(az)), 0.0, 1.0)
        pts.append(np.stack([x, y, z, inten], axis=1).astype(np.float32))
        rings.append(np.full(len(az), r_idx, dtype=np.int32))
    points = np.concatenate(pts, axis=0) if pts else np.zeros((0, 4), np.float32)
    ring = np.concatenate(rings, axis=0) if rings else np.zeros((0,), np.int32)
    return LidarSweep(points=points, ring=ring, origin=np.zeros(3), rotation=np.eye(3), time_lag=0.0)


@dataclass
class Scene:
    sweeps: List[LidarSweep]
    beams: BeamModel
    translation: np.ndarray
    target_box: list
    name: str = "synthetic"


class SceneProvider:
    """Scenes to insert and score the pedestrian in."""

    def __init__(self, n_beams: int = 64, sensor_height: float = SENSOR_HEIGHT,
                 pedestrian_size: Sequence[float] = (0.6, 0.6, 1.7)):
        self.n_beams = n_beams
        self.sensor_height = sensor_height
        self.pedestrian_size = tuple(pedestrian_size)

    # -- synthetic scene ----------------------------------------------------
    def synthetic_scene(self, distance: float = 8.0, azimuth_deg: float = 0.0,
                        n_beams: Optional[int] = None, seed: int = 0, name: str = "synthetic") -> Scene:
        """A single ground sweep with a placement `distance` m ahead of the ego."""
        n_beams = n_beams or self.n_beams
        sweep = synthetic_ground_sweep(n_beams=n_beams, sensor_height=self.sensor_height, seed=seed)
        beams = BeamModel.measure(sweep.sensor_frame(sweep.points[:, :3]), sweep.ring, n_rings=n_beams)
        a = np.deg2rad(azimuth_deg)
        translation = np.array([distance * np.cos(a), distance * np.sin(a), -self.sensor_height], dtype=np.float64)
        w, l, h = self.pedestrian_size
        target_box = [float(translation[0]), float(translation[1]),
                      float(translation[2] + h / 2), w, l, h]
        return Scene([sweep], beams, translation, target_box, name=name)

    def scenes(self, distances=(8.0,), azimuths=(0.0,), seed: int = 0) -> List[Scene]:
        out = []
        for i, d in enumerate(distances):
            for j, az in enumerate(azimuths):
                out.append(self.synthetic_scene(distance=d, azimuth_deg=az, seed=seed + 7 * i + j,
                                                name=f"synthetic_d{d:g}_a{az:g}"))
        return out

    # -- real sweeps (CARLA / KITTI) ----------------------------------------
    def frame_from_points(
        self,
        points,
        target_box: Sequence[float],
        ring=None,
        origin=None,
        rotation=None,
        n_rings: Optional[int] = None,
        name: str = "frame",
    ) -> Scene:
        """Build a `Scene` from a real LiDAR sweep (CARLA Sec 5.2, or KITTI Tab. 3).

        `points` is (N, >=4) with x, y, z, intensity in the LiDAR frame (z up);
        `target_box` is [x, y, z, w, l, h] for the pedestrian to insert. `ring`
        is the per-point laser index; when it is omitted the rings are inferred
        by binning the elevation angle into `n_rings` layers. `origin` /
        `rotation` give the ego calibration and default to the identity frame.
        """
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 4:
            raise ValueError("points must be (N, >=4): x, y, z, intensity")
        n_rings = int(n_rings or self.n_beams)
        xyz = pts[:, :3].astype(np.float64)
        if ring is None:
            flat = np.hypot(xyz[:, 0], xyz[:, 1])
            elev = np.arctan2(xyz[:, 2], np.maximum(flat, 1e-6))
            ring = np.empty(len(pts), dtype=np.int32)
            ring[np.argsort(elev)] = np.minimum(
                np.arange(len(pts)) * n_rings // max(len(pts), 1), n_rings - 1
            )
        ring = np.asarray(ring, dtype=np.int32)
        origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=np.float64)
        rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
        sweep = LidarSweep(points=pts[:, :4], ring=ring, origin=origin, rotation=rotation)
        beams = BeamModel.measure(sweep.sensor_frame(xyz), ring, n_rings=n_rings)
        box = [float(v) for v in target_box]
        translation = np.array([box[0], box[1], box[2] - box[5] / 2.0], dtype=np.float64)
        return Scene([sweep], beams, translation, box, name=name)
