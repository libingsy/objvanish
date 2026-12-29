"""Scene construction and object insertion into LiDAR sweeps."""

from scene.carla_scene import Scene, SceneProvider, synthetic_ground_sweep
from scene.lidar_sensor import BeamModel, LidarSweep
from scene.object_insert import (
    insert_lidar,
    place_gaussians,
    squeeze_standing,
    trim_background,
    walk_velocity,
)

__all__ = [
    "Scene",
    "SceneProvider",
    "synthetic_ground_sweep",
    "BeamModel",
    "LidarSweep",
    "insert_lidar",
    "place_gaussians",
    "squeeze_standing",
    "trim_background",
    "walk_velocity",
]
