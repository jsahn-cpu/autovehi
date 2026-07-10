from dataclasses import dataclass

import numpy as np

from config.sensor_params import (
    LIDAR_FRONT_FOV_DEG,
    LIDAR_MIN_RANGE_M,
    LIDAR_MAX_RANGE_M,
    LIDAR_OBSTACLE_STOP_DISTANCE_M,
)


@dataclass
class ObstacleResult:
    detected: bool
    front_distance_m: float
    min_angle_rad: float
    point_xy: tuple
    confidence: float


class LidarFrontObstacleDetector:
    """
    Front obstacle detector using 2D LiDAR scan.

    Input:
        scan_points = list of (angle_rad, distance_m)

    angle convention:
        0 rad = vehicle forward
        positive = left
        negative = right
    """

    def __init__(
        self,
        front_fov_deg=LIDAR_FRONT_FOV_DEG,
        min_range_m=LIDAR_MIN_RANGE_M,
        max_range_m=LIDAR_MAX_RANGE_M,
        stop_distance_m=LIDAR_OBSTACLE_STOP_DISTANCE_M,
    ):
        self.front_fov_rad = np.deg2rad(front_fov_deg)
        self.min_range_m = float(min_range_m)
        self.max_range_m = float(max_range_m)
        self.stop_distance_m = float(stop_distance_m)

    def detect_from_scan_points(self, scan_points):
        best_distance = None
        best_angle = 0.0

        half_fov = self.front_fov_rad / 2.0

        for angle_rad, distance_m in scan_points:
            angle_rad = float(angle_rad)
            distance_m = float(distance_m)

            if not np.isfinite(angle_rad) or not np.isfinite(distance_m):
                continue

            if abs(angle_rad) > half_fov:
                continue

            if distance_m < self.min_range_m:
                continue

            if distance_m > self.max_range_m:
                continue

            if best_distance is None or distance_m < best_distance:
                best_distance = distance_m
                best_angle = angle_rad

        if best_distance is None:
            return ObstacleResult(
                detected=False,
                front_distance_m=-1.0,
                min_angle_rad=0.0,
                point_xy=(0.0, 0.0),
                confidence=0.0,
            )

        x = best_distance * np.cos(best_angle)
        y = best_distance * np.sin(best_angle)
        confidence = self._distance_confidence(best_distance)

        return ObstacleResult(
            detected=True,
            front_distance_m=float(best_distance),
            min_angle_rad=float(best_angle),
            point_xy=(float(x), float(y)),
            confidence=float(confidence),
        )

    def _distance_confidence(self, distance_m):
        if distance_m <= self.stop_distance_m:
            return 1.0

        if distance_m >= self.max_range_m:
            return 0.0

        confidence = 1.0 - (distance_m - self.stop_distance_m) / (
            self.max_range_m - self.stop_distance_m
        )

        return max(0.0, min(1.0, confidence))