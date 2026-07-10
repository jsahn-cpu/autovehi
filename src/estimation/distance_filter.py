from dataclasses import dataclass

import numpy as np


@dataclass
class DistanceState:
    detected: bool
    raw_distance_m: float
    filtered_distance_m: float
    confidence: float


class OneDimensionalKalmanFilter:
    """
    1D Kalman filter for distance measurements.

    State:
        x = distance

    Prediction:
        distance_next = distance_previous + noise

    Measurement:
        z = measured_distance
    """

    def __init__(
        self,
        initial_value=3.0,
        initial_uncertainty=1.0,
        process_noise=0.02,
        measurement_noise=0.08,
    ):
        self.initial_value = float(initial_value)
        self.initial_uncertainty = float(initial_uncertainty)
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)

        self.x = self.initial_value
        self.p = self.initial_uncertainty
        self.initialized = False

    def reset(self):
        self.x = self.initial_value
        self.p = self.initial_uncertainty
        self.initialized = False

    def update(self, measurement, detected=True):
        self.p = self.p + self.process_noise

        if not detected or measurement is None:
            return self.x

        z = float(measurement)

        if not np.isfinite(z):
            return self.x

        if z <= 0.0:
            return self.x

        if not self.initialized:
            self.x = z
            self.initialized = True
            return self.x

        k = self.p / (self.p + self.measurement_noise)
        self.x = self.x + k * (z - self.x)
        self.p = (1.0 - k) * self.p

        return self.x


class DistanceEstimator:
    """
    Filters front obstacle distance.

    Input:
        raw distance from LiDAR

    Output:
        filtered distance for decision layer
    """

    def __init__(self):
        self.filter = OneDimensionalKalmanFilter()

    def reset(self):
        self.filter.reset()

    def update(self, raw_distance_m, detected=True, confidence=1.0):
        filtered = self.filter.update(
            measurement=raw_distance_m,
            detected=detected,
        )

        if not detected or raw_distance_m is None:
            return DistanceState(
                detected=False,
                raw_distance_m=-1.0,
                filtered_distance_m=float(filtered),
                confidence=0.0,
            )

        return DistanceState(
            detected=True,
            raw_distance_m=float(raw_distance_m),
            filtered_distance_m=float(filtered),
            confidence=float(confidence),
        )