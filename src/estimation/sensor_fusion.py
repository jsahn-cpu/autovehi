from dataclasses import dataclass

from src.estimation.kalman_filter import LaneStateKalmanFilter


@dataclass
class LaneState:
    detected: bool
    e_y_raw: float
    e_theta_raw: float
    e_y_filtered: float
    e_theta_filtered: float
    confidence: float
    right_margin_px: float


class LaneStateEstimator:
    """
    Applies Kalman filtering to right-solid-line-relative lane measurements.

    Input:
        raw e_y, raw e_theta from RightSolidLineDetector

    Output:
        filtered e_y, filtered e_theta for PID controller
    """

    def __init__(self):
        self.filter = LaneStateKalmanFilter()

    def reset(self):
        self.filter.reset()

    def update(self, lane_measurement):
        if lane_measurement is None or not lane_measurement.detected:
            e_y_filtered, e_theta_filtered = self.filter.update(
                measurement=None,
                detected=False,
            )

            return LaneState(
                detected=False,
                e_y_raw=0.0,
                e_theta_raw=0.0,
                e_y_filtered=float(e_y_filtered),
                e_theta_filtered=float(e_theta_filtered),
                confidence=0.0,
                right_margin_px=9999.0,
            )

        e_y_filtered, e_theta_filtered = self.filter.update(
            measurement=[
                lane_measurement.e_y,
                lane_measurement.e_theta,
            ],
            detected=True,
        )

        return LaneState(
            detected=True,
            e_y_raw=float(lane_measurement.e_y),
            e_theta_raw=float(lane_measurement.e_theta),
            e_y_filtered=float(e_y_filtered),
            e_theta_filtered=float(e_theta_filtered),
            confidence=float(lane_measurement.confidence),
            right_margin_px=float(lane_measurement.right_margin_px),
        )