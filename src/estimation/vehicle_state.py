from dataclasses import dataclass


@dataclass
class VehicleState:
    """
    Estimated vehicle state in odom frame.

    Frame:
        odom -> base_link

    base_link:
        rear axle center
        x forward
        y left
    """

    x_m: float = 0.0
    y_m: float = 0.0
    theta_rad: float = 0.0

    speed_mps: float = 0.0
    steering_angle_rad: float = 0.0
    yaw_rate_radps: float = 0.0

    timestamp: float = 0.0