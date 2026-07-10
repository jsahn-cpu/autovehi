from dataclasses import dataclass

from config.sensor_params import RIGHT_LINE_MIN_MARGIN_PX
from src.control.pid_controller import PIDController


@dataclass
class VehicleCommand:
    drive_command: str
    steer_command: str
    stop_command: str
    steer_value: float
    drive_pwm: int
    detected: bool
    safety_override: bool
    reason: str


class RightLinePIDController:
    """
    PID controller for right solid line offset following.

    Sign convention:
        steer_value > 0 means turn right.
        steer_value < 0 means turn left.

    Arduino assumption:
        ST positive -> right steering
        ST negative -> left steering

    If actual steering is opposite, set steering_sign=-1.0.
    """

    def __init__(
        self,
        drive_pwm=60,
        steering_pwm_max=80,
        steering_deadband=0.04,
        steering_pulse_ms=60,
        kp=0.9,
        ki=0.0,
        kd=0.15,
        k_theta=0.35,
        steering_sign=1.0,
    ):
        self.drive_pwm = int(drive_pwm)
        self.steering_pwm_max = int(steering_pwm_max)
        self.steering_deadband = float(steering_deadband)
        self.steering_pulse_ms = int(steering_pulse_ms)
        self.k_theta = float(k_theta)
        self.steering_sign = float(steering_sign)

        self.pid = PIDController(
            kp=kp,
            ki=ki,
            kd=kd,
            output_min=-1.0,
            output_max=1.0,
            integral_min=-0.5,
            integral_max=0.5,
        )

    def reset(self):
        self.pid.reset()

    def update(self, lane_state):
        if lane_state is None or not lane_state.detected:
            return VehicleCommand(
                drive_command="M 0 0",
                steer_command="",
                stop_command="STOP",
                steer_value=0.0,
                drive_pwm=0,
                detected=False,
                safety_override=True,
                reason="lane_not_detected",
            )

        if lane_state.right_margin_px < RIGHT_LINE_MIN_MARGIN_PX:
            steer_value = -0.8
            steer_command = self._make_steer_command(steer_value)

            return VehicleCommand(
                drive_command=f"M {self.drive_pwm} {self.drive_pwm}",
                steer_command=steer_command,
                stop_command="STOP",
                steer_value=steer_value,
                drive_pwm=self.drive_pwm,
                detected=True,
                safety_override=True,
                reason="too_close_to_right_line",
            )

        e_y = float(lane_state.e_y_filtered)
        e_theta = float(lane_state.e_theta_filtered)

        pid_output = self.pid.update(e_y)

        steer_value = pid_output + self.k_theta * e_theta
        steer_value = self._clip(steer_value, -1.0, 1.0)

        drive_command = f"M {self.drive_pwm} {self.drive_pwm}"
        steer_command = self._make_steer_command(steer_value)

        return VehicleCommand(
            drive_command=drive_command,
            steer_command=steer_command,
            stop_command="STOP",
            steer_value=steer_value,
            drive_pwm=self.drive_pwm,
            detected=True,
            safety_override=False,
            reason="normal",
        )

    def _make_steer_command(self, steer_value):
        if abs(steer_value) < self.steering_deadband:
            return ""

        steer_pwm = int(abs(steer_value) * self.steering_pwm_max)

        if steer_pwm < 45:
            steer_pwm = 45

        signed_pwm = steer_pwm if steer_value > 0 else -steer_pwm
        signed_pwm = int(self.steering_sign * signed_pwm)

        return f"ST {signed_pwm} {self.steering_pulse_ms}"

    @staticmethod
    def _clip(value, min_value, max_value):
        if value < min_value:
            return min_value
        if value > max_value:
            return max_value
        return value


class LaneRecoveryController:
    """
    Conservative lane lost recovery controller.

    When the right line is briefly lost, the vehicle moves slowly and steers
    toward the last known steering direction.

    If no previous direction is known, it returns STOP.
    """

    def __init__(
        self,
        recovery_drive_pwm=35,
        recovery_steer_pwm=60,
        recovery_pulse_ms=70,
        steering_sign=1.0,
    ):
        self.recovery_drive_pwm = int(recovery_drive_pwm)
        self.recovery_steer_pwm = int(recovery_steer_pwm)
        self.recovery_pulse_ms = int(recovery_pulse_ms)
        self.steering_sign = float(steering_sign)

    def make_command(self, last_steer_direction):
        if last_steer_direction == 0:
            return VehicleCommand(
                drive_command="M 0 0",
                steer_command="",
                stop_command="STOP",
                steer_value=0.0,
                drive_pwm=0,
                detected=False,
                safety_override=True,
                reason="lane_recovery_no_direction",
            )

        if last_steer_direction > 0:
            steer_value = 0.7
        else:
            steer_value = -0.7

        signed_pwm = self.recovery_steer_pwm if steer_value > 0 else -self.recovery_steer_pwm
        signed_pwm = int(self.steering_sign * signed_pwm)

        return VehicleCommand(
            drive_command=f"M {self.recovery_drive_pwm} {self.recovery_drive_pwm}",
            steer_command=f"ST {signed_pwm} {self.recovery_pulse_ms}",
            stop_command="STOP",
            steer_value=steer_value,
            drive_pwm=self.recovery_drive_pwm,
            detected=True,
            safety_override=True,
            reason="lane_lost_recovery",
        )