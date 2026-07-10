import math
import time

from config.vehicle_params import (
    WHEELBASE_M,
    MAX_STEERING_ANGLE_RAD,
    MAX_SPEED_MPS_AT_PWM_255,
    MIN_EFFECTIVE_PWM,
    STEERING_RESPONSE_RATE,
    SPEED_RESPONSE_RATE,
    MAX_ABS_SPEED_MPS,
    MAX_ABS_YAW_RATE_RADPS,
)

from src.estimation.vehicle_state import VehicleState


class CommandOdometry:
    """
    Command-based odometry for Ackermann vehicle.

    This is not true wheel odometry.
    It estimates vehicle pose using:
        - drive PWM command
        - steering command estimate
        - bicycle model

    It is useful as an initial odom -> base_link estimate.

    State:
        x, y, theta, speed, steering_angle

    Bicycle model:
        x_dot     = v * cos(theta)
        y_dot     = v * sin(theta)
        theta_dot = v / L * tan(delta)
    """

    def __init__(self):
        self.state = VehicleState(timestamp=time.time())
        self.last_time = None

    def reset(self):
        self.state = VehicleState(timestamp=time.time())
        self.last_time = None

    def update_from_command(self, command, driving_enabled=True, dt=None):
        """
        command:
            VehicleCommand from RightLinePIDController

        driving_enabled:
            If False, target speed is zero.

        dt:
            Optional fixed dt. If None, measured wall time is used.
        """

        now = time.time()

        if dt is None:
            if self.last_time is None:
                dt = 0.0
            else:
                dt = now - self.last_time

        self.last_time = now

        if dt < 1e-6:
            dt = 1e-6

        if dt > 0.2:
            # Avoid big jumps after pauses.
            dt = 0.2

        target_speed = self._estimate_target_speed(command, driving_enabled)
        target_delta = self._estimate_target_steering(command, driving_enabled)

        self.state.speed_mps = self._first_order_update(
            current=self.state.speed_mps,
            target=target_speed,
            rate=SPEED_RESPONSE_RATE,
            dt=dt,
        )

        self.state.steering_angle_rad = self._first_order_update(
            current=self.state.steering_angle_rad,
            target=target_delta,
            rate=STEERING_RESPONSE_RATE,
            dt=dt,
        )

        v = self._clip(
            self.state.speed_mps,
            -MAX_ABS_SPEED_MPS,
            MAX_ABS_SPEED_MPS,
        )

        delta = self._clip(
            self.state.steering_angle_rad,
            -MAX_STEERING_ANGLE_RAD,
            MAX_STEERING_ANGLE_RAD,
        )

        yaw_rate = 0.0

        if abs(WHEELBASE_M) > 1e-6:
            yaw_rate = v / WHEELBASE_M * math.tan(delta)

        yaw_rate = self._clip(
            yaw_rate,
            -MAX_ABS_YAW_RATE_RADPS,
            MAX_ABS_YAW_RATE_RADPS,
        )

        theta = self.state.theta_rad

        self.state.x_m += v * math.cos(theta) * dt
        self.state.y_m += v * math.sin(theta) * dt
        self.state.theta_rad += yaw_rate * dt
        self.state.theta_rad = self._wrap_to_pi(self.state.theta_rad)

        self.state.yaw_rate_radps = yaw_rate
        self.state.timestamp = now

        return self.state

    def update_stop(self, dt=None):
        """
        Decay speed to zero when stopped.
        """

        dummy_command = _DummyCommand()
        return self.update_from_command(
            command=dummy_command,
            driving_enabled=False,
            dt=dt,
        )

    def get_state(self):
        return self.state

    def _estimate_target_speed(self, command, driving_enabled):
        if not driving_enabled:
            return 0.0

        if command is None:
            return 0.0

        drive_pwm = getattr(command, "drive_pwm", 0)

        if abs(drive_pwm) < MIN_EFFECTIVE_PWM:
            return 0.0

        speed = float(drive_pwm) / 255.0 * MAX_SPEED_MPS_AT_PWM_255

        return self._clip(
            speed,
            -MAX_ABS_SPEED_MPS,
            MAX_ABS_SPEED_MPS,
        )

    def _estimate_target_steering(self, command, driving_enabled):
        if not driving_enabled:
            return 0.0

        if command is None:
            return 0.0

        steer_value = getattr(command, "steer_value", 0.0)

        steer_value = self._clip(float(steer_value), -1.0, 1.0)

        return steer_value * MAX_STEERING_ANGLE_RAD

    @staticmethod
    def _first_order_update(current, target, rate, dt):
        alpha = 1.0 - math.exp(-rate * dt)
        return current + alpha * (target - current)

    @staticmethod
    def _clip(value, min_value, max_value):
        if value < min_value:
            return min_value
        if value > max_value:
            return max_value
        return value

    @staticmethod
    def _wrap_to_pi(angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi

        while angle < -math.pi:
            angle += 2.0 * math.pi

        return angle


class _DummyCommand:
    drive_pwm = 0
    steer_value = 0.0