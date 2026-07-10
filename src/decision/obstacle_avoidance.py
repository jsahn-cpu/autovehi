import time
from dataclasses import dataclass
from enum import Enum


class AvoidanceState(Enum):
    INACTIVE = "INACTIVE"
    STOPPING = "STOPPING"
    AVOID_LEFT = "AVOID_LEFT"
    RETURN_TO_LANE = "RETURN_TO_LANE"


@dataclass
class AvoidanceOutput:
    active: bool
    state: AvoidanceState
    command: object
    reason: str


class SimpleObstacleAvoidance:
    """
    Simple left-side obstacle avoidance for right-lane driving.

    Situation:
        - Vehicle drives in the right lane.
        - Right boundary is a solid line.
        - Left boundary is dashed.
        - Vehicle should avoid obstacles by moving left, not right.

    Strategy:
        1. If front obstacle is close, stop briefly.
        2. Move left slowly with a fixed steering pulse.
        3. Return control to normal lane following when the right line is detected again.
    """

    def __init__(
        self,
        stop_duration_sec=0.5,
        avoid_duration_sec=1.2,
        return_duration_sec=0.8,
        obstacle_trigger_distance_m=0.60,
        obstacle_clear_distance_m=0.90,
        avoid_drive_pwm=40,
        return_drive_pwm=35,
        steer_pwm=70,
        pulse_ms=80,
        steering_sign=1.0,
    ):
        self.stop_duration_sec = float(stop_duration_sec)
        self.avoid_duration_sec = float(avoid_duration_sec)
        self.return_duration_sec = float(return_duration_sec)

        self.obstacle_trigger_distance_m = float(obstacle_trigger_distance_m)
        self.obstacle_clear_distance_m = float(obstacle_clear_distance_m)

        self.avoid_drive_pwm = int(avoid_drive_pwm)
        self.return_drive_pwm = int(return_drive_pwm)
        self.steer_pwm = int(steer_pwm)
        self.pulse_ms = int(pulse_ms)
        self.steering_sign = float(steering_sign)

        self.state = AvoidanceState.INACTIVE
        self.state_start_time = time.time()

    def reset(self):
        self.state = AvoidanceState.INACTIVE
        self.state_start_time = time.time()

    def update(self, obstacle_distance_m, lane_detected):
        now = time.time()

        obstacle_close = self._is_obstacle_close(obstacle_distance_m)
        obstacle_clear = self._is_obstacle_clear(obstacle_distance_m)

        if self.state == AvoidanceState.INACTIVE:
            if obstacle_close:
                self._set_state(AvoidanceState.STOPPING)
                return self._make_stop_output("obstacle_detected_stop_first")

            return AvoidanceOutput(
                active=False,
                state=self.state,
                command=None,
                reason="inactive",
            )

        if self.state == AvoidanceState.STOPPING:
            elapsed = now - self.state_start_time

            if elapsed < self.stop_duration_sec:
                return self._make_stop_output("stopping_before_avoidance")

            self._set_state(AvoidanceState.AVOID_LEFT)
            return self._make_avoid_left_output("start_avoid_left")

        if self.state == AvoidanceState.AVOID_LEFT:
            elapsed = now - self.state_start_time

            if elapsed < self.avoid_duration_sec:
                return self._make_avoid_left_output("avoid_left")

            self._set_state(AvoidanceState.RETURN_TO_LANE)
            return self._make_return_output("start_return_to_lane")

        if self.state == AvoidanceState.RETURN_TO_LANE:
            elapsed = now - self.state_start_time

            if lane_detected and obstacle_clear:
                self._set_state(AvoidanceState.INACTIVE)
                return AvoidanceOutput(
                    active=False,
                    state=self.state,
                    command=None,
                    reason="lane_reacquired_obstacle_clear",
                )

            if elapsed < self.return_duration_sec:
                return self._make_return_output("return_to_lane")

            self._set_state(AvoidanceState.INACTIVE)
            return AvoidanceOutput(
                active=False,
                state=self.state,
                command=None,
                reason="return_timeout_normal_control",
            )

        self._set_state(AvoidanceState.INACTIVE)

        return AvoidanceOutput(
            active=False,
            state=self.state,
            command=None,
            reason="fallback_inactive",
        )

    def _is_obstacle_close(self, obstacle_distance_m):
        if obstacle_distance_m is None:
            return False

        try:
            distance = float(obstacle_distance_m)
        except (TypeError, ValueError):
            return False

        if distance <= 0.0:
            return False

        return distance < self.obstacle_trigger_distance_m

    def _is_obstacle_clear(self, obstacle_distance_m):
        if obstacle_distance_m is None:
            return True

        try:
            distance = float(obstacle_distance_m)
        except (TypeError, ValueError):
            return True

        if distance <= 0.0:
            return True

        return distance > self.obstacle_clear_distance_m

    def _set_state(self, state):
        self.state = state
        self.state_start_time = time.time()

    def _make_stop_output(self, reason):
        command = _AvoidanceCommand(
            drive_command="M 0 0",
            steer_command="",
            stop_command="STOP",
            steer_value=0.0,
            drive_pwm=0,
            detected=True,
            safety_override=True,
            reason=reason,
        )

        return AvoidanceOutput(
            active=True,
            state=self.state,
            command=command,
            reason=reason,
        )

    def _make_avoid_left_output(self, reason):
        signed_pwm = -self.steer_pwm
        signed_pwm = int(self.steering_sign * signed_pwm)

        command = _AvoidanceCommand(
            drive_command=f"M {self.avoid_drive_pwm} {self.avoid_drive_pwm}",
            steer_command=f"ST {signed_pwm} {self.pulse_ms}",
            stop_command="STOP",
            steer_value=-0.8,
            drive_pwm=self.avoid_drive_pwm,
            detected=True,
            safety_override=True,
            reason=reason,
        )

        return AvoidanceOutput(
            active=True,
            state=self.state,
            command=command,
            reason=reason,
        )

    def _make_return_output(self, reason):
        # Return gently to the right so the vehicle can reacquire the right solid line.
        signed_pwm = self.steer_pwm
        signed_pwm = int(self.steering_sign * signed_pwm)

        command = _AvoidanceCommand(
            drive_command=f"M {self.return_drive_pwm} {self.return_drive_pwm}",
            steer_command=f"ST {signed_pwm} {self.pulse_ms}",
            stop_command="STOP",
            steer_value=0.6,
            drive_pwm=self.return_drive_pwm,
            detected=True,
            safety_override=True,
            reason=reason,
        )

        return AvoidanceOutput(
            active=True,
            state=self.state,
            command=command,
            reason=reason,
        )


@dataclass
class _AvoidanceCommand:
    drive_command: str
    steer_command: str
    stop_command: str
    steer_value: float
    drive_pwm: int
    detected: bool
    safety_override: bool
    reason: str