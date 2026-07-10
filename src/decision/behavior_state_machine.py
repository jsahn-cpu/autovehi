import time
from dataclasses import dataclass
from enum import Enum


class BehaviorState(Enum):
    IDLE = "IDLE"

    LANE_FOLLOW = "LANE_FOLLOW"
    LANE_RECOVERY = "LANE_RECOVERY"
    LANE_LOST = "LANE_LOST"

    APPROACH_STOP_LINE = "APPROACH_STOP_LINE"
    STOPPED_RED = "STOPPED_RED"

    TOO_CLOSE_TO_RIGHT_LINE = "TOO_CLOSE_TO_RIGHT_LINE"

    OBSTACLE_AVOIDANCE = "OBSTACLE_AVOIDANCE"
    EMERGENCY_STOP = "EMERGENCY_STOP"


@dataclass
class BehaviorInput:
    user_enabled: bool

    lane_detected: bool
    right_margin_px: float

    traffic_light: str = "unknown"

    stop_line_detected: bool = False
    stop_line_confidence: float = 0.0

    obstacle_distance_m: float = None
    obstacle_avoidance_active: bool = False

    emergency_stop: bool = False


@dataclass
class BehaviorOutput:
    state: BehaviorState
    allow_drive: bool
    force_stop: bool
    reason: str


class BehaviorStateMachine:
    """
    Main behavior FSM for AutoVehi.

    Target functions:
        1. Right-line tracking.
        2. Obstacle avoidance.
        3. Red-light stop at stop line.
        4. Green-light start.

    Priority:
        1. Emergency stop
        2. User disabled
        3. Red stop latch
        4. Red light + stop line
        5. Obstacle avoidance
        6. Red light approach stop line
        7. Lane recovery / lane lost
        8. Right line safety
        9. Lane follow
    """

    def __init__(
        self,
        min_right_margin_px=140,
        lane_lost_recovery_sec=0.8,
        stop_line_min_confidence=0.35,
    ):
        self.min_right_margin_px = float(min_right_margin_px)
        self.lane_lost_recovery_sec = float(lane_lost_recovery_sec)
        self.stop_line_min_confidence = float(stop_line_min_confidence)

        self.state = BehaviorState.IDLE
        self.lane_lost_start_time = None

        # Once red + stop line is detected, keep stopped until green.
        self.red_stop_latched = False

    def reset(self):
        self.state = BehaviorState.IDLE
        self.lane_lost_start_time = None
        self.red_stop_latched = False

    def update(self, behavior_input):
        now = time.time()

        traffic_light = str(behavior_input.traffic_light).lower().strip()

        stop_line_valid = (
            bool(behavior_input.stop_line_detected)
            and float(behavior_input.stop_line_confidence) >= self.stop_line_min_confidence
        )

        if behavior_input.emergency_stop:
            return self._set(
                BehaviorState.EMERGENCY_STOP,
                allow_drive=False,
                force_stop=True,
                reason="emergency_stop",
            )

        if not behavior_input.user_enabled:
            self.lane_lost_start_time = None
            self.red_stop_latched = False

            return self._set(
                BehaviorState.IDLE,
                allow_drive=False,
                force_stop=True,
                reason="user_disabled",
            )

        # Green releases the red stop latch.
        if traffic_light == "green":
            self.red_stop_latched = False

        # If the vehicle already stopped at red, keep stopping until green.
        if self.red_stop_latched:
            if traffic_light == "green":
                self.red_stop_latched = False
            else:
                return self._set(
                    BehaviorState.STOPPED_RED,
                    allow_drive=False,
                    force_stop=True,
                    reason="red_stop_latched_waiting_green",
                )

        # Red light + stop line reached.
        if traffic_light == "red" and stop_line_valid:
            self.red_stop_latched = True

            return self._set(
                BehaviorState.STOPPED_RED,
                allow_drive=False,
                force_stop=True,
                reason="red_light_stop_line_detected",
            )

        # Obstacle avoidance.
        if behavior_input.obstacle_avoidance_active:
            return self._set(
                BehaviorState.OBSTACLE_AVOIDANCE,
                allow_drive=True,
                force_stop=False,
                reason="obstacle_avoidance_active",
            )

        # Red light visible, but stop line is not reached yet.
        # Keep moving slowly toward the stop line.
        if traffic_light == "red" and not stop_line_valid:
            return self._set(
                BehaviorState.APPROACH_STOP_LINE,
                allow_drive=True,
                force_stop=False,
                reason="red_light_approach_stop_line",
            )

        # Normal lane logic.
        if not behavior_input.lane_detected:
            if self.lane_lost_start_time is None:
                self.lane_lost_start_time = now

            lost_duration = now - self.lane_lost_start_time

            if lost_duration <= self.lane_lost_recovery_sec:
                return self._set(
                    BehaviorState.LANE_RECOVERY,
                    allow_drive=True,
                    force_stop=False,
                    reason="lane_lost_recovery",
                )

            return self._set(
                BehaviorState.LANE_LOST,
                allow_drive=False,
                force_stop=True,
                reason="lane_lost_stop",
            )

        self.lane_lost_start_time = None

        if behavior_input.right_margin_px < self.min_right_margin_px:
            return self._set(
                BehaviorState.TOO_CLOSE_TO_RIGHT_LINE,
                allow_drive=True,
                force_stop=False,
                reason="too_close_to_right_line_controller_safety",
            )

        return self._set(
            BehaviorState.LANE_FOLLOW,
            allow_drive=True,
            force_stop=False,
            reason="lane_follow",
        )

    def _set(self, state, allow_drive, force_stop, reason):
        self.state = state

        return BehaviorOutput(
            state=self.state,
            allow_drive=bool(allow_drive),
            force_stop=bool(force_stop),
            reason=str(reason),
        )