from dataclasses import dataclass

from src.perception.lane_detector import RightSolidLineDetector
from src.perception.traffic_light_detector import TrafficLightDetector
from src.perception.stop_line_detector import StopLineDetector
from src.perception.obstacle_detector import LidarFrontObstacleDetector

from src.estimation.sensor_fusion import LaneStateEstimator
from src.estimation.distance_filter import DistanceEstimator
from src.estimation.traffic_light_filter import TrafficLightStateEstimator

from src.control.vehicle_controller import (
    VehicleCommand,
    RightLinePIDController,
    LaneRecoveryController,
)

from src.decision.behavior_state_machine import (
    BehaviorState,
    BehaviorStateMachine,
    BehaviorInput,
)

from src.decision.obstacle_avoidance import (
    SimpleObstacleAvoidance,
    AvoidanceOutput,
    AvoidanceState,
)

from src.localization.odometry import CommandOdometry


# ============================================================
# Feature switches
# ============================================================
# First driving test recommendation:
#   ENABLE_TRAFFIC_LIGHT = False
#   ENABLE_STOP_LINE = False
#   ENABLE_OBSTACLE_AVOIDANCE = False
#
# Final target:
#   ENABLE_TRAFFIC_LIGHT = True
#   ENABLE_STOP_LINE = True
#   ENABLE_OBSTACLE_AVOIDANCE = False  # set True only when LiDAR/ultrasonic is mounted
# ============================================================

ENABLE_TRAFFIC_LIGHT = False
ENABLE_STOP_LINE = False
ENABLE_OBSTACLE_DETECTION = False
ENABLE_OBSTACLE_AVOIDANCE = False
ENABLE_LANE_RECOVERY = True
ENABLE_ODOMETRY = True

# If red light is detected but stop line is not reached yet,
# use slower approach speed.
ENABLE_APPROACH_STOP_LINE_SLOWDOWN = True


@dataclass
class AutoVehiAlgorithmInput:
    frame: object
    scan_points: list
    driving_enabled: bool
    emergency_stop: bool = False


@dataclass
class AutoVehiAlgorithmOutput:
    lane_measurement: object
    lane_state: object

    traffic_raw_result: object
    traffic_result: object

    stop_line_result: object

    obstacle_result: object
    distance_state: object

    avoidance_output: object

    command: object
    behavior_output: object

    vehicle_state: object

    debug_frame: object


class AutoVehiAlgorithm:
    """
    Main standalone autonomous driving algorithm for AutoVehi.

    Current useful modes:
        1. Lane tracking only
        2. Lane tracking + traffic light
        3. Lane tracking + traffic light + stop line
        4. Lane tracking + obstacle avoidance, only when sensors are mounted
    """

    def __init__(self):
        self.lane_detector = RightSolidLineDetector()
        self.traffic_detector = TrafficLightDetector()
        self.stop_line_detector = StopLineDetector()
        self.obstacle_detector = LidarFrontObstacleDetector()

        self.lane_estimator = LaneStateEstimator()
        self.distance_estimator = DistanceEstimator()
        self.traffic_estimator = TrafficLightStateEstimator()

        self.controller = RightLinePIDController(
            drive_pwm=35,
            steering_pwm_max=65,
            steering_pulse_ms=60,
            kp=0.6,
            ki=0.0,
            kd=0.10,
            k_theta=0.25,
            steering_sign=1.0,
        )

        self.recovery_controller = LaneRecoveryController(
            recovery_drive_pwm=30,
            recovery_steer_pwm=55,
            recovery_pulse_ms=70,
            steering_sign=1.0,
        )

        self.obstacle_avoidance = SimpleObstacleAvoidance(
            stop_duration_sec=0.5,
            avoid_duration_sec=1.2,
            return_duration_sec=0.8,
            obstacle_trigger_distance_m=0.60,
            obstacle_clear_distance_m=0.90,
            avoid_drive_pwm=35,
            return_drive_pwm=30,
            steer_pwm=60,
            pulse_ms=80,
            steering_sign=1.0,
        )

        self.behavior = BehaviorStateMachine()
        self.odometry = CommandOdometry()

        self.last_steer_direction = 0

    def reset(self):
        self.lane_estimator.reset()
        self.distance_estimator.reset()
        self.traffic_estimator.reset()
        self.controller.reset()
        self.behavior.reset()
        self.odometry.reset()
        self.obstacle_avoidance.reset()
        self.last_steer_direction = 0

    def step(self, algorithm_input):
        frame = algorithm_input.frame
        scan_points = algorithm_input.scan_points
        driving_enabled = bool(algorithm_input.driving_enabled)
        emergency_stop = bool(algorithm_input.emergency_stop)

        # ------------------------------------------------------------
        # Lane detection
        # ------------------------------------------------------------
        lane_measurement = self.lane_detector.detect(frame)
        lane_state = self.lane_estimator.update(lane_measurement)

        normal_command = self.controller.update(lane_state)

        if lane_state.detected:
            if normal_command.steer_value > 0.05:
                self.last_steer_direction = 1
            elif normal_command.steer_value < -0.05:
                self.last_steer_direction = -1

        # ------------------------------------------------------------
        # Traffic light detection
        # ------------------------------------------------------------
        traffic_raw_result = self.traffic_detector.detect(frame)

        if ENABLE_TRAFFIC_LIGHT:
            traffic_result = self.traffic_estimator.update(traffic_raw_result)
            traffic_state_for_behavior = traffic_result.state
        else:
            traffic_result = self.traffic_estimator.update(None)
            traffic_state_for_behavior = "unknown"

        # ------------------------------------------------------------
        # Stop line detection
        # ------------------------------------------------------------
        stop_line_result = self.stop_line_detector.detect(frame)

        if ENABLE_STOP_LINE:
            stop_line_detected_for_behavior = stop_line_result.detected
            stop_line_confidence_for_behavior = stop_line_result.confidence
        else:
            stop_line_detected_for_behavior = False
            stop_line_confidence_for_behavior = 0.0

        # ------------------------------------------------------------
        # Obstacle detection
        # ------------------------------------------------------------
        if ENABLE_OBSTACLE_DETECTION:
            obstacle_result = self.obstacle_detector.detect_from_scan_points(
                scan_points
            )
            distance_state = self.distance_estimator.update(
                raw_distance_m=obstacle_result.front_distance_m,
                detected=obstacle_result.detected,
                confidence=obstacle_result.confidence,
            )
        else:
            obstacle_result = self.obstacle_detector.detect_from_scan_points([])
            distance_state = self.distance_estimator.update(
                raw_distance_m=None,
                detected=False,
                confidence=0.0,
            )

        if ENABLE_OBSTACLE_DETECTION and distance_state.detected:
            obstacle_distance_m = distance_state.filtered_distance_m
        else:
            obstacle_distance_m = None

        # ------------------------------------------------------------
        # Obstacle avoidance
        # ------------------------------------------------------------
        if (
            ENABLE_OBSTACLE_AVOIDANCE
            and ENABLE_OBSTACLE_DETECTION
            and driving_enabled
            and not emergency_stop
        ):
            avoidance_output = self.obstacle_avoidance.update(
                obstacle_distance_m=obstacle_distance_m,
                lane_detected=lane_state.detected,
            )
        else:
            self.obstacle_avoidance.reset()
            avoidance_output = self._make_inactive_avoidance_output()

        # ------------------------------------------------------------
        # Behavior decision
        # ------------------------------------------------------------
        behavior_input = BehaviorInput(
            user_enabled=driving_enabled,
            lane_detected=lane_state.detected,
            right_margin_px=lane_state.right_margin_px,
            traffic_light=traffic_state_for_behavior,
            stop_line_detected=stop_line_detected_for_behavior,
            stop_line_confidence=stop_line_confidence_for_behavior,
            obstacle_distance_m=obstacle_distance_m,
            obstacle_avoidance_active=avoidance_output.active,
            emergency_stop=emergency_stop,
        )

        behavior_output = self.behavior.update(behavior_input)

        # ------------------------------------------------------------
        # Command selection
        # ------------------------------------------------------------
        if (
            ENABLE_LANE_RECOVERY
            and behavior_output.state == BehaviorState.LANE_RECOVERY
        ):
            command = self.recovery_controller.make_command(
                self.last_steer_direction
            )

        elif (
            ENABLE_APPROACH_STOP_LINE_SLOWDOWN
            and behavior_output.state == BehaviorState.APPROACH_STOP_LINE
        ):
            command = self._make_approach_stop_line_command(normal_command)

        elif avoidance_output.active and avoidance_output.command is not None:
            command = avoidance_output.command

        else:
            command = normal_command

        # ------------------------------------------------------------
        # Odometry
        # ------------------------------------------------------------
        if ENABLE_ODOMETRY:
            if behavior_output.allow_drive and driving_enabled:
                vehicle_state = self.odometry.update_from_command(
                    command=command,
                    driving_enabled=True,
                )
            else:
                vehicle_state = self.odometry.update_stop()
        else:
            vehicle_state = self.odometry.get_state()

        # ------------------------------------------------------------
        # Debug drawing
        # ------------------------------------------------------------
        debug_frame = lane_measurement.debug_image

        if ENABLE_TRAFFIC_LIGHT:
            debug_frame = self.traffic_detector.draw_debug(
                debug_frame,
                traffic_raw_result,
            )

        if ENABLE_STOP_LINE:
            debug_frame = self.stop_line_detector.draw_debug(
                debug_frame,
                stop_line_result,
            )

        return AutoVehiAlgorithmOutput(
            lane_measurement=lane_measurement,
            lane_state=lane_state,
            traffic_raw_result=traffic_raw_result,
            traffic_result=traffic_result,
            stop_line_result=stop_line_result,
            obstacle_result=obstacle_result,
            distance_state=distance_state,
            avoidance_output=avoidance_output,
            command=command,
            behavior_output=behavior_output,
            vehicle_state=vehicle_state,
            debug_frame=debug_frame,
        )

    def _make_approach_stop_line_command(self, normal_command):
        """
        Red light is visible but stop line is not reached yet.
        Use normal steering, but reduce drive PWM.
        """

        if normal_command is None or not normal_command.detected:
            return VehicleCommand(
                drive_command="M 0 0",
                steer_command="",
                stop_command="STOP",
                steer_value=0.0,
                drive_pwm=0,
                detected=False,
                safety_override=True,
                reason="approach_stop_line_no_lane",
            )

        approach_pwm = 30

        return VehicleCommand(
            drive_command=f"M {approach_pwm} {approach_pwm}",
            steer_command=normal_command.steer_command,
            stop_command="STOP",
            steer_value=normal_command.steer_value,
            drive_pwm=approach_pwm,
            detected=True,
            safety_override=True,
            reason="approach_stop_line_slow",
        )

    def _make_inactive_avoidance_output(self):
        return AvoidanceOutput(
            active=False,
            state=AvoidanceState.INACTIVE,
            command=None,
            reason="disabled_or_inactive",
        )