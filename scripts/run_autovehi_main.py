import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.sensor_params import CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT
from config.config import (
    ARDUINO_PORT,
    ARDUINO_BAUDRATE,
    LIDAR_PORT,
    LIDAR_BAUDRATE,
)

from src.measurement.arduino_serial import ArduinoSerial
from src.measurement.lidar_sensor import RPLidarSensor

from src.decision.main_algorithm import (
    AutoVehiAlgorithm,
    AutoVehiAlgorithmInput,
)


def safe_stop(arduino, arduino_connected):
    if not arduino_connected:
        return

    try:
        arduino.stop()
        print("STOP sent.")
    except Exception as exc:
        print("STOP failed:", exc)


def send_vehicle_command(arduino, command):
    responses = []

    if not command.detected:
        responses += arduino.stop() or []
        return responses

    if command.drive_command:
        responses += arduino.send_line(command.drive_command) or []

    if command.steer_command:
        responses += arduino.send_line(command.steer_command) or []

    return responses


def draw_status(
    frame,
    output,
    fps,
    driving_enabled,
    arduino_connected,
    lidar_connected,
):
    display = frame.copy()

    lane_state = output.lane_state
    traffic_result = output.traffic_result
    stop_line_result = output.stop_line_result
    obstacle_result = output.obstacle_result
    distance_state = output.distance_state
    avoidance_output = output.avoidance_output
    command = output.command
    behavior_output = output.behavior_output
    vehicle_state = output.vehicle_state

    if driving_enabled:
        drive_status = "DRIVING: ON"
        drive_color = (0, 255, 0)
    else:
        drive_status = "DRIVING: OFF"
        drive_color = (0, 0, 255)

    cv2.putText(
        display,
        drive_status,
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        drive_color,
        2,
    )

    arduino_status = "ARDUINO: CONNECTED" if arduino_connected else "ARDUINO: NOT CONNECTED"
    arduino_color = (0, 255, 0) if arduino_connected else (0, 0, 255)

    cv2.putText(
        display,
        arduino_status,
        (20, 155),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        arduino_color,
        2,
    )

    lidar_status = "LIDAR: CONNECTED" if lidar_connected else "LIDAR: NOT CONNECTED"
    lidar_color = (0, 255, 0) if lidar_connected else (0, 0, 255)

    cv2.putText(
        display,
        lidar_status,
        (20, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        lidar_color,
        2,
    )

    cv2.putText(
        display,
        f"lane_detected={lane_state.detected}",
        (20, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        display,
        f"raw_e_y={lane_state.e_y_raw:+.3f}",
        (20, 230),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        display,
        f"filtered_e_y={lane_state.e_y_filtered:+.3f}",
        (20, 255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 255),
        2,
    )

    cv2.putText(
        display,
        f"filtered_e_theta={lane_state.e_theta_filtered:+.3f}",
        (20, 280),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 255),
        2,
    )

    cv2.putText(
        display,
        f"right_margin={lane_state.right_margin_px:.1f}px",
        (20, 305),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 255, 255),
        2,
    )

    traffic_color = (200, 200, 200)

    if traffic_result.state == "red":
        traffic_color = (0, 0, 255)
    elif traffic_result.state == "green":
        traffic_color = (0, 255, 0)

    cv2.putText(
        display,
        f"traffic={traffic_result.state}, conf={traffic_result.confidence:.2f}",
        (20, 330),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        traffic_color,
        2,
    )

    stop_line_color = (255, 0, 255) if stop_line_result.detected else (200, 200, 200)

    cv2.putText(
        display,
        f"stop_line={stop_line_result.detected}, conf={stop_line_result.confidence:.2f}",
        (20, 355),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        stop_line_color,
        2,
    )

    if obstacle_result.detected:
        obstacle_text = (
            f"obstacle_raw={obstacle_result.front_distance_m:.2f}m, "
            f"filtered={distance_state.filtered_distance_m:.2f}m"
        )
        obstacle_color = (0, 165, 255)
    else:
        obstacle_text = "obstacle=none"
        obstacle_color = (200, 200, 200)

    cv2.putText(
        display,
        obstacle_text,
        (20, 380),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        obstacle_color,
        2,
    )

    avoidance_color = (0, 165, 255) if avoidance_output.active else (200, 200, 200)

    cv2.putText(
        display,
        f"avoidance={avoidance_output.state.value}, active={avoidance_output.active}",
        (20, 405),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        avoidance_color,
        2,
    )

    cv2.putText(
        display,
        f"avoid_reason={avoidance_output.reason}",
        (20, 430),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        avoidance_color,
        2,
    )

    cv2.putText(
        display,
        f"steer_value={command.steer_value:+.3f}",
        (20, 455),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
    )

    steer_text = command.steer_command if command.steer_command else "NO STEER PULSE"

    cv2.putText(
        display,
        f"drive={command.drive_command}",
        (20, 480),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        display,
        f"steer={steer_text}",
        (20, 505),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
    )

    behavior_color = (0, 165, 255) if behavior_output.force_stop else (180, 255, 180)

    cv2.putText(
        display,
        f"behavior={behavior_output.state.value}",
        (20, 530),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        behavior_color,
        2,
    )

    cv2.putText(
        display,
        f"decision={behavior_output.reason}",
        (20, 555),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        behavior_color,
        2,
    )

    cv2.putText(
        display,
        f"allow={behavior_output.allow_drive}, stop={behavior_output.force_stop}",
        (20, 580),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        behavior_color,
        2,
    )

    cv2.putText(
        display,
        f"odom x={vehicle_state.x_m:.2f}, y={vehicle_state.y_m:.2f}, th={vehicle_state.theta_rad:.2f}",
        (20, 605),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        display,
        f"v={vehicle_state.speed_mps:.2f}m/s, delta={vehicle_state.steering_angle_rad:.2f}rad",
        (20, 630),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        display,
        f"FPS={fps:.1f}",
        (20, 655),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        display,
        "space: drive on/off | x: STOP | c: SC | m: mask | s: stop mask | r: reset | q: quit",
        (20, display.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (220, 220, 220),
        2,
    )

    return display


def main():
    print("AutoVehi main started.")
    print("Camera index:", CAMERA_INDEX)
    print("Arduino port:", ARDUINO_PORT)
    print("Arduino baudrate:", ARDUINO_BAUDRATE)
    print("LiDAR port:", LIDAR_PORT)
    print("LiDAR baudrate:", LIDAR_BAUDRATE)
    print("")
    print("Controls:")
    print("space: driving ON/OFF")
    print("x: STOP")
    print("c: SC")
    print("m: show/hide lane mask")
    print("s: show/hide stop line mask")
    print("r: reset algorithm")
    print("q: quit")
    print("")
    print("WARNING: driving is OFF at startup.")

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Camera open failed.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    arduino = ArduinoSerial(
        port=ARDUINO_PORT,
        baudrate=ARDUINO_BAUDRATE,
    )

    arduino_connected = False

    try:
        arduino.connect()
        arduino_connected = True
        print("Arduino connected.")
        safe_stop(arduino, arduino_connected)
    except Exception as exc:
        print("Arduino connection failed:", exc)
        print("Driving will not be available until Arduino is connected.")

    lidar = RPLidarSensor(
        port=LIDAR_PORT,
        baudrate=LIDAR_BAUDRATE,
    )

    lidar_connected = False

    try:
        lidar.connect()
        lidar_connected = True
        print("LiDAR connected.")
    except Exception as exc:
        print("LiDAR connection failed:", exc)
        print("Obstacle stop/avoidance will be disabled until LiDAR is connected.")

    algorithm = AutoVehiAlgorithm()

    driving_enabled = False
    show_lane_mask = False
    show_stop_line_mask = False

    window_name = "AutoVehi Main"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    prev_time = time.time()
    last_send_time = 0.0
    last_force_stop_time = 0.0
    last_print_time = 0.0

    send_interval = 0.12
    force_stop_interval = 0.25

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                print("Frame read failed.")
                driving_enabled = False
                safe_stop(arduino, arduino_connected)
                break

            if lidar_connected:
                scan_points = lidar.read_scan_points()
            else:
                scan_points = []

            algorithm_input = AutoVehiAlgorithmInput(
                frame=frame,
                scan_points=scan_points,
                driving_enabled=driving_enabled,
                emergency_stop=False,
            )

            output = algorithm.step(algorithm_input)

            now = time.time()
            dt = now - prev_time
            prev_time = now
            fps = 1.0 / dt if dt > 0 else 0.0

            if arduino_connected:
                if output.behavior_output.force_stop:
                    if now - last_force_stop_time >= force_stop_interval:
                        last_force_stop_time = now
                        safe_stop(arduino, arduino_connected)

                elif output.behavior_output.allow_drive:
                    if now - last_send_time >= send_interval:
                        last_send_time = now

                        try:
                            responses = send_vehicle_command(
                                arduino,
                                output.command,
                            )

                            for line in responses:
                                print("Arduino:", line)

                        except Exception as exc:
                            print("Arduino send failed:", exc)
                            driving_enabled = False
                            safe_stop(arduino, arduino_connected)

            display = draw_status(
                frame=output.debug_frame,
                output=output,
                fps=fps,
                driving_enabled=driving_enabled,
                arduino_connected=arduino_connected,
                lidar_connected=lidar_connected,
            )

            cv2.imshow(window_name, display)

            if show_lane_mask:
                cv2.imshow("Lane Mask", output.lane_measurement.mask)
            else:
                try:
                    cv2.destroyWindow("Lane Mask")
                except cv2.error:
                    pass

            if show_stop_line_mask:
                cv2.imshow("Stop Line Mask", output.stop_line_result.mask)
            else:
                try:
                    cv2.destroyWindow("Stop Line Mask")
                except cv2.error:
                    pass

            if now - last_print_time > 0.5:
                last_print_time = now

                print(
                    "driving=",
                    driving_enabled,
                    "behavior=",
                    output.behavior_output.state.value,
                    "allow=",
                    output.behavior_output.allow_drive,
                    "force_stop=",
                    output.behavior_output.force_stop,
                    "lane=",
                    output.lane_state.detected,
                    "traffic=",
                    output.traffic_result.state,
                    "stop_line=",
                    output.stop_line_result.detected,
                    "stop_conf=",
                    f"{output.stop_line_result.confidence:.2f}",
                    "obstacle=",
                    output.obstacle_result.detected,
                    "obs_filtered=",
                    f"{output.distance_state.filtered_distance_m:.2f}",
                    "avoidance=",
                    output.avoidance_output.state.value,
                    "avoid_active=",
                    output.avoidance_output.active,
                    "odom=(",
                    f"{output.vehicle_state.x_m:.2f},",
                    f"{output.vehicle_state.y_m:.2f},",
                    f"{output.vehicle_state.theta_rad:.2f}",
                    ")",
                    "steer=",
                    f"{output.command.steer_value:+.3f}",
                    "cmd=",
                    output.command.drive_command,
                    output.command.steer_command,
                    "decision=",
                    output.behavior_output.reason,
                    "controller=",
                    output.command.reason,
                )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                driving_enabled = False
                safe_stop(arduino, arduino_connected)
                break

            elif key == ord(" "):
                if not arduino_connected:
                    print("Arduino is not connected. Driving cannot be enabled.")
                    driving_enabled = False
                    continue

                driving_enabled = not driving_enabled
                print("driving_enabled:", driving_enabled)

                if not driving_enabled:
                    safe_stop(arduino, arduino_connected)

            elif key == ord("x"):
                driving_enabled = False
                safe_stop(arduino, arduino_connected)

            elif key == ord("c"):
                if arduino_connected:
                    try:
                        responses = arduino.steering_center_estimate_reset()
                        print("SC sent.")
                        for line in responses or []:
                            print("Arduino:", line)
                    except Exception as exc:
                        print("SC failed:", exc)
                else:
                    print("Arduino is not connected.")

            elif key == ord("m"):
                show_lane_mask = not show_lane_mask
                print("show_lane_mask:", show_lane_mask)

            elif key == ord("s"):
                show_stop_line_mask = not show_stop_line_mask
                print("show_stop_line_mask:", show_stop_line_mask)

            elif key == ord("r"):
                algorithm.reset()
                print("Algorithm reset.")

    finally:
        driving_enabled = False

        if arduino_connected:
            safe_stop(arduino, arduino_connected)
            arduino.close()

        if lidar_connected:
            lidar.close()

        cap.release()
        cv2.destroyAllWindows()
        print("AutoVehi main stopped.")


if __name__ == "__main__":
    main()