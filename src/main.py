import sys
import math
import time
import serial
import pygame

import cv2
import numpy as np
import serial.tools.list_ports
from rplidar import RPLidar

from config import (
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    LIDAR_PORT,
    ARDUINO_PORT,
    ARDUINO_BAUDRATE,
)


def list_ports():
    ports = serial.tools.list_ports.comports()

    if not ports:
        print("No serial ports found.")
        return

    for port in ports:
        print("Device:", port.device)
        print("Description:", port.description)
        print("HWID:", port.hwid)
        print("-" * 60)


def camera_test():
    print("Camera test started.")
    print("Camera index:", CAMERA_INDEX)

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Camera open failed.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    print("Camera opened.")
    print("Controls:")
    print("1: raw camera")
    print("2: edge detection")
    print("3: line detection")
    print("q: quit")
    print("Important: click the OpenCV window before pressing keys.")

    mode = 1
    window_name = "AutoVehi Camera"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Frame read failed.")
            break

        display = frame.copy()

        if mode == 1:
            cv2.putText(
                display,
                "Mode 1: Raw Camera",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )

        elif mode == 2:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            edge = cv2.Canny(blur, 100, 200)

            display = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)

            cv2.putText(
                display,
                "Mode 2: Edge Detection",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )

        elif mode == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            edge = cv2.Canny(blur, 100, 200)

            lines = cv2.HoughLinesP(
                edge,
                rho=1,
                theta=np.pi / 180,
                threshold=50,
                minLineLength=30,
                maxLineGap=20,
            )

            display = frame.copy()

            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    cv2.line(display, (x1, y1), (x2, y2), (0, 0, 255), 2)

            cv2.putText(
                display,
                "Mode 3: Line Detection",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )

        cv2.imshow(window_name, display)

        key = cv2.waitKey(10) & 0xFF

        if key == ord("q"):
            print("Quit camera test.")
            break

        elif key == ord("1"):
            mode = 1
            print("Mode changed: raw camera")

        elif key == ord("2"):
            mode = 2
            print("Mode changed: edge detection")

        elif key == ord("3"):
            mode = 3
            print("Mode changed: line detection")

    cap.release()
    cv2.destroyAllWindows()
    print("Camera test stopped.")

def lidar_test():
    print("LiDAR test started.")
    print("LiDAR port:", LIDAR_PORT)

    lidar = None

    try:
        lidar = RPLidar(LIDAR_PORT)

        print("LiDAR info:", lidar.get_info())
        print("LiDAR health:", lidar.get_health())

        scan_list = []
        scan_count = 0
        for new_scan, quality, angle, distance in lidar.iter_measures("normal", 3000):
            if new_scan:
                if len(scan_list) > 10:
                    scan = np.array(scan_list, dtype=float)

                    angles = scan[:, 1]
                    distances = scan[:, 2]

                    front_mask = (
                        ((angles >= 0) & (angles <= 30)) |
                        ((angles >= 330) & (angles <= 360))
                    )

                    front_distances = distances[front_mask]

                    print(f"[{scan_count}] scan points: {len(scan)}")

                    if len(front_distances) > 0:
                        print(f"Front min distance: {front_distances.min():.1f} mm")
                    else:
                        print("Front min distance: None")

                    scan_count += 1

                    if scan_count >= 50:
                        break

                scan_list = []

            if distance > 0:
                scan_list.append((quality, angle, distance))

    except KeyboardInterrupt:
        print("LiDAR interrupted.")

    except Exception as e:
        print("LiDAR error:", e)

    finally:
        stop_lidar(lidar)
        print("LiDAR test stopped.")


def draw_lidar_scan(scan_list):
    """
    OpenCV top-view LiDAR visualization.

    Coordinate assumption:
    - LiDAR center = image center
    - 0 degree = forward direction
    - distance unit = mm
    """

    image_size = 800
    center_x = image_size // 2
    center_y = image_size // 2

    # mm to pixel scale.
    # 20 means 20 mm = 1 pixel.
    scale = 20.0

    img = np.zeros((image_size, image_size, 3), dtype=np.uint8)

    # Grid circles: 1m, 2m, 3m, 4m, 5m
    for meter in range(1, 6):
        radius_px = int((meter * 1000) / scale)
        cv2.circle(img, (center_x, center_y), radius_px, (40, 40, 40), 1)
        cv2.putText(
            img,
            f"{meter}m",
            (center_x + radius_px + 5, center_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (100, 100, 100),
            1,
        )

    # Axis
    cv2.line(img, (center_x, 0), (center_x, image_size), (50, 50, 50), 1)
    cv2.line(img, (0, center_y), (image_size, center_y), (50, 50, 50), 1)

    # Forward arrow
    cv2.arrowedLine(
        img,
        (center_x, center_y),
        (center_x, center_y - 120),
        (0, 255, 0),
        2,
        tipLength=0.2,
    )
    cv2.putText(
        img,
        "FRONT",
        (center_x + 10, center_y - 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )

    front_min = None

    for quality, angle_deg, distance_mm in scan_list:
        if distance_mm <= 0:
            continue

        # Limit drawing range to 6m
        if distance_mm > 6000:
            continue

        angle_rad = math.radians(angle_deg)

        # 0 degree is forward.
        # x = sin(angle), y = cos(angle)
        x = distance_mm * math.sin(angle_rad)
        y = distance_mm * math.cos(angle_rad)

        px = int(center_x + x / scale)
        py = int(center_y - y / scale)

        if 0 <= px < image_size and 0 <= py < image_size:
            cv2.circle(img, (px, py), 2, (255, 255, 255), -1)

        # Front sector: -30 ~ +30 deg
        if (0 <= angle_deg <= 30) or (330 <= angle_deg <= 360):
            if front_min is None or distance_mm < front_min:
                front_min = distance_mm

    # Draw front sector guide lines
    for deg in [30, 330]:
        rad = math.radians(deg)
        x = 5000 * math.sin(rad)
        y = 5000 * math.cos(rad)

        px = int(center_x + x / scale)
        py = int(center_y - y / scale)

        cv2.line(img, (center_x, center_y), (px, py), (0, 100, 255), 1)

    if front_min is not None:
        text = f"Front min: {front_min:.0f} mm"
    else:
        text = "Front min: None"

    cv2.putText(
        img,
        text,
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )

    cv2.putText(
        img,
        "q: quit",
        (20, image_size - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (180, 180, 180),
        1,
    )

    return img


def lidar_visualization():
    print("LiDAR visualization started.")
    print("LiDAR port:", LIDAR_PORT)
    print("q: quit")

    lidar = None

    try:
        lidar = RPLidar(LIDAR_PORT)

        print("LiDAR info:", lidar.get_info())
        print("LiDAR health:", lidar.get_health())

        scan_list = []

        for new_scan, quality, angle, distance in lidar.iter_measures("normal", 3000):
            if new_scan:
                if len(scan_list) > 10:
                    img = draw_lidar_scan(scan_list)
                    cv2.imshow("RPLiDAR Top View", img)

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):
                        break

                scan_list = []

            if distance > 0:
                scan_list.append((quality, angle, distance))

    except KeyboardInterrupt:
        print("LiDAR visualization interrupted.")

    except Exception as e:
        print("LiDAR visualization error:", e)

    finally:
        stop_lidar(lidar)
        cv2.destroyAllWindows()
        print("LiDAR visualization stopped.")

def send_arduino(ser, command):
    ser.write((command + "\n").encode("utf-8"))
    print("TX:", command)


def read_arduino(ser):
    while ser.in_waiting:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        print("RX:", line)


def drive_test():
    print("Drive test started.")
    print("Arduino port:", ARDUINO_PORT)
    print("Controls:")
    print("w: forward")
    print("s: backward")
    print("a: steer left")
    print("d: steer right")
    print("x: stop")
    print("c: steering center reset")
    print("q: quit")
    print("")
    print("IMPORTANT: close Arduino IDE Serial Monitor before running this.")

    ser = None

    try:
        ser = serial.Serial(ARDUINO_PORT, ARDUINO_BAUDRATE, timeout=1)
        time.sleep(2)

        send_arduino(ser, "STOP")
        time.sleep(0.2)
        read_arduino(ser)

        print("Drive test ready.")

        while True:
            key = input("command w/s/a/d/x/c/q > ").strip().lower()

            if key == "q":
                send_arduino(ser, "STOP")
                break

            elif key == "w":
                send_arduino(ser, "M 100 100")

            elif key == "s":
                send_arduino(ser, "M -100 -100")

            elif key == "a":
                send_arduino(ser, "ST -100 100")

            elif key == "d":
                send_arduino(ser, "ST 100 100")

            elif key == "x":
                send_arduino(ser, "STOP")

            elif key == "c":
                send_arduino(ser, "SC")

            else:
                print("Unknown key.")

            time.sleep(0.2)
            read_arduino(ser)

    except Exception as e:
        print("Drive test error:", e)

    finally:
        if ser is not None:
            try:
                send_arduino(ser, "STOP")
                time.sleep(0.2)
                ser.close()
            except Exception:
                pass

        print("Drive test stopped.")


def stop_lidar(lidar):
    if lidar is None:
        return

    try:
        lidar.stop()
    except Exception as e:
        print("LiDAR stop warning:", e)

    try:
        lidar.stop_motor()
    except Exception as e:
        print("LiDAR motor stop warning:", e)

    try:
        lidar.disconnect()
    except Exception as e:
        print("LiDAR disconnect warning:", e)


def print_usage():
    print("Usage:")
    print("  python src/main.py ports")
    print("  python src/main.py camera")
    print("  python src/main.py lidar")
    print("  python src/main.py lidar_viz")
    print("  python src/main.py drive")
    print("  python src/main.py drive_live")

def send_arduino(ser, command):
    ser.write((command + "\n").encode("utf-8"))
    print("TX:", command)


def read_arduino(ser):
    while ser.in_waiting:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if line:
            print("RX:", line)


def drive_live():
    print("Live drive test started.")
    print("Arduino port:", ARDUINO_PORT)
    print("")
    print("Controls:")
    print("W: forward while pressed")
    print("S: backward while pressed")
    print("A: steer left pulse")
    print("D: steer right pulse")
    print("X: stop")
    print("C: steering center reset")
    print("Q: quit")
    print("")
    print("IMPORTANT: close Arduino IDE Serial Monitor before running this.")
    print("IMPORTANT: lift the wheels for the first test.")

    ser = None

    # Drive command memory
    last_drive_command = None

    # Steering pulse timing
    last_steer_time = 0.0
    steer_interval = 0.15   # seconds
    steer_pwm = 100
    steer_ms = 80

    try:
        ser = serial.Serial(ARDUINO_PORT, ARDUINO_BAUDRATE, timeout=0.01)
        time.sleep(2.0)

        send_arduino(ser, "STOP")
        time.sleep(0.2)
        read_arduino(ser)

        pygame.init()
        screen = pygame.display.set_mode((500, 300))
        pygame.display.set_caption("AutoVehi Live Drive Control")

        font = pygame.font.SysFont(None, 28)
        clock = pygame.time.Clock()

        running = True

        while running:
            now = time.time()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        running = False

                    elif event.key == pygame.K_x:
                        send_arduino(ser, "STOP")
                        last_drive_command = "STOP"

                    elif event.key == pygame.K_c:
                        send_arduino(ser, "SC")

            keys = pygame.key.get_pressed()

            # ==============================
            # Drive control
            # ==============================

            if keys[pygame.K_w] and not keys[pygame.K_s]:
                drive_command = "M 100 100"

            elif keys[pygame.K_s] and not keys[pygame.K_w]:
                drive_command = "M -100 -100"

            else:
                drive_command = "STOP"

            # Send drive command only when changed
            if drive_command != last_drive_command:
                send_arduino(ser, drive_command)
                last_drive_command = drive_command

            # ==============================
            # Steering control
            # ==============================

            if now - last_steer_time >= steer_interval:
                if keys[pygame.K_a] and not keys[pygame.K_d]:
                    send_arduino(ser, f"ST {-steer_pwm} {steer_ms}")
                    last_steer_time = now

                elif keys[pygame.K_d] and not keys[pygame.K_a]:
                    send_arduino(ser, f"ST {steer_pwm} {steer_ms}")
                    last_steer_time = now

            read_arduino(ser)

            # ==============================
            # Simple status screen
            # ==============================

            screen.fill((20, 20, 20))

            lines = [
                "AutoVehi Live Drive Control",
                "",
                "Hold W: forward",
                "Hold S: backward",
                "Hold A: steer left",
                "Hold D: steer right",
                "X: stop",
                "C: steering center reset",
                "Q: quit",
                "",
                f"Drive command: {last_drive_command}",
            ]

            y = 20
            for line in lines:
                text = font.render(line, True, (230, 230, 230))
                screen.blit(text, (20, y))
                y += 25

            pygame.display.flip()
            clock.tick(30)

    except Exception as e:
        print("Live drive error:", e)

    finally:
        if ser is not None:
            try:
                send_arduino(ser, "STOP")
                time.sleep(0.2)
                ser.close()
            except Exception:
                pass

        try:
            pygame.quit()
        except Exception:
            pass

        print("Live drive test stopped.")


def main():
    if len(sys.argv) < 2:
        print_usage()
        return

    mode = sys.argv[1].lower()

    if mode == "ports":
        list_ports()

    elif mode == "camera":
        camera_test()

    elif mode == "lidar":
        lidar_test()

    elif mode == "lidar_viz":
        lidar_visualization()

    elif mode == "drive":
        drive_test()

    elif mode == "drive_live":
        drive_live()

    else:
        print("Unknown mode:", mode)
        print_usage()


if __name__ == "__main__":
    main()