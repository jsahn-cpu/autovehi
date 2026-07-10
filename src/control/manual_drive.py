import time
import serial
import pygame

from config.config import ARDUINO_PORT, ARDUINO_BAUDRATE
from config.vehicle_params import MANUAL_DRIVE_PWM, MANUAL_STEER_PWM, MANUAL_STEER_MS, MANUAL_STEER_INTERVAL
from src.measurement.arduino_serial import send_arduino, read_arduino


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
                send_arduino(ser, f"M {MANUAL_DRIVE_PWM} {MANUAL_DRIVE_PWM}")
            elif key == "s":
                send_arduino(ser, f"M -{MANUAL_DRIVE_PWM} -{MANUAL_DRIVE_PWM}")
            elif key == "a":
                send_arduino(ser, f"ST -{MANUAL_STEER_PWM} {MANUAL_STEER_MS}")
            elif key == "d":
                send_arduino(ser, f"ST {MANUAL_STEER_PWM} {MANUAL_STEER_MS}")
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
    last_drive_command = None
    last_steer_time = 0.0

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

            if keys[pygame.K_w] and not keys[pygame.K_s]:
                drive_command = f"M {MANUAL_DRIVE_PWM} {MANUAL_DRIVE_PWM}"
            elif keys[pygame.K_s] and not keys[pygame.K_w]:
                drive_command = f"M -{MANUAL_DRIVE_PWM} -{MANUAL_DRIVE_PWM}"
            else:
                drive_command = "STOP"

            if drive_command != last_drive_command:
                send_arduino(ser, drive_command)
                last_drive_command = drive_command

            if now - last_steer_time >= MANUAL_STEER_INTERVAL:
                if keys[pygame.K_a] and not keys[pygame.K_d]:
                    send_arduino(ser, f"ST -{MANUAL_STEER_PWM} {MANUAL_STEER_MS}")
                    last_steer_time = now
                elif keys[pygame.K_d] and not keys[pygame.K_a]:
                    send_arduino(ser, f"ST {MANUAL_STEER_PWM} {MANUAL_STEER_MS}")
                    last_steer_time = now

            read_arduino(ser)

            screen.fill((20, 20, 20))
            lines = [
                "AutoVehi Live Drive Control", "",
                "Hold W: forward", "Hold S: backward",
                "Hold A: steer left", "Hold D: steer right",
                "X: stop", "C: steering center reset", "Q: quit",
                "", f"Drive command: {last_drive_command}",
            ]
            y = 20
            for line in lines:
                screen.blit(font.render(line, True, (230, 230, 230)), (20, y))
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
