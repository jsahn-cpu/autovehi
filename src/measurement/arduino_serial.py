import time

import serial


class ArduinoSerial:
    """
    Simple Arduino serial command interface.

    Current Arduino protocol:
        M <left_pwm> <right_pwm>
        ST <steer_pwm> <duration_ms>
        SC
        STOP
    """

    def __init__(self, port, baudrate=115200, timeout=0.05):
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self.serial = None

    def connect(self):
        self.serial = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            timeout=self.timeout,
        )

        time.sleep(2.0)
        self.flush()

    def close(self):
        if self.serial is not None and self.serial.is_open:
            self.serial.close()

    def is_connected(self):
        return self.serial is not None and self.serial.is_open

    def flush(self):
        if not self.is_connected():
            return

        self.serial.reset_input_buffer()
        self.serial.reset_output_buffer()

    def send_line(self, command):
        if not self.is_connected():
            raise RuntimeError("Arduino serial is not connected.")

        command = command.strip()

        if not command:
            return None

        line = command + "\n"
        self.serial.write(line.encode("ascii", errors="ignore"))
        self.serial.flush()

        return self.read_available()

    def read_available(self):
        if not self.is_connected():
            return []

        lines = []

        while self.serial.in_waiting > 0:
            raw = self.serial.readline()
            try:
                text = raw.decode("ascii", errors="ignore").strip()
            except UnicodeDecodeError:
                text = ""

            if text:
                lines.append(text)

        return lines

    def stop(self):
        return self.send_line("STOP")

    def drive(self, left_pwm, right_pwm):
        return self.send_line(f"M {int(left_pwm)} {int(right_pwm)}")

    def steer_pulse(self, steer_pwm, duration_ms):
        return self.send_line(f"ST {int(steer_pwm)} {int(duration_ms)}")

    def steering_center_estimate_reset(self):
        return self.send_line("SC")