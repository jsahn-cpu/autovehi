import math
import time


class RPLidarSensor:
    """
    RPLiDAR A1 sensor wrapper.

    Uses rplidar package:
        pip install rplidar-roboticia

    Output format:
        list of (angle_rad, distance_m)

    Coordinate convention:
        angle_rad = 0 means vehicle forward direction.
        positive angle means left.
        negative angle means right.

    Note:
        RPLiDAR raw angle is usually 0~360 degrees.
        This wrapper converts it to [-pi, pi].
    """

    def __init__(self, port, baudrate=115200, timeout=1.0):
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self.lidar = None
        self.iterator = None
        self.connected = False

    def connect(self):
        try:
            from rplidar import RPLidar
        except ImportError as exc:
            raise ImportError(
                "rplidar package is not installed. "
                "Install with: pip install rplidar-roboticia"
            ) from exc

        self.lidar = RPLidar(
            self.port,
            baudrate=self.baudrate,
            timeout=self.timeout,
        )

        time.sleep(1.0)

        self.lidar.clear_input()
        self.iterator = self.lidar.iter_scans(
            max_buf_meas=500,
            min_len=5,
        )

        self.connected = True

    def is_connected(self):
        return self.connected and self.lidar is not None

    def read_scan_points(self):
        """
        Returns:
            list of (angle_rad, distance_m)
        """

        if not self.is_connected():
            return []

        try:
            scan = next(self.iterator)
        except StopIteration:
            return []
        except Exception:
            return []

        points = []

        for item in scan:
            if len(item) == 3:
                quality, angle_deg, distance_mm = item
            elif len(item) == 2:
                angle_deg, distance_mm = item
            else:
                continue

            if distance_mm <= 0:
                continue

            distance_m = float(distance_mm) / 1000.0
            angle_rad = math.radians(float(angle_deg))

            angle_rad = self._wrap_to_pi(angle_rad)

            points.append((angle_rad, distance_m))

        return points

    def stop(self):
        if self.lidar is None:
            return

        try:
            self.lidar.stop()
        except Exception:
            pass

        try:
            self.lidar.stop_motor()
        except Exception:
            pass

    def close(self):
        self.connected = False

        if self.lidar is None:
            return

        try:
            self.stop()
        except Exception:
            pass

        try:
            self.lidar.disconnect()
        except Exception:
            pass

        self.lidar = None
        self.iterator = None

    @staticmethod
    def _wrap_to_pi(angle_rad):
        while angle_rad > math.pi:
            angle_rad -= 2.0 * math.pi

        while angle_rad < -math.pi:
            angle_rad += 2.0 * math.pi

        return angle_rad