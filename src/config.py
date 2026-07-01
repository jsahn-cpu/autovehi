import platform

SYSTEM = platform.system()

# ==============================
# Camera setting
# ==============================

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# ==============================
# LiDAR setting
# ==============================

if SYSTEM == "Darwin":  # macOS
    LIDAR_PORT = "/dev/cu.usbserial-0001"

elif SYSTEM == "Linux":
    LIDAR_PORT = "/dev/ttyUSB0"

elif SYSTEM == "Windows":
    LIDAR_PORT = "COM4"

else:
    raise RuntimeError(f"Unsupported OS: {SYSTEM}")

# ==============================
# Arduino setting
# ==============================

ARDUINO_BAUDRATE = 115200

if SYSTEM == "Darwin":
    ARDUINO_PORT = "/dev/cu.usbmodem113301"

elif SYSTEM == "Linux":
    ARDUINO_PORT = "/dev/ttyACM0"

elif SYSTEM == "Windows":
    ARDUINO_PORT = "COM3"
