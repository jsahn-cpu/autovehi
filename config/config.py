import platform

SYSTEM = platform.system()

ARDUINO_BAUDRATE = 115200
LIDAR_BAUDRATE = 115200

if SYSTEM == "Darwin":
    # macOS test environment
    ARDUINO_PORT = "/dev/cu.usbmodem1144401"
    LIDAR_PORT = "/dev/cu.usbserial-0001"

elif SYSTEM == "Linux":
    # Ubuntu 22.04 in VMware
    ARDUINO_PORT = "/dev/ttyACM0"
    LIDAR_PORT = "/dev/ttyUSB0"

else:
    ARDUINO_PORT = ""
    LIDAR_PORT = ""