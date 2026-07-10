import math

# Vehicle frame convention:
# base_link origin = rear axle center
# x forward, y left, z up

# From SDF reference / current vehicle estimate
WHEELBASE_M = 0.545

# Maximum steering angle assumption.
# SDF used +/-20 deg.
MAX_STEERING_ANGLE_RAD = math.radians(20.0)

# Command-based speed model.
# This is only an initial estimate.
# It must be calibrated later using real driving tests.
MAX_SPEED_MPS_AT_PWM_255 = 1.2

# If drive_pwm = 60:
# v ~= 60 / 255 * 1.2 = 0.282 m/s
MIN_EFFECTIVE_PWM = 35

# Steering estimate response.
# Larger value: steering estimate follows command faster.
# Smaller value: smoother but slower.
STEERING_RESPONSE_RATE = 4.0

# Speed response.
# Larger value: speed estimate follows PWM faster.
SPEED_RESPONSE_RATE = 5.0

# Odometry safety limits
MAX_ABS_SPEED_MPS = 1.5
MAX_ABS_YAW_RATE_RADPS = 2.0