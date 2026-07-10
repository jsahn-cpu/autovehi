import time


class PIDController:
    """
    Basic PID controller.
    """

    def __init__(
        self,
        kp,
        ki,
        kd,
        output_min=None,
        output_max=None,
        integral_min=None,
        integral_max=None,
    ):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)

        self.output_min = output_min
        self.output_max = output_max

        self.integral_min = integral_min
        self.integral_max = integral_max

        self.integral = 0.0
        self.prev_error = None
        self.prev_time = None

    def reset(self):
        self.integral = 0.0
        self.prev_error = None
        self.prev_time = None

    def update(self, error, dt=None):
        now = time.time()

        if dt is None:
            if self.prev_time is None:
                dt = 0.0
            else:
                dt = now - self.prev_time

        if dt < 1e-6:
            dt = 1e-6

        error = float(error)

        self.integral += error * dt
        self.integral = self._clip(
            self.integral,
            self.integral_min,
            self.integral_max,
        )

        if self.prev_error is None:
            derivative = 0.0
        else:
            derivative = (error - self.prev_error) / dt

        output = (
            self.kp * error
            + self.ki * self.integral
            + self.kd * derivative
        )

        output = self._clip(output, self.output_min, self.output_max)

        self.prev_error = error
        self.prev_time = now

        return output

    @staticmethod
    def _clip(value, min_value, max_value):
        if min_value is not None and value < min_value:
            return min_value
        if max_value is not None and value > max_value:
            return max_value
        return value