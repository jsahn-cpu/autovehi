import numpy as np


class LinearKalmanFilter:
    """
    Basic discrete-time linear Kalman Filter.

    State model:
        x_k = A x_{k-1} + B u_k + w

    Measurement model:
        z_k = H x_k + v
    """

    def __init__(self, A, H, Q, R, x0, P0, B=None):
        self.A = np.array(A, dtype=float)
        self.H = np.array(H, dtype=float)
        self.Q = np.array(Q, dtype=float)
        self.R = np.array(R, dtype=float)
        self.x = np.array(x0, dtype=float).reshape(-1, 1)
        self.P = np.array(P0, dtype=float)

        if B is None:
            self.B = None
        else:
            self.B = np.array(B, dtype=float)

        self.I = np.eye(self.A.shape[0])

    def predict(self, u=None):
        if self.B is not None and u is not None:
            u = np.array(u, dtype=float).reshape(-1, 1)
            self.x = self.A @ self.x + self.B @ u
        else:
            self.x = self.A @ self.x

        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x.copy()

    def update(self, z):
        z = np.array(z, dtype=float).reshape(-1, 1)

        innovation = z - self.H @ self.x
        innovation_cov = self.H @ self.P @ self.H.T + self.R

        K = self.P @ self.H.T @ np.linalg.inv(innovation_cov)

        self.x = self.x + K @ innovation
        self.P = (self.I - K @ self.H) @ self.P

        return self.x.copy()

    def step(self, z=None, u=None):
        self.predict(u)

        if z is not None:
            self.update(z)

        return self.x.copy()

    def get_state(self):
        return self.x.flatten()

    def get_covariance(self):
        return self.P.copy()


class LaneStateKalmanFilter:
    """
    Lane-relative Kalman filter.

    State:
        x = [e_y, e_theta]

    e_y:
        Lateral error to the virtual target line.
        Positive means the target line is to the right of image center.

    e_theta:
        Heading error of the virtual target line.
    """

    def __init__(
        self,
        process_noise_e_y=0.002,
        process_noise_e_theta=0.002,
        measurement_noise_e_y=0.030,
        measurement_noise_e_theta=0.050,
    ):
        A = np.eye(2)
        H = np.eye(2)

        Q = np.diag([
            process_noise_e_y,
            process_noise_e_theta,
        ])

        R = np.diag([
            measurement_noise_e_y,
            measurement_noise_e_theta,
        ])

        x0 = np.array([0.0, 0.0])
        P0 = np.diag([1.0, 1.0])

        self.kf = LinearKalmanFilter(
            A=A,
            H=H,
            Q=Q,
            R=R,
            x0=x0,
            P0=P0,
        )

        self.initialized = False

    def reset(self):
        self.__init__()

    def update(self, measurement, detected=True):
        if detected and measurement is not None:
            z = np.array(measurement, dtype=float)

            if not self.initialized:
                self.kf.x = z.reshape(-1, 1)
                self.initialized = True
                return self.kf.get_state()

            state = self.kf.step(z=z)
            return state.flatten()

        state = self.kf.step(z=None)
        return state.flatten()

    def get_state(self):
        return self.kf.get_state()