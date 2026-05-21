"""
Utility math functions extracted from SimLingo team_code (no CARLA dependency).
"""

import math
import numpy as np
from collections import deque
from copy import deepcopy
from scipy.interpolate import PchipInterpolator


def normalize_angle(x):
    x = x % (2 * np.pi)
    if x > np.pi:
        x -= 2 * np.pi
    return x


def preprocess_compass(compass):
    """Rotate IMU compass into CARLA coordinate system [-pi, pi]."""
    if math.isnan(compass):
        compass = 0.0
    return normalize_angle(compass - np.deg2rad(90.0))


def inverse_conversion_2d(point, translation, yaw):
    """Convert world-frame 2D point into ego frame given ego translation and yaw."""
    R = np.array([[np.cos(yaw), -np.sin(yaw)],
                  [np.sin(yaw),  np.cos(yaw)]])
    return R.T @ (point - translation)


def command_to_one_hot(command):
    if command < 0:
        command = 4
    command -= 1
    if command not in range(6):
        command = 3
    one_hot = [0.0] * 6
    one_hot[command] = 1.0
    return np.array(one_hot)


class PIDController:
    def __init__(self, k_p=1.0, k_i=0.0, k_d=0.0, n=20):
        self.k_p = k_p
        self.k_i = k_i
        self.k_d = k_d
        self._window = deque([0.0] * n, maxlen=n)

    def step(self, error):
        self._window.append(error)
        integral = sum(self._window) / len(self._window)
        derivative = self._window[-1] - self._window[-2] if len(self._window) >= 2 else 0.0
        return self.k_p * error + self.k_i * integral + self.k_d * derivative


class LateralPIDController:
    """Pure-Python version of nav_planner.LateralPIDController (no CARLA import)."""

    def __init__(
        self,
        k_p=3.118357247806046,
        k_d=1.3782508892109167,
        k_i=0.6406067986034124,
        speed_scale=0.9755321901954155,
        speed_offset=1.9152884533402488,
        default_lookahead=24,
        speed_threshold=23.150102938235136,
        n=6,
    ):
        self.k_p = k_p
        self.k_d = k_d
        self.k_i = k_i
        self.speed_scale = speed_scale
        self.speed_offset = speed_offset
        self.default_lookahead = default_lookahead
        self.speed_threshold = speed_threshold
        self.n = n
        self._window = []

    def step(self, route_np, current_speed):
        if len(route_np) == 0:
            return 0.0

        # Determine look-ahead index based on speed
        if current_speed < self.speed_threshold:
            lookahead = int(np.clip(
                self.speed_scale * current_speed + self.speed_offset,
                self.default_lookahead, 105
            ))
        else:
            lookahead = len(route_np) - 1

        lookahead = min(lookahead, len(route_np) - 1)
        aim = route_np[lookahead]

        angle = math.atan2(aim[1], aim[0])  # ego-frame: x forward, y left

        self._window.append(angle)
        if len(self._window) > self.n:
            self._window.pop(0)

        integral = sum(self._window) / len(self._window)
        derivative = self._window[-1] - self._window[-2] if len(self._window) >= 2 else 0.0

        steer = self.k_p * angle + self.k_i * integral + self.k_d * derivative
        return float(np.clip(steer, -1.0, 1.0))


def interpolate_waypoints(waypoints):
    """PCHIP interpolation to produce waypoints spaced 0.1 m apart."""
    waypoints = waypoints.copy()
    waypoints = np.concatenate((np.zeros_like(waypoints[:1]), waypoints))
    shift = np.roll(waypoints, 1, axis=0)
    shift[0] = shift[1]
    dists = np.linalg.norm(waypoints - shift, axis=1)
    dists = np.cumsum(dists)
    dists += np.arange(len(dists)) * 1e-4  # ensure strictly increasing

    interp = PchipInterpolator(dists, waypoints, axis=0)
    x = np.arange(0.1, dists[-1], 0.1)
    pts = interp(x)
    if pts.shape[0] == 0:
        pts = waypoints[None, -1]
    return pts


# UKF helper functions (replicated from agent_simlingo.py)
def bicycle_model_forward(x, dt, steer, throttle, brake):
    front_wb = -0.090769015
    rear_wb = 1.4178275
    steer_gain = 0.36848336
    brake_accel = -4.952399
    throt_accel = 0.5633837

    locs_0, locs_1, yaw, speed = x
    accel = brake_accel if brake else throt_accel * throttle
    wheel = steer_gain * steer
    beta = math.atan(rear_wb / (front_wb + rear_wb) * math.tan(wheel))

    next_x = locs_0 + speed * math.cos(yaw + beta) * dt
    next_y = locs_1 + speed * math.sin(yaw + beta) * dt
    next_yaw = yaw + speed / rear_wb * math.sin(beta) * dt
    next_speed = max(speed + accel * dt, 0.0)
    return np.array([next_x, next_y, next_yaw, next_speed])


def measurement_function_hx(x):
    return x


def state_mean(state, wm):
    x = np.zeros(4)
    x[0] = np.dot(state[:, 0], wm)
    x[1] = np.dot(state[:, 1], wm)
    x[2] = math.atan2(np.dot(np.sin(state[:, 2]), wm), np.dot(np.cos(state[:, 2]), wm))
    x[3] = np.dot(state[:, 3], wm)
    return x


def measurement_mean(state, wm):
    return state_mean(state, wm)


def residual_state_x(a, b):
    y = a - b
    y[2] = normalize_angle(y[2])
    return y


def residual_measurement_h(a, b):
    y = a - b
    y[2] = normalize_angle(y[2])
    return y
