"""Generic pose commands and a two-tier pure-proprioception DP stall detector."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from ..dual_arm_demo import HAND_DOWN, OPENER_DOWN, SIDE_GRIP, StationScript


LOWER_POSITION_ARM0 = np.array([-0.28, -0.28, 0.835])
LOWER_POSITION_ARM1 = np.array([-0.28, -0.28, 0.966])
UPPER_POSITION = np.array([0.28, 0.28, 1.24])
DELTA_LIMIT = 0.25
PRESETS = {"hand_down": HAND_DOWN, "side_grip": SIDE_GRIP, "opener_down": OPENER_DOWN}
ANGLE_LIMITS = {"yaw_deg": 180, "pitch_deg": 90, "roll_deg": 150}
SPEEDS = {"slow": 0.04, "normal": 0.16, "fast": 0.25}
GRIP_COMMANDS = {"open": -1.0, "close": 0.35, "hold": None}

# Two-tier pure-proprioception stall detector (zero workpiece ground truth):
# - Static stall (100 steps = 5.0 s, safely above the 45-step normal pour dwell):
#   catches dead stops (e.g. OOD miss or finished episode after parking).
# - Hover stall (150 steps = 7.5 s): catches localized micro-oscillation / hover
#   deadlocks (e.g. no-cap hover or sticky-cap pull jitter) without false-triggering
#   during normal continuous DP motion.
STATIC_STALL_WINDOW = 100
STATIC_POS_LIMIT_M = 0.006
STATIC_ROT_LIMIT_DEG = 4.0
STATIC_TOOL_LIMIT_M = 0.002

HOVER_STALL_WINDOW = 150
HOVER_POS_LIMIT_M = 0.030
HOVER_ROT_LIMIT_DEG = 10.0
HOVER_TOOL_LIMIT_M = 0.008


@dataclass(frozen=True)
class Waypoint:
    position: np.ndarray
    rotation: Rotation
    gripper: float | None
    speed: float
    wait_steps: int


def number(value, limit, label):
    if type(value) not in (int, float) or not -limit <= value <= limit or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number in [-{limit}, {limit}]")
    return value


def vector(value, limit, label):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} must contain three numbers")
    return np.array([number(component, limit, label) for component in value], dtype=float)


def waypoint_rotation(spec, previous):
    if not isinstance(spec, dict) or spec.keys() - {"preset", *ANGLE_LIMITS}:
        raise ValueError("orientation accepts preset, yaw_deg, pitch_deg, roll_deg")
    preset = spec.get("preset", "keep")
    if not isinstance(preset, str) or preset not in {"keep", *PRESETS}:
        raise ValueError("unknown orientation preset")
    angles = [number(spec.get(axis, 0), limit, axis) for axis, limit in ANGLE_LIMITS.items()]
    return Rotation.from_euler("zyx", angles, degrees=True) * PRESETS.get(preset, previous)


def parse_waypoints(arm, specs, start_pos, start_rot):
    if not isinstance(specs, list) or not 1 <= len(specs) <= 8:
        raise ValueError("waypoints must contain 1–8 objects")
    lower = LOWER_POSITION_ARM1 if arm == 1 else LOWER_POSITION_ARM0
    position, rotation = start_pos, start_rot
    waypoints = []
    for spec in specs:
        if not isinstance(spec, dict) or not spec or spec.keys() - {
            "pos", "delta", "orientation", "gripper", "speed", "wait_steps",
        }:
            raise ValueError("waypoints accept pos, delta, orientation, gripper, speed, wait_steps")
        if "pos" in spec and "delta" in spec:
            raise ValueError("use pos or delta per waypoint")
        if "pos" in spec:
            position = vector(spec["pos"], float("inf"), "pos")
        if "delta" in spec:
            position = position + vector(spec["delta"], DELTA_LIMIT, "delta")
        if ("pos" in spec or "delta" in spec) and (
            np.any(position < lower) or np.any(position > UPPER_POSITION)
        ):
            raise ValueError(
                f"target outside x/y ±0.28 m or z [{lower[2]:.3f}, {UPPER_POSITION[2]:.2f}] m for arm {arm}"
            )
        rotation = waypoint_rotation(spec.get("orientation", {}), rotation)
        grip = spec.get("gripper", "hold")
        if arm == 1 and "gripper" in spec:
            raise ValueError("arm 1 has a passive opening tool")
        if isinstance(grip, str) and grip in GRIP_COMMANDS:
            grip = GRIP_COMMANDS[grip]
        else:
            grip = number(grip, 1.0, "gripper")
        speed = spec.get("speed", "normal")
        if not isinstance(speed, str) or speed not in SPEEDS:
            raise ValueError("speed must be slow, normal or fast")
        wait = spec.get("wait_steps", 6)
        if type(wait) is not int or not 0 <= wait <= 60:
            raise ValueError("wait_steps must be an integer in [0, 60]")
        waypoints.append(Waypoint(position, rotation, grip, SPEEDS[speed], wait))
    return waypoints


class WaypointController(StationScript):
    def __init__(self, station, step, grip_command):
        super().__init__(station)
        self.step = step
        self.orientations = [station.hand_rotation(arm) for arm in range(2)]
        self.grips[0] = grip_command

    def tick(self):
        self.step(self.action())

    def move_arm_waypoints(self, arm, specs):
        if type(arm) is not int or arm not in (0, 1):
            raise ValueError("arm must be 0 or 1")
        waypoints = parse_waypoints(arm, specs, self.positions[arm], self.orientations[arm])
        for waypoint in waypoints:
            self.move(arm, waypoint.position, rotation=waypoint.rotation,
                      smooth_speed=waypoint.speed, settle=0)
            if waypoint.gripper is not None:
                self.grips[0] = waypoint.gripper
            self.wait(max(waypoint.wait_steps, int(waypoint.gripper is not None)))


def _quat_span_deg(quats):
    arr = np.asarray(quats, dtype=float)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms < 1e-8):
        return 0.0
    arr = arr / norms
    dots = np.clip(np.abs(arr @ arr[0]), 0.0, 1.0)
    return float(np.degrees(2.0 * np.arccos(dots)).max())


class StallWindow:
    """Detect static or localized-hover DP stalls from robot proprioception only."""

    def __init__(self):
        self.pos_tool = deque(maxlen=HOVER_STALL_WINDOW)
        self.quat0 = deque(maxlen=HOVER_STALL_WINDOW)
        self.quat1 = deque(maxlen=HOVER_STALL_WINDOW)

    def reset(self):
        self.pos_tool.clear()
        self.quat0.clear()
        self.quat1.clear()

    def _window_metrics(self, length):
        pts = list(self.pos_tool)[-length:]
        span = np.ptp(pts, axis=0)
        rot0 = _quat_span_deg(list(self.quat0)[-length:])
        rot1 = _quat_span_deg(list(self.quat1)[-length:])
        return span, rot0, rot1

    def sample(self, observation):
        self.pos_tool.append(np.concatenate([
            observation[key] for key in (
                "robot0_eef_pos", "robot1_eef_pos", "robot0_gripper_qpos", "robot1_press_qpos",
            )
        ]))
        self.quat0.append(np.asarray(observation["robot0_eef_quat"], dtype=float))
        self.quat1.append(np.asarray(observation["robot1_eef_quat"], dtype=float))

        count = len(self.pos_tool)
        span, rot0, rot1 = self._window_metrics(min(count, STATIC_STALL_WINDOW))
        stall_type = None
        if (count >= STATIC_STALL_WINDOW
                and np.all(span[:6] < STATIC_POS_LIMIT_M)
                and np.all(span[6:] < STATIC_TOOL_LIMIT_M)
                and rot0 < STATIC_ROT_LIMIT_DEG and rot1 < STATIC_ROT_LIMIT_DEG):
            stall_type = "static"
        elif count >= HOVER_STALL_WINDOW:
            h_span, h_rot0, h_rot1 = self._window_metrics(HOVER_STALL_WINDOW)
            if (np.all(h_span[:6] < HOVER_POS_LIMIT_M)
                    and np.all(h_span[6:] < HOVER_TOOL_LIMIT_M)
                    and h_rot0 < HOVER_ROT_LIMIT_DEG and h_rot1 < HOVER_ROT_LIMIT_DEG):
                stall_type = "hover"
                span, rot0, rot1 = h_span, h_rot0, h_rot1

        return dict(
            stalled=stall_type is not None,
            stall_type=stall_type,
            eef0_disp_mm=round(float(span[:3].max() * 1000), 2),
            eef1_disp_mm=round(float(span[3:6].max() * 1000), 2),
            eef0_rot_deg=round(rot0, 2),
            eef1_rot_deg=round(rot1, 2),
        )
