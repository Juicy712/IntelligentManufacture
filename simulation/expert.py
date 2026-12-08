"""Scripted demonstrations and post-delivery station sequence."""

import numpy as np
from scipy.spatial.transform import Rotation

from .station import DRAIN, OPENER, RECOVERY, TABLE_Z, TILT_AXIS, target_action


def move(start, end, grip, start_tilt=0.0, end_tilt=0.0, settle=0):
    steps = max(1, int(np.ceil(np.linalg.norm(end - start) / 0.014)),
                int(np.ceil(abs(end_tilt - start_tilt) / 0.10)))
    for fraction in np.linspace(0, 1, steps + 1)[1:]:
        yield target_action(start + fraction * (end - start), grip,
                            start_tilt + fraction * (end_tilt - start_tilt))
    for _ in range(settle):
        yield target_action(end, grip, end_tilt)


def deliver(station, observation):
    """Approach the neck, close the jaws, lift, and move to the opener."""
    pickup = station.bottle_pos + [0, 0, 0.120]
    above = pickup + [0, 0, 0.085]
    yield from move(observation["robot0_eef_pos"], above, -1, settle=4)
    yield from move(above, pickup, -1, settle=7)
    yield from move(pickup, pickup, 1, settle=9)
    lifted = pickup.copy()
    lifted[2] = OPENER[2] - 0.029
    yield from move(pickup, lifted, 1, settle=4)
    destination = OPENER - (station.mouth - lifted)
    yield from move(lifted, destination, 1, settle=12)
    for _ in range(18):
        if not station.grasped:
            return
        destination += np.clip(0.12 * (OPENER - station.mouth), -0.004, 0.004)
        yield target_action(destination, 1)


def finish(station):
    """Pry near the fixture, tilt over the drain, and return the empty bottle."""
    eef = station.hand_pos
    mouth_offset = station.mouth - eef
    pry_tilt = 0.63
    pry = OPENER - Rotation.from_rotvec(pry_tilt * TILT_AXIS).apply(mouth_offset)
    yield from move(eef, pry, 1, end_tilt=pry_tilt, settle=10)
    upright = OPENER - mouth_offset + [0, 0, 0.028]
    yield from move(pry, upright, 1, start_tilt=pry_tilt, settle=5)
    over_drain = np.r_[DRAIN[:2] + [0.02, -0.10], 1.14]
    yield from move(upright, over_drain, 1, settle=16)
    pour_tilt = 2.15
    yield from move(over_drain, over_drain, 1, end_tilt=pour_tilt, settle=45)
    yield from move(over_drain, over_drain, 1, start_tilt=pour_tilt, settle=10)
    over_tray = np.r_[RECOVERY[:2], 1.055]
    yield from move(over_drain, over_tray, 1, settle=12)
    placement = over_tray.copy()
    for height in (TABLE_Z + 0.075, TABLE_Z + 0.006):
        goal = np.r_[RECOVERY[:2], height]
        for _ in range(42):
            error = goal - station.bottle_pos
            if np.max(np.abs(error)) < 0.005 or not station.grasped:
                break
            placement += np.clip(0.14 * error, -0.006, 0.006)
            yield target_action(placement, 1)
    if np.linalg.norm(station.bottle_pos - goal) < 0.025 and station.grasped:
        yield from move(placement, placement, -1, settle=12)
        yield from move(placement, placement + [0, 0, 0.08], -1, settle=12)
