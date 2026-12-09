"""Sensor summary and scenario-independent interruption rules for V11."""

from collections import deque

import numpy as np

from ..dual_arm_station import POOL, POOL_HALF
from ..station import INFEED, RECOVERY


def holding_bottle(station):
    return bool(station.sim.data.eq_active[station.arm_hold])


def observe_station_state(station, step, horizon, bin_success, last_fault_reason=None):
    return dict(
        step=step,
        steps_remaining=horizon - step,
        bottle_pos=station.bottle_pos.round(4).tolist(),
        bottle_xy_offset_from_infeed_mm=((station.bottle_pos[:2] - INFEED[:2]) * 1000).round(1).tolist(),
        bottle_upright=round(float(station.upright), 4),
        arm0_hand_pos=station.hand_pos(0).round(4).tolist(),
        arm1_hand_pos=station.hand_pos(1).round(4).tolist(),
        arm0_holding_bottle=holding_bottle(station),
        fixture_loaded=bool(station.fixture_loaded),
        fixture_locked=bool(station.sim.data.eq_active[station.fixture_lock]),
        opened=bool(station.opened),
        cap_held=bool(station.sim.data.eq_active[station.cap_hold]),
        bottle_retrieved=bool(station.retrieved),
        liquid_collected=round(float(station.collected), 6),
        liquid_remaining=round(float(station.remaining), 6),
        in_trash=bool(station.in_trash()),
        bin_success=bin_success,
        process_success=bool(bin_success and station._check_success()),
        last_fault_reason=last_fault_reason,
    )


class DPWatchdog:
    def __init__(self, station, step, stall_steps=260):
        self.milestones = self.progress(station)
        self.last_progress = step
        self.stall_steps = stall_steps
        self.hands = deque(maxlen=100)
        self.seen_tilted = station.upright < -0.20
        self.previous_bin_distance = np.linalg.norm(station.mouth[:2] - RECOVERY[:2])

    @staticmethod
    def progress(station):
        cap_cleared = station.opened and not station.sim.data.eq_active[station.cap_hold]
        return (station.fixture_loaded, station.opened, cap_cleared, station.retrieved,
                station.collected > 0.05, station.collected >= 0.95, station.in_trash())

    def update(self, station, step, horizon):
        milestones = self.progress(station)
        if any(current and not previous for current, previous in zip(milestones, self.milestones)):
            self.last_progress = step
        self.milestones = tuple(a or b for a, b in zip(self.milestones, milestones))
        self.hands.append([station.hand_pos(0), station.hand_pos(1)])
        self.seen_tilted |= bool(station.retrieved and station.upright < -0.20)
        bin_distance = np.linalg.norm(station.mouth[:2] - RECOVERY[:2])
        heading_to_bin = bin_distance < self.previous_bin_distance
        self.previous_bin_distance = bin_distance
        outside_pool = np.max(np.abs(station.mouth[:2] - POOL[:2])) > POOL_HALF
        after_pour = station.retrieved and (station.collected > 0.05 or self.seen_tilted)
        if station.collected < 0.95 and (
            station.in_trash() or (after_pour and station.upright > 0.60 and outside_pool and heading_to_bin)
        ):
            return "incomplete_drain"

        stalled = step - self.last_progress
        if (stalled >= self.stall_steps or
                (stalled >= 140 and len(self.hands) == self.hands.maxlen
                 and np.max(np.linalg.norm(np.ptp(self.hands, axis=0), axis=1)) < 0.004)):
            return "milestone_stall"
        if horizon - step <= 180:
            return "horizon_guard"
        return None
