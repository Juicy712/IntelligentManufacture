"""Bounded recovery moves using the station's existing pose controller."""

import numpy as np

from scipy.spatial.transform import Rotation

from ..dual_arm_demo import HAND_DOWN, OPENER_DOWN, PARK1, PARK2, SIDE_GRIP, StationScript
from ..dual_arm_station import FIXTURE, POOL
from ..station import RECOVERY, RECOVERY_HALF
from .state import holding_bottle


def sync_script_from_station(script, station, video=None):
    for arm in range(2):
        script.positions[arm] = station.hand_pos(arm)
        script.orientations[arm] = station.hand_rotation(arm)
    script.grips[:] = [0.35 if holding_bottle(station) else -1.0, -1.0]
    script.video = video


class RecoveryScript(StationScript):
    def __init__(self, station, step):
        super().__init__(station)
        self.step = step
        sync_script_from_station(self, station)

    def tick(self):
        self.step(self.action())

    def lift(self, arm, height, settle=4):
        target = self.station.hand_pos(arm)
        if target[2] < height:
            target[2] = height
            self.move(arm, target, settle=settle)

    def park_opener(self):
        s = self.station
        if np.linalg.norm(s.hand_pos(1) - PARK2) < 0.015:
            return
        if np.linalg.norm(s.hand_pos(1)[:2] - FIXTURE[:2]) < 0.22 or s.hand_pos(1)[2] < 1.08:
            self.lift(1, 1.12)
        self.move(1, PARK2, rotation=OPENER_DOWN, smooth_speed=0.18, settle=4)

    def ensure_safe_clear(self):
        self.park_opener()
        self.lift(0, 1.12)

    def grasp_neck(self):
        s = self.station
        pickup = s.bottle_pos + [0, 0, 0.132]
        self.move(0, pickup + [0, 0, 0.085], rotation=HAND_DOWN, settle=6)
        self.move(0, pickup, smooth_speed=0.14, settle=4)
        if not self.align(0, pickup, lambda: s.hand_pos(0), tolerance=0.002, steps=40, max_step=0.002):
            return False
        self.grips[0] = 0.35
        for _ in range(30):
            self.tick()
            if holding_bottle(s):
                self.wait(3)
                return True
        return False

    def load_bottle_to_fixture(self):
        s = self.station
        if s.fixture_loaded:
            return "already_loaded"
        self.ensure_safe_clear()
        if not holding_bottle(s) and not self.grasp_neck():
            return "initial_grasp_failed"
        self.lift(0, 1.10)
        if s.upright < 0.985:
            axis = s.mouth - s.bottle_pos
            upright, _ = Rotation.align_vectors([0, 0, 1], axis / np.linalg.norm(axis))
            self.move(0, self.positions[0], rotation=upright * s.hand_rotation(0), settle=6)
        self.move(0, np.r_[FIXTURE[:2], 1.10], settle=12)
        if not self.align(0, FIXTURE + [0, 0, 0.005], lambda: s.bottle_pos, tolerance=0.003, steps=100):
            return "fixture_alignment_failed"
        self.grips[0] = -1.0
        self.wait(14)
        return "loaded" if s.fixture_loaded else "fixture_lock_failed"

    def uncap_bottle(self):
        s = self.station
        if s.opened:
            self.park_opener()
            return "skipped_already_opened"
        if not s.sim.data.eq_active[s.fixture_lock] or holding_bottle(s):
            return "requires_locked_fixture_and_free_arm0"
        self.ensure_safe_clear()
        self.move(0, PARK1, rotation=HAND_DOWN, settle=4)
        error = self.open_with_v11()
        self.park_opener()
        if not s.opened:
            return error or "opening_failed"
        return "cap_still_held" if s.sim.data.eq_active[s.cap_hold] else "opened"

    def side_grasp_bottle(self):
        s = self.station
        if s.retrieved and holding_bottle(s):
            return "already_holding"
        if not s.opened or not s.sim.data.eq_active[s.fixture_lock] or holding_bottle(s):
            return "requires_open_bottle_in_locked_fixture"
        self.ensure_safe_clear()
        if not self.grasp_side():
            return "side_grasp_failed"
        self.lift(0, 1.12)
        return "retrieved"

    def grasp_side(self):
        s = self.station
        pickup = s.bottle_pos + [0, 0, 0.069]
        pregrasp = pickup - [0.080, 0, 0]
        self.move(0, pregrasp + [0, 0, 0.115], rotation=SIDE_GRIP, smooth_speed=0.16, settle=3)
        self.move(0, pregrasp, smooth_speed=0.15, settle=4)
        if not self.align(0, pregrasp, lambda: s.hand_pos(0), tolerance=0.005, steps=60, max_step=0.004):
            return False
        self.move(0, self.positions[0] + (pickup - s.hand_pos(0)), smooth_speed=0.065, settle=0)
        if not self.align(0, pickup, lambda: s.hand_pos(0), tolerance=0.004, steps=80, max_step=0.001):
            return False
        self.wait(4)
        for command in np.linspace(0.05, 0.25, 5):
            self.grips[0] = command
            self.tick()
        for _ in range(34):
            self.tick()
            if holding_bottle(s):
                self.wait(4)
                return True
        return False

    def drain_bottle(self):
        s = self.station
        if not (s.opened and s.retrieved and holding_bottle(s)):
            return "requires_open_bottle_held_outside_fixture"
        if s.collected >= 0.95:
            return "already_drained"
        self.park_opener()
        if s.upright < 0.75:
            mouth_offset = s.mouth - s.hand_pos(0)
            self.lift(0, 1.12)
            self.move(0, POOL + [0, 0.01, 0.31] - mouth_offset, settle=8)
            self.move(0, self.positions[0], rotation=SIDE_GRIP, settle=15)
        self.lift(0, 1.12)
        self.move(0, self.positions[0], rotation=SIDE_GRIP, settle=6)
        mouth_local = s.hand_rotation(0).inv().apply(s.mouth - s.hand_pos(0))
        drained = self.pour()
        if not drained:
            # Clear a flow interruption by returning upright before requesting another pour.
            mouth_goal = POOL + [0, 0.01, 0.31]
            self.move(0, mouth_goal - SIDE_GRIP.apply(mouth_local), rotation=SIDE_GRIP, settle=20)
        return "drained" if s.collected >= 0.95 else "incomplete_drain"

    def place_in_bin(self):
        s = self.station
        if s.collected < 0.95:
            return "requires_at_least_95_percent_liquid_recovery"
        if s.in_trash():
            self.wait(10)
            return "bin_settle"
        if not holding_bottle(s):
            return "requires_held_bottle"
        self.ensure_safe_clear()
        self.move(0, np.r_[RECOVERY[:2], 1.09], settle=4)
        target = RECOVERY + [0, 0, 0.010]
        if not self.align(0, target, lambda: s.bottle_pos, tolerance=0.005, steps=100):
            return "bin_alignment_failed"
        self.wait(3)
        self.grips[0] = -1.0
        self.wait(4)
        self.move(0, self.positions[0] + [-0.075, 0, 0.050], settle=15)
        return "placed" if s.in_trash() else "bin_settle_failed"

    def recover_bottle_from_bin(self):
        s = self.station
        if holding_bottle(s) or not s.retrieved or not s.opened or s.collected >= 0.95:
            return "requires_released_bottle_with_residual_liquid"
        if np.max(np.abs(s.bottle_pos[:2] - RECOVERY[:2])) >= RECOVERY_HALF:
            return "bottle_outside_bin"
        self.ensure_safe_clear()
        if not self.grasp_side():
            return "bin_regrasp_failed"
        self.lift(0, 1.12)
        return "recovered_from_bin"
