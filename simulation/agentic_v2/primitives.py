"""Recovery motions for the observation-driven agent."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..agentic.primitives import RecoveryScript
from ..agentic.state import holding_bottle
from ..dual_arm_demo import HAND_DOWN, PARK1, SIDE_GRIP
from ..station import RECOVERY


class RobotUseScript(RecoveryScript):
    def place_in_bin(self):
        station = self.station
        if station.collected < 0.95:
            return "requires_at_least_95_percent_liquid_recovery"
        if station.in_trash():
            self.wait(10)
            return "bin_settle"
        if not holding_bottle(station):
            return "requires_held_bottle"

        self.ensure_safe_clear()
        # Correct the bottle axis as well as the wrist: a grasp inherited
        # from the policy can be skewed even at the nominal side-grip pose.
        wrist = station.hand_rotation(0)
        axis = station.mouth - station.bottle_pos
        side_axis = (SIDE_GRIP * wrist.inv()).apply(axis / np.linalg.norm(axis))
        correction, _ = Rotation.align_vectors([0, 0, 1], side_axis)
        upright_grip = correction * SIDE_GRIP
        if station.upright < 0.985 or (wrist.inv() * upright_grip).magnitude() > 0.08:
            self.move(0, self.positions[0], rotation=upright_grip, smooth_speed=0.18, settle=10)
        if station.upright < 0.97:
            return "bin_alignment_failed"

        # Bias the drop inward from the left wall. Stop just above the
        # floor, then open the fingers before crossing back over the rim.
        target = RECOVERY + [0.016, 0, 0.008]
        wrist_offset = station.hand_pos(0) - station.bottle_pos
        approach = target + wrist_offset
        approach[2] = max(approach[2] + 0.065, 1.06)
        self.move(0, approach, settle=8)
        if not self.align(0, target, lambda: station.bottle_pos, tolerance=0.004, steps=100,
                          max_step=0.004):
            return "bin_alignment_failed"
        self.wait(6)
        self.positions[0] = station.hand_pos(0)
        self.grips[0] = -1.0
        self.wait(10)
        self.move(0, self.positions[0] + [0, 0, 0.065], smooth_speed=0.15, settle=5)
        self.move(0, self.positions[0] + [-0.075, 0, 0], settle=15)
        return "placed" if station.in_trash() else "bin_settle_failed"

    def park_arms(self):
        self.ensure_safe_clear()
        # Keep the current grasp and orientation if an arm is carrying a bottle.
        rotation = self.orientations[0] if holding_bottle(self.station) else HAND_DOWN
        self.move(0, PARK1, rotation=rotation, smooth_speed=0.18, settle=5)
        return "parked"
