"""Isolated preview of a post-free, auto-drop, concurrent dual-arm V11 simple workflow.

This module leaves all production station/demo/training modules untouched so it can be
tested safely alongside active training runs.
"""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .dual_arm_demo import HAND_DOWN, OPENER_DOWN, PARK1, PARK2, SIDE_GRIP, StationScript
from .dual_arm_station import DualArmBottleStation, FIXTURE, POOL, V11_RESET_POST
from .pipeline import Video
from .station import RECOVERY

AUTO_DROP_CLEARANCE_XY = 0.22


class PostFreeSimpleStation(DualArmBottleStation):
    """Simple V11 station without the reset post: cap drops automatically once carried aside."""

    def __init__(self, **kwargs):
        kwargs.setdefault("v11_simple", True)
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()
        # Remove the brown reset post from the table.
        for parent in self.model.worldbody.iter():
            for child in list(parent):
                if child.tag == "geom" and child.get("name") == V11_RESET_POST:
                    parent.remove(child)
        # Hide and disable collision on the unused side release lever/lug for a cleaner look.
        opener = self.robots[self.cap_arm].gripper["right"]
        unused = {
            opener.correct_naming("release_lever"),
            opener.correct_naming("release_lug"),
        }
        for geom in self.model.worldbody.iter("geom"):
            if geom.get("name") in unused:
                geom.set("rgba", "0 0 0 0")
                geom.set("contype", "0")
                geom.set("conaffinity", "0")

    def _update_simple_opening(self):
        eq = self.sim.data.eq_active
        if eq[self.cap_hold]:
            lateral_dist = float(np.linalg.norm(self.hand_pos(self.cap_arm)[:2] - FIXTURE[:2]))
            if self.opened and lateral_dist >= AUTO_DROP_CLEARANCE_XY:
                eq[self.cap_hold] = False
            return
        super()._update_simple_opening()


class ConcurrentStationScript(StationScript):
    """Scripted dual-arm workflow with safe concurrent overlaps and no reset-post bump."""

    def _plan_move(self, arm, start_pos, start_rot, target, rotation=None, settle=10, smooth_speed=None):
        if rotation is None:
            rotation = start_rot
        angle = (start_rot.inv() * rotation).magnitude()
        distance = np.linalg.norm(target - start_pos)
        if smooth_speed is None:
            steps = max(1, int(np.ceil(distance / 0.010)), int(np.ceil(angle / 0.075)))
        else:
            seconds = 1.875 * max(distance / smooth_speed, angle / 1.2)
            steps = max(1, int(np.ceil(seconds * self.station.control_freq)))
        phases = np.linspace(0, 1, steps + 1)[1:]
        if smooth_speed is not None:
            phases = phases**3 * (10 - 15 * phases + 6 * phases**2)
        rotations = Slerp([0, 1], Rotation.concatenate([start_rot, rotation]))(phases)
        waypoints = [(start_pos + alpha * (target - start_pos), rot) for alpha, rot in zip(phases, rotations)]
        for _ in range(settle):
            waypoints.append((target.copy(), rotation))
        return waypoints

    def _chain_moves(self, arm, segments):
        pos = self.positions[arm].copy()
        rot = self.orientations[arm]
        traj = []
        for target, rotation, settle, smooth_speed in segments:
            seg = self._plan_move(arm, pos, rot, target, rotation=rotation, settle=settle, smooth_speed=smooth_speed)
            traj.extend(seg)
            if seg:
                pos, rot = seg[-1]
        return traj

    def run_dual_trajectories(self, traj0=None, traj1=None):
        n0 = len(traj0) if traj0 else 0
        n1 = len(traj1) if traj1 else 0
        for i in range(max(n0, n1)):
            if traj0 and i < n0:
                self.positions[0], self.orientations[0] = traj0[i]
            if traj1 and i < n1:
                self.positions[1], self.orientations[1] = traj1[i]
            self.tick()

    def run(self):
        s = self.station
        arm1 = s.cap_arm

        # Overlap 0: Arm 1 parks while Arm 0 moves directly above the bottle on the infeed pad.
        self.phase = "feed"
        init_bottle = s.bottle_pos.copy()
        pickup = init_bottle + [0, 0, 0.132]
        traj0 = self._chain_moves(0, [
            (pickup + [0, 0, 0.085], HAND_DOWN, 6, None),
            (pickup, HAND_DOWN, 4, 0.14),
        ])
        traj1 = self._chain_moves(arm1, [
            (PARK2, OPENER_DOWN, 4, None),
        ])
        self.run_dual_trajectories(traj0, traj1)

        self.align(0, pickup, lambda: s.hand_pos(0), tolerance=0.002, steps=40, max_step=0.002)
        self.pre_grasp_bottle_shift_mm = round(1e3 * float(np.linalg.norm(s.bottle_pos - init_bottle)), 3)
        self.grips[0] = 0.35
        for _ in range(30):
            self.tick()
            if bool(s.sim.data.eq_active[s.arm_hold]):
                break
        self.wait(3)
        self.grasp_upright = round(float(s.upright), 5)
        if not bool(s.sim.data.eq_active[s.arm_hold]):
            return "initial_grasp"

        self.move(0, np.r_[s.hand_pos(0)[:2], 1.09], smooth_speed=0.14, settle=2)
        self.move(0, np.r_[FIXTURE[:2], 1.10], settle=12)
        target = FIXTURE + [0, 0, 0.005]
        if not self.align(0, target, lambda: s.bottle_pos, tolerance=0.003, steps=100):
            return "fixture_placement"
        self.grips[0] = -1
        self.wait(14)
        if not s.fixture_loaded:
            return "fixture_lock"

        # Overlap 1: As Arm 0 lifts up and retreats to PARK1, Arm 1 moves in above the cap.
        self.phase = "open"
        seat = s.cap_pos
        cap_axis = s.cap_axis
        tilt, _ = Rotation.align_vectors(cap_axis, [0, 0, 1])
        opener_rot = tilt * self.orientations[arm1]
        approach = seat + 0.012 * cap_axis

        # Lift Arm 0 slightly first so it clears the bottle top before Arm 1 arrives above the cap.
        self.move(0, self.positions[0] + [0, 0, 0.075], settle=0)
        traj0 = self._chain_moves(0, [
            (PARK1, HAND_DOWN, 0, None),
        ])
        traj1 = self._chain_moves(arm1, [
            (seat + 0.07 * cap_axis, opener_rot, 4, None),
            (approach, opener_rot, 4, 0.06),
        ])
        self.run_dual_trajectories(traj0, traj1)

        # Press and lift to open the bottle (zero settle at top of lift to prevent DP hover traps).
        self.move(arm1, seat + 0.001 * cap_axis, smooth_speed=0.025, settle=2)
        if s.press_height is None:
            return "v11_press"
        self.move(arm1, seat + 0.065 * cap_axis, smooth_speed=0.05, settle=0)
        if not s.opened:
            return "v11_lift"

        # Overlap 2: Arm 1 carries the cap aside to PARK2 (auto-dropping on the way)
        # while Arm 0 simultaneously rotates to SIDE_GRIP and approaches the bottle from the left!
        self.phase = "recover"
        side_pickup = s.bottle_pos + [0, 0, 0.069]
        pregrasp = side_pickup - [0.080, 0, 0]
        traj1 = self._chain_moves(arm1, [
            (PARK2, OPENER_DOWN, 2, 0.14),
        ])
        traj0 = self._chain_moves(0, [
            (pregrasp + [0, 0, 0.115], SIDE_GRIP, 0, 0.16),
            (pregrasp, SIDE_GRIP, 0, 0.15),
        ])
        self.run_dual_trajectories(traj0, traj1)
        self.cap_dropped = not bool(s.sim.data.eq_active[s.cap_hold])
        if not self.cap_dropped:
            return "v11_cap_drop"

        # Finish side grasp, pour, and trash placement (trimmed redundant stationary waits).
        self.align(0, pregrasp, lambda: s.hand_pos(0), tolerance=0.005, steps=60, max_step=0.004)
        self.move(0, self.positions[0] + (side_pickup - s.hand_pos(0)), smooth_speed=0.065, settle=0)
        if not self.align(0, side_pickup, lambda: s.hand_pos(0), tolerance=0.004, steps=80, max_step=0.001):
            return "bottle_retrieval"
        self.wait(4)
        for command in np.linspace(0.05, 0.25, 5):
            self.grips[0] = command
            self.tick()
        for _ in range(34):
            self.tick()
            if s.retrieved:
                break
        self.wait(4)
        if not (s.retrieved and abs(s.hand_rotation(0).as_matrix()[2, 2]) < 0.20):
            return "bottle_retrieval"

        self.move(0, np.r_[self.positions[0][:2], 1.12], smooth_speed=0.07, settle=4)
        if not self.pour():
            return "drain"

        self.move(0, np.r_[RECOVERY[:2], 1.09], settle=4)
        target = RECOVERY + [0, 0, 0.006]
        if not self.align(0, target, lambda: s.bottle_pos, tolerance=0.005, steps=100):
            return "trash_placement"
        self.wait(3)
        self.grips[0] = -1
        self.wait(4)
        self.move(0, self.positions[0] + [-0.075, 0, 0.040], settle=15)
        return None if s._check_success() else "trash_settle"

    def pour(self):
        s = self.station
        hand_rotation = s.hand_rotation(0)
        mouth_local = hand_rotation.inv().apply(s.mouth - s.hand_pos(0))
        mouth_goal = POOL + [0, 0.01, 0.31]
        self.move(0, mouth_goal - SIDE_GRIP.apply(mouth_local), settle=8)
        for angle in np.linspace(0, -2.16, 37)[1:]:
            rotation = Rotation.from_rotvec([angle, 0, 0]) * SIDE_GRIP
            self.move(0, mouth_goal - rotation.apply(mouth_local), rotation=rotation, settle=1)
        self.wait(45)
        if s.collected < 0.95:
            return False
        self.move(0, mouth_goal - SIDE_GRIP.apply(mouth_local), rotation=SIDE_GRIP, settle=6)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--jitter", type=float, default=0.004)
    parser.add_argument("--video", type=Path, default=Path("outputs/beer_station/v11_simple_concurrent/preview_workflow.mp4"))
    parser.add_argument("--camera", choices=("station_view", "opener_view", "robot0_eye_in_hand", "robot1_eye_in_hand"),
                        default="station_view")
    args = parser.parse_args()

    station = PostFreeSimpleStation(
        seed=args.seed, jitter=args.jitter,
        has_renderer=False, has_offscreen_renderer=False,
        use_camera_obs=False, ignore_done=True,
    )
    try:
        station.reset()
        with Video(args.video, station, camera=args.camera) if args.video else nullcontext() as video:
            if video:
                video.capture()
            script = ConcurrentStationScript(station, video)
            failed_stage = script.run()
        result = dict(
            seed=args.seed,
            jitter_m=args.jitter,
            steps=script.steps,
            duration_s=round(script.steps / 20.0, 2),
            pre_grasp_bottle_shift_mm=getattr(script, "pre_grasp_bottle_shift_mm", None),
            grasp_upright=getattr(script, "grasp_upright", None),
            fixture_loaded=bool(station.fixture_loaded),
            opened=bool(station.opened),
            cap_dropped=bool(script.cap_dropped),
            retrieved=bool(station.retrieved),
            collected=round(station.collected, 4),
            in_trash=bool(station.in_trash()),
            failed_stage=failed_stage,
            success=failed_stage is None,
            video=str(args.video),
        )
        print(json.dumps(result, ensure_ascii=False))
        if failed_stage:
            raise SystemExit(1)
    finally:
        station.close()


if __name__ == "__main__":
    main()
