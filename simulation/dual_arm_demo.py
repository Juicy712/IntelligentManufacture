"""Run the scripted bottle workflow with one or two arms and optionally record a replay."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .dual_arm_station import DualArmBottleStation, FIXTURE, POOL, V11_RESET_POSITION
from .pipeline import Video
from .station import HAND_DOWN, RECOVERY

CAP_GRIP_Z = -0.004
PARK1 = np.array([-0.19, -0.235, 1.13])
PARK2 = np.array([0.23, 0.23, 1.13])
# Horizontal approach with the wrist rolled over and a small yaw to stay off the joint stop.
SIDE_GRIP = Rotation.from_euler("z", 12, degrees=True) * Rotation.from_matrix(
    [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
)
OPENER_DOWN = Rotation.from_rotvec([0, 0, np.pi]) * HAND_DOWN


class StationScript:
    def __init__(self, station, video=None):
        self.station = station
        self.video = video
        self.positions = np.stack([station.hand_pos(arm) for arm in range(len(station.robots))])
        self.grips = np.full(len(station.robots), -1.0)
        self.orientations = [HAND_DOWN, OPENER_DOWN]
        self.cap_dropped = False
        self.steps = 0
        self.phase = "setup"

    def action(self):
        action = []
        for arm, robot in enumerate(self.station.robots):
            action.extend(np.r_[self.positions[arm], self.orientations[arm].as_rotvec()])
            if robot.gripper["right"].dof:
                action.append(self.grips[arm])
        return action

    def tick(self):
        self.station.step(self.action())
        self.steps += 1
        if self.video:
            self.video.capture()

    def wait(self, count):
        for _ in range(count):
            self.tick()

    def move(self, arm, target, rotation=None, settle=10, smooth_speed=None):
        start = self.positions[arm].copy()
        start_rotation = self.orientations[arm]
        if rotation is None:
            rotation = start_rotation
        angle = (start_rotation.inv() * rotation).magnitude()
        distance = np.linalg.norm(target - start)
        if smooth_speed is None:
            steps = max(1, int(np.ceil(distance / 0.010)), int(np.ceil(angle / 0.075)))
        else:
            # The quintic blend's peak slope is 1.875. Size the motion for that speed.
            seconds = 1.875 * max(distance / smooth_speed, angle / 1.2)
            steps = max(1, int(np.ceil(seconds * self.station.control_freq)))
        phases = np.linspace(0, 1, steps + 1)[1:]
        if smooth_speed is not None:
            phases = phases**3 * (10 - 15 * phases + 6 * phases**2)
        rotations = Slerp([0, 1], Rotation.concatenate([start_rotation, rotation]))(phases)
        for alpha, orientation in zip(phases, rotations):
            self.positions[arm] = start + alpha * (target - start)
            self.orientations[arm] = orientation
            self.tick()
        self.wait(settle)

    def align(self, arm, target, measured, tolerance=0.005, steps=50, max_step=0.006):
        for _ in range(steps):
            error = target - measured()
            if np.max(np.abs(error)) < tolerance:
                return True
            self.positions[arm] += np.clip(0.18 * error, -max_step, max_step)
            self.tick()
        return False

    def grasp_bottle(self):
        s = self.station
        pickup = s.bottle_pos + [0, 0, 0.120]
        self.move(0, pickup + [0, 0, 0.075], settle=8)
        self.move(0, pickup, settle=10)
        self.align(0, pickup, lambda: s.hand_pos(0), tolerance=0.007, steps=18)
        self.grips[0] = 1
        self.wait(16)
        return bool(s.sim.data.eq_active[s.arm_hold])

    def grasp_bottle_from_side(self):
        s = self.station
        pickup = s.bottle_pos + [0, 0, 0.069]
        pregrasp = pickup - [0.080, 0, 0]
        self.move(0, pregrasp + [0, 0, 0.115], rotation=SIDE_GRIP, smooth_speed=0.11)
        self.move(0, pregrasp, smooth_speed=0.07)
        self.align(0, pregrasp, lambda: s.hand_pos(0), tolerance=0.005, steps=80, max_step=0.002)
        self.move(0, self.positions[0] + (pickup - s.hand_pos(0)), smooth_speed=0.045)
        if not self.align(0, pickup, lambda: s.hand_pos(0), tolerance=0.004, steps=80, max_step=0.001):
            return False
        self.wait(6)
        for command in np.linspace(0.05, 0.25, 5):
            self.grips[0] = command
            self.tick()
        self.wait(34)
        return s.retrieved and abs(s.hand_rotation(0).as_matrix()[2, 2]) < 0.20

    def pour(self):
        s = self.station
        hand_rotation = s.hand_rotation(0)
        mouth_local = hand_rotation.inv().apply(s.mouth - s.hand_pos(0))
        mouth_goal = POOL + [0, 0.01, 0.31]
        self.move(0, mouth_goal - SIDE_GRIP.apply(mouth_local), settle=18)
        for angle in np.linspace(0, -2.16, 37)[1:]:
            rotation = Rotation.from_rotvec([angle, 0, 0]) * SIDE_GRIP
            self.move(0, mouth_goal - rotation.apply(mouth_local), rotation=rotation, settle=1)
        self.wait(45)
        if s.collected < 0.95:
            return False
        self.move(0, mouth_goal - SIDE_GRIP.apply(mouth_local), rotation=SIDE_GRIP, settle=20)
        return True

    def open_with_v11(self):
        s = self.station
        arm = s.cap_arm
        seat = s.cap_pos
        cap_axis = s.cap_axis
        tilt, _ = Rotation.align_vectors(cap_axis, [0, 0, 1])
        self.move(arm, seat + 0.07 * cap_axis, rotation=tilt * self.orientations[arm])
        approach = seat + 0.012 * cap_axis if s.v11_passive else seat
        self.move(arm, approach, smooth_speed=0.06)
        if not s.v11_simple and not self.align(arm, approach, lambda: s.hand_pos(arm),
                                               tolerance=0.0005, steps=85, max_step=0.001):
            return "v11_alignment"
        if s.v11_simple:
            self.move(arm, seat + 0.001 * cap_axis, smooth_speed=0.025, settle=4)
            if s.press_height is None:
                return "v11_press"
        elif s.v11_passive:
            self.move(arm, seat - 0.001 * cap_axis, smooth_speed=0.02, settle=8)
            if not s.sim.data.eq_active[s.press_latch]:
                return "v11_press_latch"
        else:
            for command in np.linspace(-1, 1, 25)[1:]:
                self.grips[arm] = command
                self.tick()
            self.wait(14)
            if not s.cap_grasped:
                return "v11_unlatch"
        lift_origin = seat if s.v11_passive else self.positions[arm]
        self.move(arm, lift_origin + 0.065 * cap_axis, smooth_speed=0.05)
        if not s.opened:
            return "v11_lift"
        return None

    def open_with_jaws(self):
        s = self.station
        arm = s.cap_arm
        approach = s.cap_pos + [0, 0, CAP_GRIP_Z]
        self.move(arm, approach + [0, 0, 0.07])
        self.move(arm, approach, settle=12)
        self.align(arm, approach, lambda: s.hand_pos(arm), tolerance=0.003, steps=50)
        self.grips[arm] = 1
        self.wait(18)
        if not s.cap_grasped:
            return "cap_grasp"
        for _ in range(32):
            self.positions[arm, 2] += 0.0025
            self.tick()
            if not s.sim.data.eq_active[s.cap_seal]:
                break
        self.move(arm, self.positions[arm] + [0, 0, 0.055], settle=12)
        return None if s.opened else "cap_pull"

    def start_feed(self):
        if self.station.cap_arm:
            self.move(self.station.cap_arm, PARK2)
        self.wait(4)
        self.phase = "feed"

    def _plan_move(self, start_pos, start_rot, target, rotation=None, settle=10, smooth_speed=None):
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
            seg = self._plan_move(pos, rot, target, rotation=rotation, settle=settle, smooth_speed=smooth_speed)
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

    def _run_v11_concurrent(self):
        s = self.station
        arm1 = s.cap_arm

        # Overlap 0: Arm 1 parks while Arm 0 moves directly above the bottle on the infeed pad.
        self.phase = "feed"
        pickup = s.bottle_pos + [0, 0, 0.132]
        traj0 = self._chain_moves(0, [
            (pickup + [0, 0, 0.085], HAND_DOWN, 6, None),
            (pickup, HAND_DOWN, 4, 0.14),
        ])
        traj1 = self._chain_moves(arm1, [
            (PARK2, OPENER_DOWN, 4, None),
        ])
        self.run_dual_trajectories(traj0, traj1)

        self.align(0, pickup, lambda: s.hand_pos(0), tolerance=0.002, steps=40, max_step=0.002)
        self.grips[0] = 0.35
        for _ in range(30):
            self.tick()
            if bool(s.sim.data.eq_active[s.arm_hold]):
                break
        self.wait(3)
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

        self.move(0, self.positions[0] + [0, 0, 0.075], settle=0)
        traj0 = self._chain_moves(0, [
            (PARK1, HAND_DOWN, 0, None),
        ])
        traj1 = self._chain_moves(arm1, [
            (seat + 0.07 * cap_axis, opener_rot, 4, None),
            (approach, opener_rot, 4, 0.06),
        ])
        self.run_dual_trajectories(traj0, traj1)

        # Press and lift with zero settle at top to prevent DP hover traps.
        self.move(arm1, seat + 0.001 * cap_axis, smooth_speed=0.025, settle=2)
        if s.press_height is None:
            return "v11_press"
        self.move(arm1, seat + 0.065 * cap_axis, smooth_speed=0.05, settle=0)
        if not s.opened:
            return "v11_lift"

        # Overlap 2: Arm 1 carries the cap aside to PARK2 (auto-dropping on the way)
        # while Arm 0 simultaneously rotates to SIDE_GRIP and approaches the bottle from the left.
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
        hand_rotation = s.hand_rotation(0)
        mouth_local = hand_rotation.inv().apply(s.mouth - s.hand_pos(0))
        mouth_goal = POOL + [0, 0.01, 0.31]
        self.move(0, mouth_goal - SIDE_GRIP.apply(mouth_local), settle=8)
        for angle in np.linspace(0, -2.16, 37)[1:]:
            rotation = Rotation.from_rotvec([angle, 0, 0]) * SIDE_GRIP
            self.move(0, mouth_goal - rotation.apply(mouth_local), rotation=rotation, settle=1)
        self.wait(45)
        if s.collected < 0.95:
            return "drain"
        self.move(0, mouth_goal - SIDE_GRIP.apply(mouth_local), rotation=SIDE_GRIP, settle=6)

        self.move(0, np.r_[RECOVERY[:2], 1.09], settle=4)
        target = RECOVERY + [0, 0, 0.006]
        if not self.align(0, target, lambda: s.bottle_pos, tolerance=0.005, steps=100):
            return "trash_placement"
        self.wait(3)
        self.grips[0] = -1
        self.wait(4)
        self.move(0, self.positions[0] + [-0.075, 0, 0.040], settle=15)
        return None if s._check_success() else "trash_settle"

    def run(self):
        s = self.station
        if s.v11_concurrent:
            return self._run_v11_concurrent()
        self.start_feed()
        if not self.grasp_bottle():
            return "initial_grasp"

        self.move(0, np.r_[s.hand_pos(0)[:2], 1.09])
        self.move(0, np.r_[FIXTURE[:2], 1.10], settle=14)
        target = FIXTURE + [0, 0, 0.005]
        if not self.align(0, target, lambda: s.bottle_pos, tolerance=0.003, steps=100):
            return "fixture_placement"
        self.grips[0] = -1
        self.wait(14)
        if not s.fixture_loaded:
            return "fixture_lock"
        self.move(0, self.positions[0] + [0, 0, 0.075])
        if s.cap_arm:
            self.move(0, PARK1)
        return self.finish_after_feed()

    def finish_after_feed(self):
        s = self.station
        cap_arm = s.cap_arm
        self.phase = "open"
        failed_stage = self.open_with_v11() if s.v11 else self.open_with_jaws()
        if failed_stage:
            return failed_stage
        if cap_arm:
            if s.v11:
                reset_rotation = OPENER_DOWN if s.v11_passive else None
                self.move(cap_arm, PARK2, rotation=reset_rotation, smooth_speed=0.12)
                if s.v11_simple:
                    retained = s.sim.data.eq_active[s.cap_hold]
                else:
                    retained = np.linalg.norm(s.cap_pos - s.hand_pos(cap_arm)) <= 0.012
                if not retained:
                    return "v11_cap_retention"
                if s.v11_passive:
                    self.move(cap_arm, V11_RESET_POSITION, smooth_speed=0.05)
                else:
                    self.grips[cap_arm] = -1
                self.wait(20)
                if not s.v11_simple and not s.v11_returned():
                    return "v11_return"
                if s.v11_simple:
                    self.cap_dropped = not s.sim.data.eq_active[s.cap_hold]
                else:
                    self.cap_dropped = bool(np.linalg.norm(s.cap_pos - s.hand_pos(cap_arm)) >= 0.03)
                if not self.cap_dropped:
                    return "v11_cap_drop"
                if s.v11_passive:
                    self.move(cap_arm, PARK2, smooth_speed=0.05)
            else:
                self.move(cap_arm, PARK2)
        else:
            self.move(0, np.r_[RECOVERY[:2], 1.06])
            self.grips[0] = -1
            self.wait(16)
            self.move(0, PARK1)

        self.phase = "recover"
        if not self.grasp_bottle_from_side():
            return "bottle_retrieval"
        self.move(0, np.r_[self.positions[0][:2], 1.12], smooth_speed=0.07)
        if not self.pour():
            return "drain"

        self.move(0, np.r_[RECOVERY[:2], 1.09])
        target = RECOVERY + [0, 0, 0.006]
        if not self.align(0, target, lambda: s.bottle_pos, tolerance=0.005, steps=100):
            return "trash_placement"
        self.wait(5)
        self.grips[0] = -1
        self.wait(5)
        self.move(0, self.positions[0] + [-0.075, 0, 0.040], settle=35)
        return None if s._check_success() else "trash_settle"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--jitter", type=float, default=0.0)
    tools = parser.add_mutually_exclusive_group()
    tools.add_argument("--single-arm", action="store_true", help="use one arm for bottle and cap handling")
    tools.add_argument("--v11", action="store_true", help="fit the three-lever opener to the second arm")
    tools.add_argument("--v11-passive", action="store_true", help="fit the contact-triggered V11 opener")
    tools.add_argument("--v11-simple", action="store_true", help="simulate the align, press and lift sequence")
    tools.add_argument("--v11-concurrent", action="store_true",
                       help="post-free auto-drop simple opener with concurrent dual-arm motion")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--camera", choices=("station_view", "opener_view", "robot0_eye_in_hand", "robot1_eye_in_hand"),
                        default="station_view")
    args = parser.parse_args()
    if args.single_arm and args.camera == "robot1_eye_in_hand":
        parser.error("the second wrist camera requires two arms")
    station = DualArmBottleStation(seed=args.seed, jitter=args.jitter, single_arm=args.single_arm, v11=args.v11,
                                  v11_passive=args.v11_passive, v11_simple=args.v11_simple,
                                  v11_concurrent=args.v11_concurrent,
                                  has_renderer=False,
                                  has_offscreen_renderer=False, use_camera_obs=False, ignore_done=True)
    try:
        station.reset()
        with Video(args.video, station, camera=args.camera) if args.video else nullcontext() as video:
            if video:
                video.capture()
            script = StationScript(station, video)
            failed_stage = script.run()
        result = dict(arms=len(station.robots), fixture_loaded=bool(station.fixture_loaded),
                      cap_grasped=bool(station.cap_grasped), opened=bool(station.opened),
                      retrieved=bool(station.retrieved), collected=round(station.collected, 4),
                      in_trash=bool(station.in_trash()), steps=script.steps, failed_stage=failed_stage,
                      success=failed_stage is None)
        if station.v11_simple:
            result.update(opener="v11_concurrent" if station.v11_concurrent else "v11_simple",
                          action_dim=station.action_dim,
                          peak_press_mm=round(1e3 * station.peak_press_travel, 2),
                          opener_returned=bool(station.v11_returned()), cap_dropped=bool(script.cap_dropped))
        elif station.v11:
            result.update(opener="v11_passive" if station.v11_passive else "v11",
                          action_dim=station.action_dim, hook_contacts=station.max_hook_contacts,
                          release_angle_deg=round(np.rad2deg(station.release_angle), 2),
                          peak_press_mm=round(1e3 * station.peak_press_travel, 2),
                          opener_returned=bool(station.v11_returned()), cap_dropped=script.cap_dropped)
        if not station.v11_simple and (station.v11_passive or not station.v11):
            result["cap_pull_n"] = round(station.cap_pull_force, 3)
        print(json.dumps(result))
        if failed_stage:
            raise SystemExit(1)
    finally:
        station.close()


if __name__ == "__main__":
    main()
