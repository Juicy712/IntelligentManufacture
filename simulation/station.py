"""Single-arm bottle salvage station, registered with robosuite on import."""

from pathlib import Path
from xml.etree.ElementTree import SubElement

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string
from robosuite.utils.observables import Observable, sensor


TABLE_Z = 0.8
INFEED = np.array([-0.05, -0.13, TABLE_Z])
OPENER = np.array([-0.03, 0.075, 1.085])
DRAIN = np.array([-0.12, 0.20, TABLE_Z])
RECOVERY = np.array([0.078, -0.135, TABLE_Z])
DRAIN_HALF = 0.096
RECOVERY_HALF = 0.064
WORK_CENTER = np.array([-0.04, 0.045, 1.01])
WORK_RADIUS = np.array([0.24, 0.27, 0.20])
MAX_TILT = 2.15
TILT_AXIS = np.array([0, -1, 0])
DELIVERY_RADIUS = 0.035
CAP_SEAT = np.array([0, 0, 0.148])
CAP_CLEARANCE = 0.03
HAND_DOWN = Rotation.from_rotvec([np.pi, 0, 0])
OBS_KEYS = ("object", "robot0_eef_pos", "robot0_gripper_qpos")


def target_action(position, grip, tilt=0.0):
    """Encode world pose and jaw direction in the policy's normalized action space."""
    return np.clip(np.r_[(position - WORK_CENTER) / WORK_RADIUS, tilt / MAX_TILT, grip], -1, 1)


class BeerBottleStation(ManipulationEnv):
    def __init__(self, robots="Panda", seed=None, jitter=0.012, delivery_only=False,
                 use_object_obs=True, **kwargs):
        self.rng = np.random.default_rng(seed)
        self.jitter = jitter
        self.delivery_only = delivery_only
        self.use_object_obs = use_object_obs
        self.opened = False
        self.remaining = 1.0
        self.collected = 0.0
        self.delivered = False
        controller = load_composite_controller_config(controller="BASIC")
        right = controller["body_parts"]["right"]
        right.update(input_type="absolute", input_ref_frame="world")
        controller["body_parts"] = {"right": right}
        super().__init__(robots=robots, controller_configs=controller, initialization_noise=None,
                         hard_reset=False, control_freq=20, **kwargs)

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0].robot_model
        table_size = (0.75, 0.85, 0.05)
        robot.set_base_xpos(robot.base_xpos_offset["table"](table_size[0]))
        arena = TableArena(table_full_size=table_size, table_offset=(0, 0, TABLE_Z))
        arena.set_origin([0, 0, 0])
        camera = np.array([0.86, -0.79, 1.55])
        backward = camera - [-0.24, 0, 1.02]
        backward /= np.linalg.norm(backward)
        right = np.cross([0, 0, 1], backward)
        right /= np.linalg.norm(right)
        up = np.cross(backward, right)
        SubElement(arena.worldbody, "camera", name="station_view", pos=array_to_string(camera),
                   xyaxes=array_to_string(np.r_[right, up]), fovy="45")

        def box(name, pos, size, rgba, collision=False):
            SubElement(arena.worldbody, "geom", name=name, type="box", pos=array_to_string(pos),
                       size=array_to_string(size), rgba=rgba, group="1", contype=str(int(collision)),
                       conaffinity=str(int(collision)))

        box("infeed_marker", INFEED + [0, 0, 0.001], [0.059, 0.048, 0.001], "0.55 0.36 0.13 1")
        box("opener_mount", OPENER + [0.06, 0, -0.14], [0.012, 0.014, 0.14], "0.30 0.34 0.39 1")
        box("opener_head", OPENER + [0.033, 0, 0.01], [0.039, 0.02, 0.009], "0.66 0.68 0.72 1")
        for name, center, half, color in (
            ("drain", DRAIN, DRAIN_HALF, "0.12 0.38 0.60 1"),
            ("recovery", RECOVERY, RECOVERY_HALF, "0.18 0.50 0.28 1"),
        ):
            box(f"{name}_base", center + [0, 0, 0.001], [half, half, 0.001], color)
            for sign in (-1, 1):
                box(f"{name}_x_{sign}", center + [sign * half, 0, 0.017],
                    [0.004, half, 0.017], color, collision=True)
                box(f"{name}_y_{sign}", center + [0, sign * half, 0.017],
                    [half, 0.004, 0.017], color, collision=True)

        assets = Path(__file__).with_name("assets")
        self.bottle = MujocoXMLObject(str(assets / "bottle.xml"),
                                      name="bottle", obj_type="all", duplicate_collision_geoms=True)
        self.cap = MujocoXMLObject(str(assets / "crown_cap.xml"),
                                  name="crown_cap", joints=[{"type": "free", "damping": "0.00001"}],
                                  obj_type="all", duplicate_collision_geoms=True)
        nominal_infeed = INFEED + [0, 0, 0.002]
        self.bottle.get_obj().set("pos", array_to_string(nominal_infeed))
        self.cap.get_obj().set("pos", array_to_string(nominal_infeed + CAP_SEAT))
        self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[robot],
                                      mujoco_objects=[self.bottle, self.cap])
        SubElement(self.model.equality, "weld", name="cap_seal", body1=self.bottle.root_body,
                   body2=self.cap.root_body, relpose=array_to_string(np.r_[CAP_SEAT, [1, 0, 0, 0]]),
                   solref="0.01 1")
        hand = self.robots[0].gripper["right"].important_sites["grip_site"]
        SubElement(self.model.equality, "weld", name="hold_during_processing", body1=f"{hand.removesuffix('grip_site')}eef",
                   body2=self.bottle.root_body, active="false", solref="0.02 1")

    def _setup_references(self):
        self.cap_seal_id = mujoco.mj_name2id(self.sim.model._model, mujoco.mjtObj.mjOBJ_EQUALITY, "cap_seal")
        # A saved demonstration can load a scene from before the cap was a separate object.
        self.model.mujoco_objects = [self.bottle, self.cap] if self.cap_seal_id >= 0 else [self.bottle]
        super()._setup_references()
        self.bottle_id = self.sim.model.body_name2id(self.bottle.root_body)
        self.mouth_id = self.sim.model.site_name2id("bottle_mouth")
        if self.cap_seal_id >= 0:
            self.cap_body_id = self.sim.model.body_name2id(self.cap.root_body)
        else:
            # Older demonstration XMLs have a visual cap on the bottle body.
            self.legacy_cap_geom_id = self.sim.model.geom_name2id("bottle_cap")
        self.hold_id = mujoco.mj_name2id(self.sim.model._model, mujoco.mjtObj.mjOBJ_EQUALITY,
                                        "hold_during_processing")
        self.hand_id = self.sim.model.site_bodyid[self.robots[0].eef_site_id["right"]]

    def _reset_internal(self):
        super()._reset_internal()
        self.opened = self.delivered = False
        self.remaining, self.collected = 1.0, 0.0
        if self.cap_seal_id >= 0:
            self.sim.data.eq_active[self.cap_seal_id] = True
        else:
            self.sim.model.geom_rgba[self.legacy_cap_geom_id, 3] = 1.0
        if not self.deterministic_reset:
            position = INFEED + np.r_[self.rng.uniform(-self.jitter, self.jitter, 2), 0.002]
            self.sim.data.set_joint_qpos(self.bottle.joints[0], np.r_[position, [1, 0, 0, 0]])
            if self.cap_seal_id >= 0:
                self.sim.data.set_joint_qpos(self.cap.joints[0], np.r_[position + CAP_SEAT, [1, 0, 0, 0]])

    @property
    def bottle_pos(self):
        return self.sim.data.body_xpos[self.bottle_id].copy()

    @property
    def mouth(self):
        return self.sim.data.site_xpos[self.mouth_id].copy()

    @property
    def hand_pos(self):
        return self.sim.data.site_xpos[self.robots[0].eef_site_id["right"]].copy()

    @property
    def upright(self):
        return float(self.sim.data.body_xmat[self.bottle_id].reshape(3, 3)[2, 2])

    @property
    def grasped(self):
        return bool(self.sim.data.eq_active[self.hold_id]) or self._check_grasp(self.robots[0].gripper, self.bottle)

    def _setup_observables(self):
        observables = super()._setup_observables()
        if self.use_object_obs:
            @sensor(modality="object")
            def bottle_state(_):
                return np.r_[self.bottle_pos, self.mouth - OPENER, self.upright,
                             self.grasped, self.delivered, self.opened, self.remaining]

            observables["bottle_state"] = Observable(name="bottle_state", sensor=bottle_state,
                                                     sampling_rate=self.control_freq)
        return observables

    def _post_action(self, action):
        # The release condition and liquid transfer are geometric proxies.
        mouth = self.mouth
        grasped = self.grasped
        if grasped and self.upright > 0.92 and np.linalg.norm(mouth - OPENER) <= DELIVERY_RADIUS:
            self.delivered = True
        if self.delivered and grasped and not self.opened:
            if np.linalg.norm(mouth - OPENER) <= 0.04 and 0.69 < self.upright < 0.94:
                if self.cap_seal_id >= 0:
                    self.sim.data.eq_active[self.cap_seal_id] = False
                else:
                    self.opened = True
                    self.sim.model.geom_rgba[self.legacy_cap_geom_id, 3] = 0.0
        if self.cap_seal_id >= 0 and not self.opened and not self.sim.data.eq_active[self.cap_seal_id]:
            self.opened = bool(np.linalg.norm(self.sim.data.body_xpos[self.cap_body_id] - mouth) >= CAP_CLEARANCE)
        if self.opened and grasped and self.remaining > 0 and self.upright < -0.20 and mouth[2] > TABLE_Z:
            volume = min(0.04, self.remaining)
            self.remaining -= volume
            if np.max(np.abs(mouth[:2] - DRAIN[:2])) <= DRAIN_HALF - 0.008:
                self.collected += volume
        return super()._post_action(action)

    def recovered(self):
        position = self.bottle_pos
        return (not self.grasped and self.upright > 0.80
                and np.max(np.abs(position[:2] - RECOVERY[:2])) < RECOVERY_HALF - 0.027
                and np.max(np.abs(self.mouth[:2] - RECOVERY[:2])) < RECOVERY_HALF - 0.016
                and abs(position[2] - TABLE_Z) < 0.012
                and np.linalg.norm(self.sim.data.get_body_xvelp(self.bottle.root_body)) < 0.025)

    def _check_success(self):
        if self.delivery_only:
            return self.delivered
        return self.opened and self.collected >= 0.95 and self.recovered()

    def reward(self, action=None):
        return float(self._check_success())

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (5,) or not np.all(np.isfinite(action)):
            raise ValueError("expected five finite action components (x, y, z, tilt, grip)")
        action = np.clip(action, -1, 1)
        held = self.sim.data.eq_active[self.hold_id]
        if held and action[4] < 0:
            self.sim.data.eq_active[self.hold_id] = False
        elif (not held and self.delivered and not self.delivery_only and self.grasped
              and action[4] > 0 and abs(action[3]) > 0.02):
            # Keep the measured grasp transform during processing. Pickup relies on bilateral contact.
            hand_rotation = Rotation.from_matrix(self.sim.data.body_xmat[self.hand_id].reshape(3, 3))
            bottle_rotation = Rotation.from_matrix(self.sim.data.body_xmat[self.bottle_id].reshape(3, 3))
            relative_pos = hand_rotation.inv().apply(self.bottle_pos - self.sim.data.body_xpos[self.hand_id])
            relative_quat = np.roll((hand_rotation.inv() * bottle_rotation).as_quat(), 1)
            self.sim.model.eq_data[self.hold_id, 3:10] = np.r_[relative_pos, relative_quat]
            self.sim.data.eq_active[self.hold_id] = True
        position = WORK_CENTER + WORK_RADIUS * action[:3]
        tilt = 0.0 if self.delivery_only else MAX_TILT * action[3]
        orientation = Rotation.from_rotvec(tilt * TILT_AXIS) * HAND_DOWN
        return super().step(np.r_[position, orientation.as_rotvec(), action[4]])

    @property
    def action_spec(self):
        return -np.ones(5), np.ones(5)
