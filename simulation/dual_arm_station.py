"""Two Panda arms, a bottle fixture, and a detachable crown cap."""

from pathlib import Path
from xml.etree.ElementTree import SubElement

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.grippers import PandaGripper, register_gripper
from robosuite.models.objects import MujocoXMLObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string

from .station import CAP_CLEARANCE, CAP_SEAT, INFEED, RECOVERY, RECOVERY_HALF, TABLE_Z
from .v11_opener import PassiveV11Opener, SimpleV11Opener, V11Opener

FIXTURE = np.array([0.028, 0.024, TABLE_Z + 0.021])
FIXTURE_INNER_WIDTH = 0.058
POOL = np.array([-0.145, 0.118, TABLE_Z])
POOL_HALF = 0.105
SEAL_PULL_N = 2.0
V11_RELEASE_ANGLE = np.deg2rad(13)
V11_LATCH_TRAVEL = 0.007
V11_RESET_POSITION = np.array([0.23, 0.23, 1.11])
V11_RESET_POST = "opener_reset_post"
V11_SIMPLE_OFFSET = 0.006
V11_SIMPLE_ALIGNMENT = np.cos(np.deg2rad(15))
V11_SIMPLE_PRESS_HEIGHT = 0.006
V11_SIMPLE_LIFT = 0.005
V11_SIMPLE_CLEARANCE = 0.012
V11_AUTO_DROP_CLEARANCE = 0.22
V11_RGB_CAMERAS = {
    "station_view": 96,
    "robot0_eye_in_hand": 160,
    "robot1_eye_in_hand": 160,
}


def v11_opener_kwargs(options):
    for name in ("v11_concurrent", "v11_simple", "v11_passive"):
        if options.get(name):
            return {name: True}
    return {}


def camera_axes(eye, target, up):
    backward = np.subtract(eye, target)
    backward /= np.linalg.norm(backward)
    right = np.cross(up, backward)
    right /= np.linalg.norm(right)
    return array_to_string(np.r_[right, np.cross(backward, right)])


@register_gripper
class RateControlledPandaGripper(PandaGripper):
    """Scale jaw-command increments with action magnitude, including slower closure."""

    def format_action(self, action):
        command, = action
        increment = self.speed * np.clip(command, -1.0, 1.0)
        self.current_action = np.clip(self.current_action + increment * np.array([-1.0, 1.0]), -1.0, 1.0)
        return self.current_action


class DualArmBottleStation(ManipulationEnv):
    def __init__(self, seed=13, jitter=0.0, single_arm=False, v11=False, v11_passive=False,
                 v11_simple=False, v11_concurrent=False, **kwargs):
        if (v11 or v11_passive or v11_simple or v11_concurrent) and single_arm:
            raise ValueError("the V11 opener requires a dedicated cap arm")
        self.rng = np.random.default_rng(seed)
        self.jitter = jitter
        self.cap_arm = 0 if single_arm else 1
        self.v11_concurrent = v11_concurrent
        self.v11_simple = v11_simple or v11_concurrent
        self.v11_passive = v11_passive or self.v11_simple
        self.v11 = v11 or self.v11_passive
        controller = load_composite_controller_config(controller="BASIC")
        right = controller["body_parts"]["right"]
        right.update(input_type="absolute", input_ref_frame="world")
        controller["body_parts"] = {"right": right}
        robots = ["Panda"] if single_arm else ["Panda", "Panda"]
        grippers = ["RateControlledPandaGripper", "default"][:len(robots)]
        if self.v11_simple:
            grippers[self.cap_arm] = SimpleV11Opener.__name__
        elif self.v11:
            grippers[self.cap_arm] = (PassiveV11Opener if v11_passive else V11Opener).__name__
        if self.v11:
            if kwargs.get("use_camera_obs", True):
                cameras = kwargs.setdefault("camera_names", list(V11_RGB_CAMERAS))
                if cameras is not None:
                    names = [cameras] if isinstance(cameras, str) else cameras
                    sizes = [V11_RGB_CAMERAS.get(name, 96) for name in names]
                    kwargs.setdefault("camera_heights", sizes)
                    kwargs.setdefault("camera_widths", sizes)
        super().__init__(robots=robots, env_configuration="opposed",
                         controller_configs=controller, initialization_noise=None,
                         gripper_types=grippers,
                         hard_reset=False, control_freq=20, seed=seed if self.v11_passive else None, **kwargs)

    def _load_model(self):
        super()._load_model()
        table_size = (0.75, 0.85, 0.05)
        robots = [robot.robot_model for robot in self.robots]
        arm1 = robots[0]
        base = np.array(arm1.base_xpos_offset["table"](table_size[0]))
        arm1.set_base_xpos(base)
        if self.cap_arm:
            robots[1].set_base_xpos(base * [-1, -1, 1] + [0, 0.12, 0])
            robots[1].set_base_ori(np.array([0, 0, np.pi]))
        if self.v11:
            self._aim_wrist_cameras(robots)
        arena = TableArena(table_full_size=table_size, table_offset=(0, 0, TABLE_Z))
        arena.set_origin([0, 0, 0])

        for name, eye, target, fovy in (
            ("station_view", [0.08, -1.48, 1.72], [0, 0, 1.02], "48"),
            ("opener_view", FIXTURE + [0.13, -0.31, 0.28], FIXTURE + [0, 0, 0.174], "33"),
        ):
            SubElement(arena.worldbody, "camera", name=name, pos=array_to_string(eye),
                       xyaxes=camera_axes(eye, target, [0, 0, 1]), fovy=fovy)

        def box(parent, name, pos, size, color, collision=True):
            SubElement(parent, "geom", name=name, type="box", pos=array_to_string(pos),
                       size=array_to_string(size), rgba=color, group="1",
                       contype=str(int(collision)), conaffinity=str(int(collision)))

        def walls(parent, name, center, half, height, color):
            for sign in (-1, 1):
                box(parent, f"{name}_x_{sign}", center + [sign * half, 0, height],
                    [0.004, half, height], color)
                box(parent, f"{name}_y_{sign}", center + [0, sign * half, height],
                    [half, 0.004, height], color)

        box(arena.worldbody, "infeed_marker", INFEED + [0, 0, 0.001], [0.045, 0.044, 0.001],
            "0.64 0.44 0.18 1", collision=False)
        for name, center, half, height, color in (
            ("drain", POOL, POOL_HALF, 0.029, "0.12 0.38 0.60 1"),
            ("trash", RECOVERY, RECOVERY_HALF, 0.022, "0.19 0.50 0.28 1"),
        ):
            box(arena.worldbody, f"{name}_floor", center + [0, 0, 0.001], [half, half, 0.001], color)
            walls(arena.worldbody, name, center, half, height, color)

        fixture = SubElement(arena.worldbody, "body", name="fixture", pos=array_to_string(FIXTURE))
        color = "0.35 0.37 0.4 1"
        guide_half = FIXTURE_INNER_WIDTH / 2 + 0.004
        box(fixture, "fixture_floor", [0, 0, -0.01], [guide_half + 0.006, guide_half + 0.006, 0.01], color)
        walls(fixture, "fixture", np.zeros(3), guide_half, 0.017, color)
        if self.v11_passive and not self.v11_concurrent:
            half_height = (V11_RESET_POSITION[2] + 0.002 - TABLE_Z) / 2
            center = np.r_[V11_RESET_POSITION[:2] + [PassiveV11Opener.lug_reach, 0], TABLE_Z + half_height]
            SubElement(arena.worldbody, "geom", name=V11_RESET_POST, type="cylinder",
                       pos=array_to_string(center), size=array_to_string([0.008, half_height]),
                       rgba="0.72 0.50 0.20 1", group="1", contype="1", conaffinity="1")

        assets = Path(__file__).with_name("assets")
        self.bottle = MujocoXMLObject(str(assets / "bottle.xml"), name="bottle")
        self.cap = MujocoXMLObject(str(assets / "crown_cap.xml"), name="crown_cap",
                                  joints=[{"type": "free", "damping": "0.00001"}])
        cap_shell = self.cap.get_obj().find("geom[@name='crown_cap_shell']")
        cap_shell.set("friction", "1.8 0.005 0.0001")
        if self.v11_passive:
            # The light cap transmits the load from the plunger and hooks while sealed.
            cap_shell.set("solref", "0.006 1")
        if self.v11:
            for obj, geom, size in ((self.bottle, "neck", "0.014 0.026"),
                                    (self.cap, "shell", "0.016 0.003")):
                for suffix in ("", "_visual"):
                    name = f"{obj.naming_prefix}{geom}{suffix}"
                    obj.get_obj().find(f"geom[@name='{name}']").set("size", size)
        initial = INFEED + [0, 0, 0.002]
        self.bottle.get_obj().set("pos", array_to_string(initial))
        self.cap.get_obj().set("pos", array_to_string(initial + CAP_SEAT))
        self.model = ManipulationTask(arena, robots, [self.bottle, self.cap])
        SubElement(self.model.equality, "weld", name="cap_seal", body1=self.bottle.root_body,
                   body2=self.cap.root_body, relpose=array_to_string(np.r_[CAP_SEAT, [1, 0, 0, 0]]),
                   solref="0.004 1" if self.v11_passive else "0.01 1")
        grip_site = self.robots[0].gripper["right"].important_sites["grip_site"]
        grip_body = f"{grip_site.removesuffix('grip_site')}eef"
        for name, body in (("arm1_bottle_hold", grip_body), ("fixture_lock", "fixture")):
            SubElement(self.model.equality, "weld", name=name, body1=body,
                       body2=self.bottle.root_body, active="false", solref="0.02 1")
        if self.v11_simple:
            cap_gripper = self.robots[self.cap_arm].gripper["right"]
            SubElement(self.model.equality, "weld", name="opener_cap_hold",
                       body1=cap_gripper.correct_naming("eef"), body2=self.cap.root_body,
                       active="false", solref="0.006 1")
            if self.v11_concurrent:
                unused = {
                    cap_gripper.correct_naming("release_lever"),
                    cap_gripper.correct_naming("release_lug"),
                }
                for geom in self.model.worldbody.iter("geom"):
                    if geom.get("name") in unused:
                        geom.set("rgba", "0 0 0 0")
                        geom.set("contype", "0")
                        geom.set("conaffinity", "0")

    def _aim_wrist_cameras(self, robots):
        # In each Panda hand frame, +Z points toward the tool. Offset the
        # view to see around the fingers and between the V11 lever groups.
        views = (
            ([0.078, 0, 0.049], [0, 0, 0.112], 68),
            ([0, 0.090, 0.042], [0, 0, 0.113], 63),
        )
        for robot, (eye, target, fovy) in zip(robots, views):
            name = robot.correct_naming("eye_in_hand")
            camera = robot.worldbody.find(f".//camera[@name='{name}']")
            del camera.attrib["quat"]
            camera.set("pos", array_to_string(eye))
            camera.set("xyaxes", camera_axes(eye, target, [0, 0, -1]))
            camera.set("fovy", str(fovy))

    def _setup_references(self):
        super()._setup_references()
        model = self.sim.model._model
        self.bottle_id = model.body(self.bottle.root_body).id
        self.bottle_shell = f"{self.bottle.naming_prefix}glass_body"
        self.fixture_clearance = FIXTURE_INNER_WIDTH / 2 - model.geom(self.bottle_shell).size[0]
        self.cap_id = model.body(self.cap.root_body).id
        self.cap_vertical_dof = model.joint(self.cap.joints[0]).dofadr[0] + 2
        self.mouth_id = model.site("bottle_mouth").id
        self.arm_hold = model.equality("arm1_bottle_hold").id
        self.fixture_lock = model.equality("fixture_lock").id
        self.cap_seal = model.equality("cap_seal").id
        if self.v11:
            opener = self.robots[self.cap_arm].gripper["right"]
            press, *hooks = opener.correct_naming([opener.press_joint, *opener.hook_joints])
            self.press_qpos = model.joint(press).qposadr[0]
            self.hook_qpos = [model.joint(name).qposadr[0] for name in hooks]
            self.hook_tips = opener.correct_naming(list(opener.hook_tips))
            if self.v11_passive:
                self.press_trigger = opener.correct_naming(opener.trigger)
                self.release_lug = opener.correct_naming(opener.release_lug)
            if self.v11_simple:
                self.cap_hold = model.equality("opener_cap_hold").id
            elif self.v11_passive:
                self.press_latch = model.equality(opener.correct_naming(opener.latch)).id

    def _reset_internal(self):
        super()._reset_internal()
        self.fixture_loaded = self.cap_grasped = self.opened = self.retrieved = False
        self.cap_pull_force = 0.0
        if self.v11:
            self.max_hook_contacts = 0
            self.release_angle = 0.0
            self.peak_press_travel = 0.0
        if self.v11_simple:
            self.press_height = None
            self.previous_opener_height = None
        self.remaining, self.collected = 1.0, 0.0
        if not self.deterministic_reset:
            initial = INFEED + np.r_[self.rng.uniform(-self.jitter, self.jitter, 2), 0.002]
            self.sim.data.set_joint_qpos(self.bottle.joints[0], np.r_[initial, [1, 0, 0, 0]])
            self.sim.data.set_joint_qpos(self.cap.joints[0], np.r_[initial + CAP_SEAT, [1, 0, 0, 0]])

    def hand_pos(self, arm):
        return self.sim.data.site_xpos[self.robots[arm].eef_site_id["right"]].copy()

    def hand_rotation(self, arm):
        site = self.robots[arm].eef_site_id["right"]
        return Rotation.from_matrix(self.sim.data.site_xmat[site].reshape(3, 3))

    @property
    def bottle_pos(self):
        return self.sim.data.body_xpos[self.bottle_id].copy()

    @property
    def cap_pos(self):
        return self.sim.data.body_xpos[self.cap_id].copy()

    @property
    def cap_axis(self):
        return self.sim.data.body_xmat[self.cap_id].reshape(3, 3)[:, 2].copy()

    @property
    def mouth(self):
        return self.sim.data.site_xpos[self.mouth_id].copy()

    @property
    def upright(self):
        return float(self.sim.data.body_xmat[self.bottle_id].reshape(3, 3)[2, 2])

    def _weld_at_current_pose(self, equality):
        model = self.sim.model._model
        data = self.sim.data._data
        parent, child = model.eq_obj1id[equality], model.eq_obj2id[equality]
        parent_rot = Rotation.from_matrix(data.xmat[parent].reshape(3, 3))
        child_rot = Rotation.from_matrix(data.xmat[child].reshape(3, 3))
        position = parent_rot.inv().apply(data.xpos[child] - data.xpos[parent])
        orientation = np.roll((parent_rot.inv() * child_rot).as_quat(), 1)
        model.eq_data[equality, 3:10] = np.r_[position, orientation]
        data.eq_active[equality] = True

    def _seal_tension(self):
        model = self.sim.model._model
        data = self.sim.data._data
        rows = ((data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                & (data.efc_id == self.cap_seal))
        force = np.zeros(model.nv)
        mujoco.mj_mulJacTVec(model, data, force, np.where(rows, data.efc_force, 0.0))
        # A downward seal reaction on the free cap opposes the gripper's upward pull.
        return max(0.0, -float(force[self.cap_vertical_dof]))

    def _try_v11_release(self):
        qpos = self.sim.data.qpos
        contacts = sum(self.check_contact(tip, self.cap) for tip in self.hook_tips)
        self.max_hook_contacts = max(self.max_hook_contacts, contacts)
        angle = float(np.min(qpos[self.hook_qpos]))
        if contacts == len(self.hook_tips) and angle >= V11_RELEASE_ANGLE:
            if self.v11_passive:
                if not self.sim.data.eq_active[self.press_latch]:
                    return
                tension = self._seal_tension()
                self.cap_pull_force = max(self.cap_pull_force, tension)
                if tension < SEAL_PULL_N:
                    return
            self.cap_grasped = True
            self.release_angle = angle
            self.sim.data.eq_active[self.cap_seal] = False

    def _update_passive_press(self):
        model, data = self.sim.model._model, self.sim.data._data
        eq = data.eq_active
        if eq[self.press_latch]:
            if self.check_contact(self.release_lug, V11_RESET_POST):
                eq[self.press_latch] = False
        elif (eq[self.fixture_lock] and eq[self.cap_seal] and data.qpos[self.press_qpos] >= V11_LATCH_TRAVEL
              and self.check_contact(self.press_trigger, self.cap)):
            model.eq_data[self.press_latch, 0] = data.qpos[self.press_qpos] - model.qpos0[self.press_qpos]
            eq[self.press_latch] = True

    def _update_simple_opening(self):
        eq = self.sim.data.eq_active
        if eq[self.cap_hold]:
            if self.v11_concurrent:
                if self.opened and np.linalg.norm(self.hand_pos(self.cap_arm)[:2] - FIXTURE[:2]) >= V11_AUTO_DROP_CLEARANCE:
                    eq[self.cap_hold] = False
            elif self.opened and self.check_contact(self.release_lug, V11_RESET_POST):
                eq[self.cap_hold] = False
            return
        if not (eq[self.fixture_lock] and eq[self.cap_seal]):
            self.previous_opener_height = self.press_height = None
            return

        axis = self.sim.data.body_xmat[self.bottle_id].reshape(3, 3)[:, 2]
        tip = self.hand_pos(self.cap_arm)
        offset = tip - self.cap_pos
        cap_height = offset @ axis
        height = float((tip - self.mouth) @ axis)
        previous_height, self.previous_opener_height = self.previous_opener_height, height
        tool_axis = -self.hand_rotation(self.cap_arm).as_matrix()[:, 2]
        if np.linalg.norm(offset - cap_height * axis) > V11_SIMPLE_OFFSET or tool_axis @ axis < V11_SIMPLE_ALIGNMENT:
            self.press_height = None
            return

        # The pressed state survives loss of pad contact as the tool starts to rise.
        if self.press_height is None:
            if (previous_height is not None and height < previous_height and abs(cap_height) <= V11_SIMPLE_PRESS_HEIGHT
                    and self.check_contact(self.press_trigger, self.cap)):
                self.press_height = height
        elif height - self.press_height >= V11_SIMPLE_LIFT:
            self._weld_at_current_pose(self.cap_hold)
            eq[self.cap_seal] = False
            self.cap_grasped = True
        elif height < self.press_height and self.check_contact(self.press_trigger, self.cap):
            self.press_height = height

    def v11_returned(self):
        qpos = self.sim.data.qpos
        if self.v11_simple:
            return not self.sim.data.eq_active[self.cap_hold] and abs(qpos[self.press_qpos]) < 0.001
        return abs(qpos[self.press_qpos]) < 0.0003 and np.max(np.abs(qpos[self.hook_qpos])) < np.deg2rad(1)

    def _post_action(self, action):
        eq = self.sim.data.eq_active
        arm1_closed = action[6] > 0
        if self.v11:
            self.peak_press_travel = max(self.peak_press_travel, self.sim.data.qpos[self.press_qpos])
        if arm1_closed and not eq[self.arm_hold] and (not eq[self.fixture_lock] or self.opened):
            grasp_geoms = self.bottle_shell if eq[self.fixture_lock] else self.bottle
            if self._check_grasp(self.robots[0].gripper, grasp_geoms):
                self._weld_at_current_pose(self.arm_hold)
                if eq[self.fixture_lock]:
                    eq[self.fixture_lock] = False
                    self.retrieved = True
        if action[6] < 0 and not self.fixture_loaded:
            if (self.upright > 0.96
                    and np.max(np.abs(self.bottle_pos[:2] - FIXTURE[:2])) <= self.fixture_clearance + 0.001
                    and self.check_contact(self.bottle.contact_geoms, "fixture_floor")):
                self._weld_at_current_pose(self.fixture_lock)
                self.fixture_loaded = True
        if self.v11_simple:
            self._update_simple_opening()
        elif self.v11_passive:
            self._update_passive_press()
        if (not self.v11_simple and eq[self.fixture_lock] and eq[self.cap_seal]
                and (self.v11_passive or action[7 * self.cap_arm + 6] > 0)):
            if self.v11:
                self._try_v11_release()
            elif self._check_grasp(self.robots[self.cap_arm].gripper, self.cap):
                self.cap_grasped = True
                tension = self._seal_tension()
                self.cap_pull_force = max(self.cap_pull_force, tension)
                if tension >= SEAL_PULL_N:
                    eq[self.cap_seal] = False
        if not self.opened and not eq[self.cap_seal]:
            separation = self.cap_pos - self.mouth
            if self.v11_simple:
                axis = self.sim.data.body_xmat[self.bottle_id].reshape(3, 3)[:, 2]
                self.opened = bool(eq[self.cap_hold] and separation @ axis >= V11_SIMPLE_CLEARANCE)
            else:
                self.opened = bool(np.linalg.norm(separation) >= CAP_CLEARANCE)
        if self.opened and self.retrieved and eq[self.arm_hold] and self.upright < -0.20 and self.mouth[2] > TABLE_Z:
            volume = min(0.04, self.remaining)
            self.remaining -= volume
            if np.max(np.abs(self.mouth[:2] - POOL[:2])) <= POOL_HALF - 0.008:
                self.collected += volume
        return super()._post_action(action)

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (self.action_dim,) or not np.all(np.isfinite(action)):
            raise ValueError(f"expected {self.action_dim} finite pose and tool control values")
        if action[6] < 0:
            self.sim.data.eq_active[self.arm_hold] = False
        return super().step(action)

    def in_trash(self):
        return (not self.sim.data.eq_active[self.arm_hold]
                and self.check_contact(self.bottle.contact_geoms, "trash_floor")
                and np.max(np.abs(self.bottle_pos[:2] - RECOVERY[:2])) < RECOVERY_HALF - 0.022
                and np.max(np.abs(self.mouth[:2] - RECOVERY[:2])) < RECOVERY_HALF - 0.009
                and np.linalg.norm(self.sim.data.get_body_xvelp(self.bottle.root_body)) < 0.035)

    def _check_success(self):
        return self.fixture_loaded and self.opened and self.retrieved and self.collected >= 0.95 and self.in_trash()

    def reward(self, action=None):
        return float(self._check_success())
