"""Motor-driven and contact-triggered models of the V11 crown-cap opener."""

from pathlib import Path
from xml.etree.ElementTree import SubElement

import numpy as np
from robosuite.models.grippers import GripperModel, register_gripper


@register_gripper
class V11Opener(GripperModel):
    asset = "v11_opener.xml"
    press_joint = "press"
    hook_joints = tuple(f"hook_hinge_{index}" for index in range(3))
    hook_tips = tuple(f"hook_tip_{index}" for index in range(3))

    def __init__(self, idn=0):
        super().__init__(str(Path(__file__).with_name("assets") / self.asset), idn=idn)
        # robosuite 1.5 also lists tendon site references as unnamed site definitions.
        self._sites = [name for name in self._sites if name is not None]

    @property
    def init_qpos(self):
        return np.zeros(len(self.joints))

    def format_action(self, action):
        """Map the normalized press command to the slide actuator's control range."""
        return np.clip(action, -1.0, 1.0)


@register_gripper
class PassiveV11Opener(V11Opener):
    """Use cap contact to move the spring-loaded slide toward the wrist."""

    trigger = "trigger_pad"
    release_lug = "release_lug"
    latch = "press_latch"
    lug_reach = 0.055

    def __init__(self, idn=0):
        super().__init__(idn)
        self.actuator.clear()
        self._actuators.clear()
        self.current_action = np.empty(0)

        eef = self.worldbody.find(f".//body[@name='{self.correct_naming('eef')}']")
        ring = eef.find(f"body[@name='{self.correct_naming('press_ring')}']")
        ring.find("joint").attrib.update(axis="0 0 -1", stiffness="50", damping="1", springref="-0.002",
                                         solreflimit="0.004 1", solimplimit="0.95 0.99 0.00015")
        # The rounded plunger rests 6 mm below the nominal cap center.
        SubElement(ring, "geom", name=self.correct_naming(self.trigger), type="sphere",
                   pos="0 0 0.038", size="0.006", rgba="0.85 0.55 0.18 1",
                   group="1", contype="0", conaffinity="1", priority="3", solref="-500000 -300")
        SubElement(ring, "geom", name=self.correct_naming("trigger_stem"), type="cylinder",
                   pos="0 0 0.020", size="0.004 0.020", rgba="0.60 0.63 0.65 1",
                   group="1", contype="0", conaffinity="0")
        SubElement(eef, "geom", name=self.correct_naming("latch_lever"), type="capsule",
                   fromto=f"-0.030 0 -0.012 {-self.lug_reach} 0 0", size="0.002",
                   rgba="0.72 0.50 0.20 1", group="1", contype="0", conaffinity="0")
        SubElement(eef, "geom", name=self.correct_naming(self.release_lug), type="sphere",
                   pos=f"{-self.lug_reach} 0 0", size="0.004", rgba="0.85 0.55 0.18 1",
                   group="1", contype="0", conaffinity="1")
        # Station contact engages and resets this idealized mechanical detent.
        SubElement(self.equality, "joint", name=self.correct_naming(self.latch),
                   joint1=self.correct_naming(self.press_joint), active="false", solref="0.006 1")


@register_gripper
class SimpleV11Opener(V11Opener):
    """Represent the sleeve and a passive, cap-driven plunger."""

    asset = "v11_simple_opener.xml"
    hook_joints = ()
    hook_tips = ()
    trigger = PassiveV11Opener.trigger
    release_lug = PassiveV11Opener.release_lug
    lug_reach = PassiveV11Opener.lug_reach
