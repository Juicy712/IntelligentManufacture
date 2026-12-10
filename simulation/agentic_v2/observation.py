"""The vision planner's camera and proprioception interface."""

import base64
from io import BytesIO
import json

import mujoco
from PIL import Image, ImageDraw

from ..collect_v11 import proprioception


CAMERAS = (
    ("station_view", "STATION", 320),
    ("opener_view", "CAP / FIXTURE", 240),
    ("robot0_eye_in_hand", "CARRIER WRIST", 240),
)
RENDER_SIZE = (480, 360)
PROPRIO_KEYS = (
    "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos",
    "robot1_eef_pos", "robot1_eef_quat", "robot1_press_qpos",
)
IMAGE_OMITTED = {"type": "text", "text": "[earlier observation image omitted]"}


def render_agent_observation(station, renderer, options):
    model, data = station.sim.model._model, station.sim.data._data
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    montage = Image.new("RGB", (800, 263), (24, 26, 29))
    canvas = ImageDraw.Draw(montage)
    x = 0
    for camera, label, width in CAMERAS:
        renderer.update_scene(data, camera=camera, scene_option=options)
        view = Image.fromarray(renderer.render())
        if camera == "station_view":
            # Keep the whole work surface in view at a scale that resolves the bin rim.
            tile = view.crop((80, 88, 400, 328))
        else:
            view = view.resize((320, 240), Image.Resampling.LANCZOS)
            inset = (view.width - width) // 2
            tile = view.crop((inset, 0, inset + width, view.height))
        montage.paste(tile, (x, 23))
        canvas.text((x + 8, 5), label, fill="white")
        x += width
    output = BytesIO()
    montage.save(output, format="JPEG", quality=93, subsampling=0)
    return output.getvalue()


def append_observation(messages, station, step, horizon, jpeg):
    measured = proprioception(station)
    state = {key: measured[key].round(5).tolist() for key in PROPRIO_KEYS}
    state.update(step=step, steps_remaining=horizon - step)
    # Retain the last prior image along with the new one. Keep the old
    # proprioception text and all assistant and tool turns.
    prior_images = []
    for message in messages:
        content = message["content"]
        if message["role"] == "user" and isinstance(content, list):
            prior_images.extend((content, i) for i, part in enumerate(content)
                                if part["type"] == "image_url")
    for content, i in prior_images[:-1]:
        content[i] = IMAGE_OMITTED.copy()
    messages.append(dict(role="user", content=[
        dict(type="text", text=json.dumps(state)),
        dict(type="image_url", image_url=dict(
            url="data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
        )),
    ]))
    return state
