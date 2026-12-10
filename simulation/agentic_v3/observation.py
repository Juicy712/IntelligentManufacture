"""Four camera views and robot measurements for the vision planner."""

from io import BytesIO

import mujoco
from PIL import Image, ImageDraw

from ..agentic_v2.observation import append_observation


RENDER_SIZE = (400, 300)
LABEL_HEIGHT = 20


def top_down_camera():
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (0.0, -0.02, 0.8)
    camera.distance = 0.75
    camera.azimuth = 90.0
    camera.elevation = -90.0
    return camera


def render_agent_observation(station, renderer, options):
    model, data = station.sim.model._model, station.sim.data._data
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    width, height = RENDER_SIZE
    row_height = height + LABEL_HEIGHT
    montage = Image.new("RGB", (width * 2, row_height * 2), (24, 26, 29))
    canvas = ImageDraw.Draw(montage)
    views = (
        ("station_view", "STATION"),
        (top_down_camera(), "TOP-DOWN (+X right, +Y up)"),
        ("opener_view", "CAP / FIXTURE"),
        ("robot0_eye_in_hand", "CARRIER WRIST"),
    )
    for index, (camera, label) in enumerate(views):
        y, x = divmod(index, 2)
        x, y = x * width, y * row_height
        renderer.update_scene(data, camera=camera, scene_option=options)
        montage.paste(Image.fromarray(renderer.render()), (x, y + LABEL_HEIGHT))
        canvas.text((x + 8, y + 4), label, fill="white")
    output = BytesIO()
    montage.save(output, format="JPEG", quality=93, subsampling=0)
    return output.getvalue()
