import mujoco
import numpy as np
import matplotlib.pyplot as plt
from robot_descriptions import go2_mj_description
import os

# Path to the scene.xml shipped with the Go2 model
scene_path = os.path.join(
    os.path.dirname(go2_mj_description.MJCF_PATH),
    "scene.xml"
)

# --- Load model + data ---
model = mujoco.MjModel.from_xml_path(scene_path)
data = mujoco.MjData(model)

# Create renderer
renderer = mujoco.Renderer(model, width=640, height=480)

# --- Camera setup ---
cam = mujoco.MjvCamera()
opt = mujoco.MjvOption()
mujoco.mjv_defaultCamera(cam)
mujoco.mjv_defaultOption(opt)

# Add some sensible defaults
cam.azimuth = 90
cam.elevation = -30
cam.distance = 5.0
cam.lookat[:] = [0, 0, 0.5]

# --- Step once to populate geometry ---
mujoco.mj_forward(model, data)

# Update scene with camera + options
renderer.update_scene(data, cam, opt)

# Render
img = renderer.render()
print("Rendered image stats:", img.shape, img.min(), img.max())

plt.imshow(img)
plt.axis("off")
plt.show()
