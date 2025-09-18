from robot_descriptions import go2_mj_description
import mujoco
import os

scene_path = os.path.join(os.path.dirname(go2_mj_description.MJCF_PATH), "scene.xml")
model = mujoco.MjModel.from_xml_path(scene_path)
data = mujoco.MjData(model)

joint_types = ["free", "ball", "slide", "hinge"]
for i in range(model.njnt):
    # Get joint name and type
    jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    jtype = joint_types[model.jnt_type[i]]

    # Index into qpos array
    qpos_adr = model.jnt_qposadr[i]
    current_value = data.qpos[qpos_adr]

    # Joint limits (if defined, otherwise often [0, 0])
    lower, upper = model.jnt_range[i]

    print(f"{i}, name={jname}, type={jtype}, current={current_value:.4f}, lower={lower:.4f}, upper={upper:.4f}")
