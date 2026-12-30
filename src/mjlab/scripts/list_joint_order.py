import mujoco

from mjlab.scene import Scene
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

scene = Scene(unitree_g1_flat_tracking_env_cfg().scene, device="cpu")
robot = scene["robot"]
model = scene.compile()
print("mjlab entity joint order: ")
for i, name in enumerate(robot.joint_names):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "robot/" + name)
    print(
        i,
        name,
        "qadr=",
        model.jnt_qposadr[jid],
        "dadr=",
        model.jnt_dofadr[jid],
    )
