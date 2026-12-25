import time
import numpy as np
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("01_mujoco_control/cartpole.xml")
data = mujoco.MjData(model)

# Start tilted ~11.5 degrees so we can watch it recover
data.qpos[1] = 0.2

kp_pos = 10.0
kd_pos = 10.0
kp_angle = 100.0
kd_angle = 20.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    step = 0
    while viewer.is_running():
        step_start = time.time()

        cart_pos = data.qpos[0]
        # Wrap angle to [-pi, pi] so upright is always 0.0
        pole_angle = (data.qpos[1] + np.pi) % (2 * np.pi) - np.pi
        cart_vel = data.qvel[0]
        pole_vel = data.qvel[1]

        force = (
            kp_pos * cart_pos
            + kd_pos * cart_vel
            + kp_angle * pole_angle
            + kd_angle * pole_vel
        )
        data.ctrl[0] = np.clip(force, -30.0, 30.0)

        mujoco.mj_step(model, data)
        viewer.sync()

        if step % 250 == 0:
            print(f"cart_pos: {cart_pos:+.3f} m | pole_angle: {pole_angle:+.3f} rad | force: {data.ctrl[0]:+.2f} N")
        step += 1

        sleep_time = model.opt.timestep - (time.time() - step_start)
        if sleep_time > 0:
            time.sleep(sleep_time)
