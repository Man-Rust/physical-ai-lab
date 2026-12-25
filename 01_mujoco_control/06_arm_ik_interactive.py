import time
import numpy as np
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("01_mujoco_control/arm3dof.xml")
data = mujoco.MjData(model)

ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")

# Start slightly bent
data.qpos[:] = [0.0, 0.4, 0.8]
mujoco.mj_forward(model, data)

jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))
damping = 0.05

print("Double-click the GREEN ball, then hold Ctrl + Right-Click Drag to move it!")

with mujoco.viewer.launch_passive(model, data) as viewer:
    step = 0
    while viewer.is_running():
        step_start = time.time()

        # Read wherever YOU dragged the green target ball
        target_pos = data.mocap_pos[0].copy()

        # Measure 3D gap between green ball and yellow fingertip
        ee_pos = data.site_xpos[ee_id]
        error = target_pos - ee_pos

        # Compute Jacobian and damped least-squares joint nudge
        mujoco.mj_jacSite(model, data, jacp, jacr, ee_id)
        J = jacp
        dq = J.T @ np.linalg.solve(J @ J.T + (damping**2) * np.eye(3), error)

        # Cancel gravity and move the 3 servo motors
        data.qfrc_applied[:] = data.qfrc_bias
        data.ctrl[:] = data.qpos + 0.5 * dq

        mujoco.mj_step(model, data)
        viewer.sync()

        if step % 250 == 0:
            dist_mm = np.linalg.norm(error) * 1000.0
            print(f"target: {np.round(target_pos, 2)} | error: {dist_mm:6.2f} mm")
        step += 1

        sleep_time = model.opt.timestep - (time.time() - step_start)
        if sleep_time > 0:
            time.sleep(sleep_time)
