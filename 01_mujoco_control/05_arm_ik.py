import time
import numpy as np
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("01_mujoco_control/arm3dof.xml")
data = mujoco.MjData(model)

# Find the ID of the yellow fingertip marker
ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")

# Start the arm slightly bent (starting straight up locks the joints in a singularity)
data.qpos[:] = [0.0, 0.4, 0.8]
mujoco.mj_forward(model, data)

# Storage for the 3D position Jacobian (3 rows for x/y/z, 3 columns for our 3 joints)
jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))
damping = 0.05  # Keeps math smooth even if the arm stretches fully straight

with mujoco.viewer.launch_passive(model, data) as viewer:
    step = 0
    while viewer.is_running():
        step_start = time.time()
        t = step * model.opt.timestep

        # 1. Move the green target ball along a smooth 3D circle
        target_pos = np.array([
            0.40,
            0.18 * np.cos(1.5 * t),
            0.45 + 0.15 * np.sin(1.5 * t),
        ])
        data.mocap_pos[0] = target_pos

        # 2. Measure the 3D gap between the green target and the yellow fingertip
        ee_pos = data.site_xpos[ee_id]
        error = target_pos - ee_pos

        # 3. Ask MuJoCo for the Jacobian matrix J at the current arm pose
        mujoco.mj_jacSite(model, data, jacp, jacr, ee_id)

        # 4. Damped Least Squares IK: convert 3D position error -> joint angle nudge (dq)
        J = jacp
        dq = J.T @ np.linalg.solve(J @ J.T + (damping**2) * np.eye(3), error)

        # 5. Cancel gravity (gravity compensation) and command the servo motors
        data.qfrc_applied[:] = data.qfrc_bias
        data.ctrl[:] = data.qpos + 0.5 * dq

        mujoco.mj_step(model, data)
        viewer.sync()

        if step % 250 == 0:
            dist_mm = np.linalg.norm(error) * 1000.0
            print(f"t={t:4.1f}s | tracking error: {dist_mm:5.2f} mm | joints (rad): {np.round(data.qpos, 2)}")
        step += 1

        sleep_time = model.opt.timestep - (time.time() - step_start)
        if sleep_time > 0:
            time.sleep(sleep_time)
