import time
import numpy as np
import mujoco

MODEL_PATH = "01_mujoco_control/arm3dof.xml"
OUT_PATH = "03_imitation_vla/expert_demos.npz"
NUM_EPISODES = 150
EPISODE_STEPS = 60   # 60 control steps at 50 Hz = 1.2 seconds per reach
FRAME_SKIP = 10      # 10 physics steps (0.02s) per control step
DAMPING = 0.05


def collect():
    rng = np.random.default_rng(42)
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    # Store full trajectories: [episodes, steps, dim]
    # Obs (12): [joint_pos(3), joint_vel(3), ee_pos(3), target_pos(3)]
    # Act  (3): [target_joint_angles(3)]
    all_obs = np.zeros((NUM_EPISODES, EPISODE_STEPS, 12), dtype=np.float32)
    all_act = np.zeros((NUM_EPISODES, EPISODE_STEPS, 3), dtype=np.float32)
    final_errors_mm = []

    t0 = time.time()
    for ep in range(NUM_EPISODES):
        mujoco.mj_resetData(model, data)
        # Varied starting arm pose
        data.qpos[:] = [
            rng.uniform(-0.4, 0.4),
            rng.uniform(0.2, 0.6),
            rng.uniform(0.6, 1.1),
        ]
        mujoco.mj_forward(model, data)

        # Random reachable 3D target ball
        target_pos = np.array([
            rng.uniform(0.22, 0.45),
            rng.uniform(-0.25, 0.25),
            rng.uniform(0.25, 0.55),
        ])
        data.mocap_pos[0] = target_pos

        for step in range(EPISODE_STEPS):
            ee_pos = data.site_xpos[ee_id].copy()
            obs = np.concatenate([data.qpos, data.qvel, ee_pos, target_pos])

            # Expert Teacher: Damped Least-Squares Jacobian IK
            error = target_pos - ee_pos
            mujoco.mj_jacSite(model, data, jacp, jacr, ee_id)
            dq = jacp.T @ np.linalg.solve(jacp @ jacp.T + (DAMPING**2) * np.eye(3), error)
            cmd = data.qpos + 0.5 * dq

            all_obs[ep, step] = obs
            all_act[ep, step] = cmd

            data.ctrl[:] = cmd
            for _ in range(FRAME_SKIP):
                data.qfrc_applied[:] = data.qfrc_bias
                mujoco.mj_step(model, data)

        final_err = np.linalg.norm(target_pos - data.site_xpos[ee_id]) * 1000.0
        final_errors_mm.append(final_err)

    np.savez_compressed(OUT_PATH, obs=all_obs, act=all_act)
    print(f"[OK] Collected {NUM_EPISODES} episodes ({NUM_EPISODES * EPISODE_STEPS:,} steps) in {time.time()-t0:.2f}s")
    print(f"Expert Teacher Mean Final Error: {np.mean(final_errors_mm):.2f} mm (Max: {np.max(final_errors_mm):.2f} mm)")
    print(f"Saved dataset -> {OUT_PATH}")


if __name__ == "__main__":
    collect()
