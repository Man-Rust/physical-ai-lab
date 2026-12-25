import time
import numpy as np
import torch
import torch.nn as nn
import mujoco
import mujoco.viewer

MODEL_PATH = "02_rl_locomotion/quadruped.xml"
WEIGHTS_PATH = "02_rl_locomotion/ppo_quadruped.pt"
FRAME_SKIP = 10
FREQ = 2.2
STRIDE = 0.22
LIFT = 0.45
BASE_THIGH = 0.65
BASE_CALF = -1.30
RESIDUAL_SCALE = 0.25
STAND_POSE = np.array([0.0, BASE_THIGH, BASE_CALF] * 4)


def base_trot_angles(t):
    phase = 2.0 * np.pi * FREQ * t
    ramp = min(1.0, t / 0.3)

    def leg(p):
        swing = max(0.0, np.sin(p))
        return np.array([0.0, BASE_THIGH + STRIDE * np.cos(p), BASE_CALF - LIFT * swing])

    stand = np.array([0.0, BASE_THIGH, BASE_CALF])
    a = (1 - ramp) * stand + ramp * leg(phase)
    b = (1 - ramp) * stand + ramp * leg(phase + np.pi)
    return np.concatenate([a, b, b, a]), phase


class QuadrupedPolicy(nn.Module):
    def __init__(self, obs_dim=35, act_dim=12):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.5))


def get_obs(data, torso_id, phase):
    R = data.xmat[torso_id].reshape(3, 3)
    proj_grav = R.T @ np.array([0.0, 0.0, -1.0])
    body_lin_vel = R.T @ data.qvel[0:3]
    body_ang_vel = data.qvel[3:6]
    q_rel = data.qpos[7:19] - STAND_POSE
    qd = data.qvel[6:18] * 0.1
    clock = np.array([np.sin(phase), np.cos(phase)])
    return np.concatenate([proj_grav, body_lin_vel, body_ang_vel, q_rel, qd, clock]).astype(np.float32)


def benchmark(use_ai, net, duration=6.0):
    """Run a 6-second walk with 3 sideways 25 N shoves at t=1.5s, 3.0s, 4.5s."""
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    mujoco.mj_resetDataKeyframe(model, data, 0)

    steps = int(duration / model.opt.timestep)
    ai_action = np.zeros(12)
    speeds = []
    survived_time = duration

    for step in range(steps):
        t = step * model.opt.timestep
        base_ctrl, phase = base_trot_angles(t)

        if use_ai and step % FRAME_SKIP == 0:
            obs = torch.tensor(get_obs(data, torso_id, phase), dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                ai_action = np.clip(net.actor(obs).squeeze(0).numpy(), -1.0, 1.0)

        data.ctrl[:] = base_ctrl + (RESIDUAL_SCALE * ai_action if use_ai else 0.0)

        # Apply 25 N sideways shoves at t=1.5s, 3.0s, and 4.5s (0.08s each)
        shove = 0.0
        if 1.5 <= t < 1.58:
            shove = 25.0
        elif 3.0 <= t < 3.08:
            shove = -25.0
        elif 4.5 <= t < 4.58:
            shove = 25.0
        data.xfrc_applied[torso_id, 1] = shove

        mujoco.mj_step(model, data)
        speeds.append(data.qvel[0])

        # Check if dog fell over
        if data.qpos[2] < 0.20:
            survived_time = t
            break

    return survived_time, data.qpos[0], float(np.mean(speeds)), abs(data.qpos[1])


if __name__ == "__main__":
    net = QuadrupedPolicy()
    net.load_state_dict(torch.load(WEIGHTS_PATH, weights_only=True))
    net.eval()

    # 1. Head-to-Head Shove Benchmark
    t_b, x_b, v_b, drift_b = benchmark(use_ai=False, net=net)
    t_a, x_a, v_a, drift_a = benchmark(use_ai=True, net=net)

    print("\n=== Shove Benchmark (3x 25 N Sideways Shoves over 6.0s) ===")
    print(f"{'Controller':<20} | {'Survived':<9} | {'Distance (x)':<13} | {'Avg Speed':<11} | {'Side Drift (|y|)'}")
    print("-" * 78)
    print(f"{'Blind Trot':<20} | {t_b:5.2f} s   | {x_b:+6.2f} m      | {v_b:5.2f} m/s   | {drift_b:5.2f} m")
    print(f"{'Residual PPO (AI)':<20} | {t_a:5.2f} s   | {x_a:+6.2f} m      | {v_a:5.2f} m/s   | {drift_a:5.2f} m")
    print("-" * 78)

    # 2. Launch Live 3D Viewer with Trained AI Policy
    print("\nOpening 3D viewer with your Trained AI Dog! (Ctrl + Right-Click Drag to shove it)")
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    mujoco.mj_resetDataKeyframe(model, data, 0)

    ai_action = np.zeros(12)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        step = 0
        while viewer.is_running():
            step_start = time.time()
            t = step * model.opt.timestep
            base_ctrl, phase = base_trot_angles(t)

            if step % FRAME_SKIP == 0:
                obs = torch.tensor(get_obs(data, torso_id, phase), dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    ai_action = np.clip(net.actor(obs).squeeze(0).numpy(), -1.0, 1.0)

            data.ctrl[:] = base_ctrl + RESIDUAL_SCALE * ai_action
            mujoco.mj_step(model, data)
            viewer.sync()

            if step % 250 == 0:
                print(f"t={t:4.1f}s | x: {data.qpos[0]:+.2f} m | speed: {data.qvel[0]:+.2f} m/s | height: {data.qpos[2]:.3f} m")
            step += 1

            sleep_time = model.opt.timestep - (time.time() - step_start)
            if sleep_time > 0:
                time.sleep(sleep_time)
