import time
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
import mujoco

torch.manual_seed(42)
np.random.seed(42)

MODEL_PATH = "02_rl_locomotion/quadruped.xml"
FRAME_SKIP = 10      # 50 Hz neural net over 500 Hz physics
MAX_EP_STEPS = 200   # 4.0 seconds per training episode
TARGET_SPEED = 0.80  # Push faster than the ~0.60 m/s blind trot

FREQ = 2.2
STRIDE = 0.22
LIFT = 0.45
BASE_THIGH = 0.65
BASE_CALF = -1.30
RESIDUAL_SCALE = 0.25  # Neural net can adjust each joint by up to ±0.25 rad (~14 deg)


def base_trot_angles(t):
    """Our classical diagonal trotting pattern (12 joint angles)."""
    phase = 2.0 * np.pi * FREQ * t
    ramp = min(1.0, t / 0.3)

    def leg(p):
        swing = max(0.0, np.sin(p))
        return np.array([0.0, BASE_THIGH + STRIDE * np.cos(p), BASE_CALF - LIFT * swing])

    stand = np.array([0.0, BASE_THIGH, BASE_CALF])
    a = (1 - ramp) * stand + ramp * leg(phase)
    b = (1 - ramp) * stand + ramp * leg(phase + np.pi)
    return np.concatenate([a, b, b, a]), phase


class QuadrupedEnv:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.data = mujoco.MjData(self.model)
        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.stand_pose = np.array([0.0, BASE_THIGH, BASE_CALF] * 4)
        self.steps = 0
        self.push_timer = 0
        self.push_force = np.zeros(2)

    def _get_obs(self, phase):
        # 1. Virtual IMU: gravity vector rotated into the robot's body frame
        R = self.data.xmat[self.torso_id].reshape(3, 3)
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0])
        body_lin_vel = R.T @ self.data.qvel[0:3]
        body_ang_vel = self.data.qvel[3:6]

        # 2. Joint positions (relative to stand) and speeds
        q_rel = self.data.qpos[7:19] - self.stand_pose
        qd = self.data.qvel[6:18] * 0.1

        # 3. Gait clock
        clock = np.array([np.sin(phase), np.cos(phase)])

        return np.concatenate([proj_grav, body_lin_vel, body_ang_vel, q_rel, qd, clock]).astype(np.float32)

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        # Small random tilt/joint noise at start
        self.data.qpos[7:19] += np.random.uniform(-0.05, 0.05, size=12)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.push_timer = 0
        return self._get_obs(0.0)

    def step(self, action, enable_pushes=True):
        t = self.steps * FRAME_SKIP * self.model.opt.timestep
        base_ctrl, phase = base_trot_angles(t)

        # Combine classical trot + neural network correction
        action = np.clip(action, -1.0, 1.0)
        self.data.ctrl[:] = base_ctrl + RESIDUAL_SCALE * action

        # Randomly shove the dog sideways/forward during training so it learns balance
        if enable_pushes:
            if self.steps > 25 and self.steps % 50 == 0:
                self.push_timer = 4  # Push lasts 4 control steps (0.08s)
                self.push_force = np.random.uniform(-25.0, 25.0, size=2)
            if self.push_timer > 0:
                self.data.xfrc_applied[self.torso_id, 0:2] = self.push_force
                self.push_timer -= 1
            else:
                self.data.xfrc_applied[self.torso_id, 0:2] = 0.0

        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        # Compute body-frame telemetry for reward
        R = self.data.xmat[self.torso_id].reshape(3, 3)
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0])
        body_vel = R.T @ self.data.qvel[0:3]
        yaw_rate = self.data.qvel[5]
        height = self.data.qpos[2]

        # Reward: hit target forward speed, stay level, walk straight, don't waste energy
        r_vel = np.exp(-3.0 * (body_vel[0] - TARGET_SPEED) ** 2)
        r_upright = -2.5 * (proj_grav[0] ** 2 + proj_grav[1] ** 2)
        r_straight = -0.6 * (body_vel[1] ** 2) - 0.3 * (yaw_rate**2)
        r_height = -6.0 * (height - 0.33) ** 2
        r_effort = -0.02 * float(np.sum(action**2))

        reward = float(r_vel + r_upright + r_straight + r_height + r_effort)

        # Episode ends early if the dog falls over
        terminated = height < 0.20 or proj_grav[2] > -0.5
        if terminated:
            reward -= 5.0
        truncated = self.steps >= MAX_EP_STEPS

        next_phase = 2.0 * np.pi * FREQ * (self.steps * FRAME_SKIP * self.model.opt.timestep)
        return self._get_obs(next_phase), reward, terminated, truncated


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
        # Start actor output weights near zero so update 1 begins right at the working trot
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        # Small initial exploration noise (std ~ 0.22)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.5))

    def get_action_and_value(self, obs, action=None):
        mean = self.actor(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(obs).squeeze(-1)


def train(total_updates=25, rollout_steps=1024):
    env = QuadrupedEnv()
    net = QuadrupedPolicy()
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)

    gamma, gae_lambda, clip_eps = 0.99, 0.95, 0.2
    obs = env.reset()
    ep_reward, recent_rewards = 0.0, []
    t0 = time.time()

    print("Training 12-DOF Residual PPO Quadruped on CPU...")
    for update in range(1, total_updates + 1):
        obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []

        for _ in range(rollout_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                act_t, logp_t, _, val_t = net.get_action_and_value(obs_t)

            act_np = act_t.squeeze(0).numpy()
            next_obs, reward, terminated, truncated = env.step(act_np, enable_pushes=True)

            obs_buf.append(obs)
            act_buf.append(act_np)
            logp_buf.append(logp_t.item())
            rew_buf.append(reward)
            done_buf.append(float(terminated))
            val_buf.append(val_t.item())

            ep_reward += reward
            obs = next_obs
            if terminated or truncated:
                recent_rewards.append(ep_reward)
                ep_reward = 0.0
                obs = env.reset()

        with torch.no_grad():
            next_val = net.critic(torch.tensor(obs, dtype=torch.float32).unsqueeze(0)).item()

        adv_buf = np.zeros(rollout_steps, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(rollout_steps)):
            non_term = 1.0 - done_buf[t]
            next_v = next_val if t == rollout_steps - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * next_v * non_term - val_buf[t]
            last_gae = delta + gamma * gae_lambda * non_term * last_gae
            adv_buf[t] = last_gae

        returns = adv_buf + np.array(val_buf, dtype=np.float32)
        adv_buf = (adv_buf - adv_buf.mean()) / (adv_buf.std() + 1e-8)

        b_obs = torch.tensor(np.array(obs_buf), dtype=torch.float32)
        b_act = torch.tensor(np.array(act_buf), dtype=torch.float32)
        b_logp = torch.tensor(np.array(logp_buf), dtype=torch.float32)
        b_adv = torch.tensor(adv_buf, dtype=torch.float32)
        b_ret = torch.tensor(returns, dtype=torch.float32)

        idxs = np.arange(rollout_steps)
        for _ in range(8):
            np.random.shuffle(idxs)
            for start in range(0, rollout_steps, 64):
                mb = idxs[start : start + 64]
                _, new_logp, entropy, new_val = net.get_action_and_value(b_obs[mb], b_act[mb])
                ratio = torch.exp(new_logp - b_logp[mb])
                surr1 = ratio * b_adv[mb]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[mb]
                loss = -torch.min(surr1, surr2).mean() + 0.5 * ((new_val - b_ret[mb]) ** 2).mean() - 0.002 * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()

        if update % 5 == 0 or update == 1:
            avg_r = np.mean(recent_rewards[-15:]) if recent_rewards else 0.0
            print(f"Update {update:2d}/{total_updates} | Avg Episode Reward: {avg_r:6.1f} | Elapsed: {time.time()-t0:.1f}s")

    torch.save(net.state_dict(), "02_rl_locomotion/ppo_quadruped.pt")
    print("\nSaved trained quadruped policy -> 02_rl_locomotion/ppo_quadruped.pt")


if __name__ == "__main__":
    train()
