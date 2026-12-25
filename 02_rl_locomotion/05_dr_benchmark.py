import time
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
import matplotlib.pyplot as plt
import mujoco

torch.manual_seed(42)
np.random.seed(42)

MODEL_PATH = "02_rl_locomotion/quadruped.xml"
WEIGHTS_PATH = "02_rl_locomotion/ppo_quadruped.pt"
FOOT_NAMES = ("fl_foot", "fr_foot", "rl_foot", "rr_foot")
FRAME_SKIP = 10
MAX_EP_STEPS = 200
TARGET_SPEED = 0.80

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


def set_contact_friction(model, floor_id, foot_ids, mu):
    """Set friction on both floor and all 4 feet so MuJoCo's max() rule applies cleanly."""
    model.geom_friction[floor_id, 0] = mu
    for fid in foot_ids:
        model.geom_friction[fid, 0] = mu


class DRQuadrupedEnv:
    """Quadruped environment with Domain Randomization (mass, real ice friction, shoves)."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.data = mujoco.MjData(self.model)
        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.foot_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FOOT_NAMES]
        self.default_mass = float(self.model.body_mass[self.torso_id])
        self.steps = 0
        self.push_timer = 0
        self.push_force = np.zeros(2)

    def _get_obs(self, phase):
        R = self.data.xmat[self.torso_id].reshape(3, 3)
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0])
        body_lin_vel = R.T @ self.data.qvel[0:3]
        body_ang_vel = self.data.qvel[3:6]
        q_rel = self.data.qpos[7:19] - STAND_POSE
        qd = self.data.qvel[6:18] * 0.1
        clock = np.array([np.sin(phase), np.cos(phase)])
        return np.concatenate([proj_grav, body_lin_vel, body_ang_vel, q_rel, qd, clock]).astype(np.float32)

    def reset(self, randomize=True):
        if randomize:
            self.model.body_mass[self.torso_id] = self.default_mass * np.random.uniform(0.80, 1.30)
            mu = float(np.random.uniform(0.30, 1.30))
            set_contact_friction(self.model, self.floor_id, self.foot_ids, mu)
        else:
            self.model.body_mass[self.torso_id] = self.default_mass
            set_contact_friction(self.model, self.floor_id, self.foot_ids, 1.0)

        mujoco.mj_setConst(self.model, self.data)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        if randomize:
            self.data.qpos[7:19] += np.random.uniform(-0.06, 0.06, size=12)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.push_timer = 0
        return self._get_obs(0.0)

    def step(self, action):
        t = self.steps * FRAME_SKIP * self.model.opt.timestep
        base_ctrl, phase = base_trot_angles(t)

        action = np.clip(action, -1.0, 1.0)
        self.data.ctrl[:] = base_ctrl + RESIDUAL_SCALE * action

        if self.steps > 20 and self.steps % 45 == 0:
            self.push_timer = 4
            self.push_force = np.random.uniform(-35.0, 35.0, size=2)
        if self.push_timer > 0:
            self.data.xfrc_applied[self.torso_id, 0:2] = self.push_force
            self.push_timer -= 1
        else:
            self.data.xfrc_applied[self.torso_id, 0:2] = 0.0

        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        R = self.data.xmat[self.torso_id].reshape(3, 3)
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0])
        body_vel = R.T @ self.data.qvel[0:3]
        yaw_rate = self.data.qvel[5]
        height = self.data.qpos[2]

        # Tighter straight-line & yaw penalties so the dog resists sideways drift
        r_vel = np.exp(-3.0 * (body_vel[0] - TARGET_SPEED) ** 2)
        r_upright = -2.5 * (proj_grav[0] ** 2 + proj_grav[1] ** 2)
        r_straight = -2.0 * (body_vel[1] ** 2) - 1.2 * (yaw_rate**2)
        r_height = -6.0 * (height - 0.33) ** 2
        r_effort = -0.02 * float(np.sum(action**2))

        reward = float(r_vel + r_upright + r_straight + r_height + r_effort)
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
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.5))

    def get_action_and_value(self, obs, action=None):
        mean = self.actor(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(obs).squeeze(-1)


def train_dr(total_updates=75, rollout_steps=1024):
    env = DRQuadrupedEnv()
    net = QuadrupedPolicy()
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)

    gamma, gae_lambda, clip_eps = 0.99, 0.95, 0.2
    obs = env.reset(randomize=True)
    ep_reward, recent_rewards, reward_history = 0.0, [], []
    t0 = time.time()

    print("Training Domain-Randomized 12-DOF PPO (real ice friction + drift control)...")
    for update in range(1, total_updates + 1):
        obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []

        for _ in range(rollout_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                act_t, logp_t, _, val_t = net.get_action_and_value(obs_t)

            act_np = act_t.squeeze(0).numpy()
            next_obs, reward, terminated, truncated = env.step(act_np)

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
                obs = env.reset(randomize=True)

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

        avg_r = float(np.mean(recent_rewards[-15:])) if recent_rewards else 0.0
        reward_history.append(avg_r)
        if update % 15 == 0 or update == 1:
            print(f"Update {update:2d}/{total_updates} | Avg Reward: {avg_r:6.1f} | Elapsed: {time.time()-t0:.1f}s")

    torch.save(net.state_dict(), WEIGHTS_PATH)
    print(f"Saved Domain-Randomized policy -> {WEIGHTS_PATH}\n")
    return net, reward_history


def eval_scenario(use_ai, net, mass_scale=1.0, friction=1.0, shove_n=25.0, duration=6.0):
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    foot_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in FOOT_NAMES]

    model.body_mass[torso_id] *= mass_scale
    set_contact_friction(model, floor_id, foot_ids, friction)
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    steps = int(duration / model.opt.timestep)
    ai_action = np.zeros(12)
    xs, ys, speeds = [], [], []

    for step in range(steps):
        t = step * model.opt.timestep
        base_ctrl, phase = base_trot_angles(t)

        if use_ai and step % FRAME_SKIP == 0:
            R = data.xmat[torso_id].reshape(3, 3)
            proj_grav = R.T @ np.array([0.0, 0.0, -1.0])
            body_lin_vel = R.T @ data.qvel[0:3]
            body_ang_vel = data.qvel[3:6]
            q_rel = data.qpos[7:19] - STAND_POSE
            qd = data.qvel[6:18] * 0.1
            obs = np.concatenate([proj_grav, body_lin_vel, body_ang_vel, q_rel, qd, [np.sin(phase), np.cos(phase)]]).astype(np.float32)
            with torch.no_grad():
                ai_action = np.clip(net.actor(torch.tensor(obs).unsqueeze(0)).squeeze(0).numpy(), -1.0, 1.0)

        data.ctrl[:] = base_ctrl + (RESIDUAL_SCALE * ai_action if use_ai else 0.0)

        shove = 0.0
        if 1.5 <= t < 1.58:
            shove = shove_n
        elif 3.0 <= t < 3.08:
            shove = -shove_n
        elif 4.5 <= t < 4.58:
            shove = shove_n
        data.xfrc_applied[torso_id, 1] = shove

        mujoco.mj_step(model, data)
        xs.append(data.qpos[0])
        ys.append(data.qpos[1])
        speeds.append(data.qvel[0])

        if data.qpos[2] < 0.20:
            break

    survived = len(xs) * model.opt.timestep
    return np.array(xs), np.array(ys), survived, float(np.mean(speeds)), abs(ys[-1])


if __name__ == "__main__":
    net, reward_hist = train_dr(total_updates=75)
    net.eval()

    tests = [
        ("Normal Floor (3x 25N Shoves)", 1.00, 1.00, 25.0),
        ("Slippery Ice (mu=0.35, 25N)", 1.00, 0.35, 25.0),
        ("Heavy +25% Mass (3x 35N Shoves)", 1.25, 1.00, 35.0),
    ]

    print(f"{'Scenario':<33} | {'Blind Trot (dist / drift)':<26} | {'DR-PPO AI (dist / drift)'}")
    print("-" * 88)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(range(1, len(reward_hist) + 1), reward_hist, color="#2563eb", linewidth=2)
    axes[0].set_title("Domain-Randomized PPO Learning Curve")
    axes[0].set_xlabel("PPO Update")
    axes[0].set_ylabel("Mean Episode Reward")
    axes[0].grid(True, alpha=0.3)

    for idx, (name, m, f, s) in enumerate(tests):
        xb, yb, tb, vb, db = eval_scenario(False, net, m, f, s)
        xa, ya, ta, va, da = eval_scenario(True, net, m, f, s)
        print(f"{name:<33} | {xb[-1]:+5.2f} m / {db:4.2f} m ({tb:.1f}s)   | {xa[-1]:+5.2f} m / {da:4.2f} m ({ta:.1f}s)")

        if idx == 1:  # Plot the Slippery Ice top-down trajectory
            axes[1].plot(xb, yb, "--", color="#dc2626", label=f"Blind Trot (drift={db:.2f}m)")
            axes[1].plot(xa, ya, "-", color="#16a34a", linewidth=2, label=f"DR-PPO AI (drift={da:.2f}m)")
            axes[1].axhline(0, color="gray", linestyle=":", alpha=0.5)
            axes[1].set_title("Top-Down Path: Slippery Ice (mu=0.35) + 3x 25N")
            axes[1].set_xlabel("Forward Distance X (m)")
            axes[1].set_ylabel("Sideways Drift Y (m)")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("02_rl_locomotion/quadruped_benchmark.png", dpi=150)
    print("\nSaved benchmark plot -> 02_rl_locomotion/quadruped_benchmark.png")
