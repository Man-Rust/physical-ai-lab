import time
import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
from torch.distributions import Normal
import matplotlib.pyplot as plt
import mujoco

torch.manual_seed(42)
np.random.seed(42)

MODEL_PATH = "01_mujoco_control/cartpole.xml"
FRAME_SKIP = 10      # 10 physics steps (0.02s) per neural net decision = 50 Hz
MAX_FORCE = 30.0
MAX_EP_STEPS = 250   # 250 * 0.02s = 5.0 seconds per episode


# ---------------------------------------------------------------------------
# 1. Tiny MuJoCo Environment Wrapper
# ---------------------------------------------------------------------------
class CartPoleEnv:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.data = mujoco.MjData(self.model)
        self.steps = 0

    def _get_obs(self):
        x = self.data.qpos[0]
        theta = (self.data.qpos[1] + np.pi) % (2 * np.pi) - np.pi
        return np.array(
            [x, np.sin(theta), np.cos(theta), self.data.qvel[0], self.data.qvel[1]],
            dtype=np.float32,
        )

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        # Randomize starting position & tilt so the network learns to recover
        self.data.qpos[0] = np.random.uniform(-0.3, 0.3)
        self.data.qpos[1] = np.random.uniform(-0.35, 0.35)
        self.data.qvel[0] = np.random.uniform(-0.3, 0.3)
        self.data.qvel[1] = np.random.uniform(-0.3, 0.3)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        return self._get_obs()

    def step(self, action):
        force = float(np.clip(action, -1.0, 1.0)) * MAX_FORCE
        self.data.ctrl[0] = force
        for _ in range(FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        x = self.data.qpos[0]
        theta = (self.data.qpos[1] + np.pi) % (2 * np.pi) - np.pi

        # Reward: stay upright, stay near center, don't waste motor energy
        reward = float(1.0 - 0.5 * (theta**2) - 0.1 * (x**2) - 0.01 * (action**2))

        terminated = abs(x) > 2.2 or abs(theta) > 0.9
        truncated = self.steps >= MAX_EP_STEPS
        return self._get_obs(), reward, terminated, truncated


# ---------------------------------------------------------------------------
# 2. PyTorch Actor-Critic Neural Network
# ---------------------------------------------------------------------------
class ActorCritic(nn.Module):
    def __init__(self, obs_dim=5, act_dim=1):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def get_action_and_value(self, obs, action=None):
        mean = self.actor(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, entropy, value


# ---------------------------------------------------------------------------
# 3. Train PPO From Scratch
# ---------------------------------------------------------------------------
def train_ppo(total_updates=60, rollout_steps=2048):
    env = CartPoleEnv()
    net = ActorCritic()
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)

    gamma, gae_lambda = 0.99, 0.95
    clip_eps = 0.2
    obs = env.reset()
    ep_reward, recent_rewards = 0.0, []
    t0 = time.time()

    print("Training PyTorch PPO from scratch on CPU...")
    for update in range(1, total_updates + 1):
        obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []

        # Collect 2,048 steps of experience
        for _ in range(rollout_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                act_t, logp_t, _, val_t = net.get_action_and_value(obs_t)

            next_obs, reward, terminated, truncated = env.step(act_t.item())
            obs_buf.append(obs)
            act_buf.append([act_t.item()])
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

        # Compute advantages (GAE)
        with torch.no_grad():
            next_val = net.critic(torch.tensor(obs, dtype=torch.float32).unsqueeze(0)).item()

        adv_buf = np.zeros(rollout_steps, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(rollout_steps)):
            next_non_terminal = 1.0 - done_buf[t]
            next_v = next_val if t == rollout_steps - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * next_v * next_non_terminal - val_buf[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            adv_buf[t] = last_gae

        returns = adv_buf + np.array(val_buf, dtype=np.float32)
        adv_buf = (adv_buf - adv_buf.mean()) / (adv_buf.std() + 1e-8)

        # Convert rollout to PyTorch tensors
        b_obs = torch.tensor(np.array(obs_buf), dtype=torch.float32)
        b_act = torch.tensor(np.array(act_buf), dtype=torch.float32)
        b_logp = torch.tensor(np.array(logp_buf), dtype=torch.float32)
        b_adv = torch.tensor(adv_buf, dtype=torch.float32)
        b_ret = torch.tensor(returns, dtype=torch.float32)

        # PPO Clipped Gradient Updates (10 epochs over mini-batches)
        idxs = np.arange(rollout_steps)
        for _ in range(10):
            np.random.shuffle(idxs)
            for start in range(0, rollout_steps, 64):
                mb = idxs[start : start + 64]
                _, new_logp, entropy, new_val = net.get_action_and_value(b_obs[mb], b_act[mb])

                ratio = torch.exp(new_logp - b_logp[mb])
                surr1 = ratio * b_adv[mb]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv[mb]
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                loss = actor_loss + 0.5 * critic_loss - 0.001 * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()

        if update % 10 == 0:
            avg_r = np.mean(recent_rewards[-20:]) if recent_rewards else 0.0
            print(f"Update {update:2d}/{total_updates} | Avg Episode Reward: {avg_r:6.1f} / 250 | Elapsed: {time.time()-t0:.1f}s")

    torch.save(net.state_dict(), "01_mujoco_control/ppo_cartpole.pt")
    print("Saved trained weights -> 01_mujoco_control/ppo_cartpole.pt\n")
    return net


# ---------------------------------------------------------------------------
# 4. Head-to-Head Benchmark: LQR vs. Trained PPO
# ---------------------------------------------------------------------------
def compute_lqr_gain(model, data):
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    nx, nu = 2 * model.nv, model.nu
    A, B = np.zeros((nx, nx)), np.zeros((nx, nu))
    mujoco.mjd_transitionFD(model, data, 1e-6, True, A, B, None, None)
    Q = np.diag([10.0, 100.0, 1.0, 10.0])
    R = np.array([[0.1]])
    P = scipy.linalg.solve_discrete_are(A, B, Q, R)
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


def evaluate(controller_type, net, K, init_angle_deg=8.6, kick_force=15.0, duration=6.0):
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    data.qpos[1] = np.radians(init_angle_deg)

    steps = int(duration / model.opt.timestep)
    times, angles, forces = [], [], []
    ppo_force = 0.0

    for step in range(steps):
        t = step * model.opt.timestep
        x = data.qpos[0]
        theta = (data.qpos[1] + np.pi) % (2 * np.pi) - np.pi

        if controller_type == "LQR":
            state = np.array([x, theta, data.qvel[0], data.qvel[1]])
            u = float(np.clip(-(K @ state)[0], -MAX_FORCE, MAX_FORCE))
        else:
            # PPO updates its command at 50 Hz (every FRAME_SKIP steps)
            if step % FRAME_SKIP == 0:
                obs = torch.tensor(
                    [x, np.sin(theta), np.cos(theta), data.qvel[0], data.qvel[1]],
                    dtype=torch.float32,
                ).unsqueeze(0)
                with torch.no_grad():
                    a = net.actor(obs).item()  # Deterministic mean action
                ppo_force = float(np.clip(a, -1.0, 1.0)) * MAX_FORCE
            u = ppo_force

        data.ctrl[0] = u
        data.qfrc_applied[0] = kick_force if (2.0 <= t < 2.05) else 0.0
        mujoco.mj_step(model, data)

        times.append(t)
        angles.append(np.degrees(theta))
        forces.append(u)

    return np.array(times), np.array(angles), np.array(forces)


if __name__ == "__main__":
    net = train_ppo(total_updates=60)

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    K = compute_lqr_gain(model, data)

    # Run 3 head-to-head scenarios
    scenarios = [
        ("15 N Kick", 8.6, 15.0),
        ("50 N Kick", 8.6, 50.0),
        ("25 deg Tilt + 30 N Kick", 25.0, 30.0),
    ]

    fig, axes = plt.subplots(len(scenarios), 1, figsize=(9, 8), sharex=True)
    print(f"{'Scenario':<25} | {'LQR Max Angle (post-kick)':<26} | {'PPO Max Angle (post-kick)':<25}")
    print("-" * 82)

    for ax, (name, init_deg, kick) in zip(axes, scenarios):
        t_lqr, ang_lqr, _ = evaluate("LQR", net, K, init_deg, kick)
        t_ppo, ang_ppo, _ = evaluate("PPO", net, K, init_deg, kick)

        lqr_max = np.max(np.abs(ang_lqr[t_lqr >= 2.0]))
        ppo_max = np.max(np.abs(ang_ppo[t_ppo >= 2.0]))
        print(f"{name:<25} | {lqr_max:6.2f} deg                 | {ppo_max:6.2f} deg")

        ax.plot(t_lqr, ang_lqr, label="LQR (500 Hz Math)")
        ax.plot(t_ppo, ang_ppo, label="PPO (50 Hz Neural Net)", linestyle="--")
        ax.axvline(2.0, color="red", linestyle=":", label="Kick at t=2.0s")
        ax.set_ylabel("Angle (deg)")
        ax.set_title(name)
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig("01_mujoco_control/lqr_vs_ppo.png", dpi=150)
    print("\nSaved comparison plot -> 01_mujoco_control/lqr_vs_ppo.png")
