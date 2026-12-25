import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import mujoco

torch.manual_seed(42)
np.random.seed(42)

MODEL_PATH = "01_mujoco_control/arm3dof.xml"
DATA_PATH = "03_imitation_vla/expert_demos.npz"
CHUNK_SIZE = 8
EPISODE_STEPS = 60
FRAME_SKIP = 10


class MLPPolicy(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def build_datasets():
    raw = np.load(DATA_PATH)
    obs = raw["obs"]  # (150, 60, 12)
    act = raw["act"]  # (150, 60, 3)
    N, T, _ = obs.shape

    # Normalize observations so all 12 inputs are on the same scale
    obs_flat = obs.reshape(-1, 12)
    obs_mean = obs_flat.mean(axis=0)
    obs_std = obs_flat.std(axis=0) + 1e-6
    obs_norm = ((obs_flat - obs_mean) / obs_std).astype(np.float32)

    # 1. Single-step targets for Behavior Cloning: (9000, 3)
    bc_targets = act.reshape(-1, 3).astype(np.float32)

    # 2. 8-step chunk targets for mini-ACT: (9000, 8 * 3)
    act_chunks = np.zeros((N, T, CHUNK_SIZE, 3), dtype=np.float32)
    for ep in range(N):
        for t in range(T):
            end = min(t + CHUNK_SIZE, T)
            chunk = act[ep, t:end]
            if len(chunk) < CHUNK_SIZE:
                pad = np.repeat(act[ep, -1:], CHUNK_SIZE - len(chunk), axis=0)
                chunk = np.concatenate([chunk, pad], axis=0)
            act_chunks[ep, t] = chunk
    act_targets = act_chunks.reshape(-1, CHUNK_SIZE * 3)

    return obs_norm, bc_targets, act_targets, obs_mean, obs_std


def train_model(X, Y, name, epochs=60, batch_size=256):
    model = MLPPolicy(X.shape[1], Y.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    X_t = torch.from_numpy(X)
    Y_t = torch.from_numpy(Y)
    n = len(X)
    losses = []

    t0 = time.time()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n)
        ep_loss = 0.0
        batches = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            pred = model(X_t[idx])
            loss = loss_fn(pred, Y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            batches += 1
        losses.append(ep_loss / batches)

    print(f"[OK] Trained {name:<14} | Final MSE: {losses[-1]:.6f} | Time: {time.time()-t0:.2f}s")
    return model.eval(), losses


def evaluate_policy(policy, obs_mean, obs_std, is_chunked=False, sensor_noise=0.0, num_eval=50):
    rng = np.random.default_rng(999)  # Unseen test targets
    mj_model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    mj_data = mujoco.MjData(mj_model)
    ee_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")

    final_errors_mm = []
    smoothness_list = []

    for _ in range(num_eval):
        mujoco.mj_resetData(mj_model, mj_data)
        mj_data.qpos[:] = [
            rng.uniform(-0.4, 0.4),
            rng.uniform(0.2, 0.6),
            rng.uniform(0.6, 1.1),
        ]
        mujoco.mj_forward(mj_model, mj_data)

        target_pos = np.array([
            rng.uniform(0.22, 0.45),
            rng.uniform(-0.25, 0.25),
            rng.uniform(0.25, 0.55),
        ])
        mj_data.mocap_pos[0] = target_pos

        # Buffer for ACT Temporal Ensembling: stores predicted actions for future steps
        chunk_history = [[] for _ in range(EPISODE_STEPS + CHUNK_SIZE)]
        cmds = []

        for step in range(EPISODE_STEPS):
            ee_pos = mj_data.site_xpos[ee_id].copy()
            obs = np.concatenate([mj_data.qpos, mj_data.qvel, ee_pos, target_pos])
            if sensor_noise > 0.0:
                obs = obs + rng.normal(0.0, sensor_noise, size=obs.shape)

            obs_norm = ((obs - obs_mean) / obs_std).astype(np.float32)
            with torch.no_grad():
                out = policy(torch.from_numpy(obs_norm).unsqueeze(0)).squeeze(0).numpy()

            if not is_chunked:
                cmd = out
            else:
                chunk = out.reshape(CHUNK_SIZE, 3)
                for k in range(CHUNK_SIZE):
                    chunk_history[step + k].append(chunk[k])
                # Exponentially weighted average of overlapping predictions (Temporal Ensembling)
                preds = np.array(chunk_history[step])
                weights = np.exp(-0.5 * np.arange(len(preds)))
                weights /= weights.sum()
                cmd = (weights[:, None] * preds).sum(axis=0)

            cmds.append(cmd)
            mj_data.ctrl[:] = cmd
            for _ in range(FRAME_SKIP):
                mj_data.qfrc_applied[:] = mj_data.qfrc_bias
                mujoco.mj_step(mj_model, mj_data)

        err_mm = np.linalg.norm(target_pos - mj_data.site_xpos[ee_id]) * 1000.0
        final_errors_mm.append(err_mm)
        cmds = np.array(cmds)
        smoothness_list.append(np.mean(np.linalg.norm(np.diff(cmds, axis=0), axis=1)))

    final_errors_mm = np.array(final_errors_mm)
    success_rate = 100.0 * np.mean(final_errors_mm < 10.0)  # Within 1 cm of target
    return float(np.mean(final_errors_mm)), float(success_rate), float(np.mean(smoothness_list))


if __name__ == "__main__":
    X, Y_bc, Y_act, obs_mean, obs_std = build_datasets()

    bc_net, bc_losses = train_model(X, Y_bc, "1-Step BC")
    act_net, act_losses = train_model(X, Y_act, "8-Step ACT")

    # Save checkpoints + normalization stats
    torch.save({"state_dict": bc_net.state_dict(), "mean": obs_mean, "std": obs_std}, "03_imitation_vla/bc_arm.pt")
    torch.save({"state_dict": act_net.state_dict(), "mean": obs_mean, "std": obs_std}, "03_imitation_vla/act_arm.pt")

    print("\n=== Unseen 50-Target Benchmark (Success = Final Error < 10 mm) ===")
    print(f"{'Test Condition':<24} | {'1-Step BC (Err / Succ / Jitter)':<33} | {'8-Step ACT (Err / Succ / Jitter)'}")
    print("-" * 96)

    results = {}
    for label, noise in [("Clean Sensors", 0.0), ("Noisy Sensors (std=0.02)", 0.02)]:
        e_bc, s_bc, j_bc = evaluate_policy(bc_net, obs_mean, obs_std, is_chunked=False, sensor_noise=noise)
        e_act, s_act, j_act = evaluate_policy(act_net, obs_mean, obs_std, is_chunked=True, sensor_noise=noise)
        results[label] = ((e_bc, s_bc, j_bc), (e_act, s_act, j_act))
        print(f"{label:<24} | {e_bc:5.2f}mm / {s_bc:5.1f}% / {j_bc:.4f}       | {e_act:5.2f}mm / {s_act:5.1f}% / {j_act:.4f}")

    # Plot training loss + noisy sensor comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(bc_losses, label="1-Step BC", linewidth=2)
    axes[0].plot(act_losses, label="8-Step ACT", linestyle="--", linewidth=2)
    axes[0].set_yscale("log")
    axes[0].set_title("Imitation Learning Training Loss (Log MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Bar chart of Noisy Sensor Error & Jitter reduction
    bc_noisy, act_noisy = results["Noisy Sensors (std=0.02)"]
    metrics = ["Final Error (mm)", "Command Jitter (x100)"]
    bc_vals = [bc_noisy[0], bc_noisy[2] * 100]
    act_vals = [act_noisy[0], act_noisy[2] * 100]
    x = np.arange(len(metrics))
    w = 0.35
    axes[1].bar(x - w / 2, bc_vals, w, label="1-Step BC", color="#dc2626")
    axes[1].bar(x + w / 2, act_vals, w, label="8-Step ACT + Ensembling", color="#16a34a")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics)
    axes[1].set_title("Noisy Sensor Robustness (Lower is Better)")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("03_imitation_vla/bc_vs_act.png", dpi=150)
    print("\nSaved benchmark plot -> 03_imitation_vla/bc_vs_act.png")
