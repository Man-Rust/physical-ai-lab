import time
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import mujoco
import mujoco.viewer

MODEL_PATH = "01_mujoco_control/arm3dof.xml"
CKPT_PATH = "03_imitation_vla/act_arm.pt"
CHUNK_SIZE = 8
FRAME_SKIP = 10


class MLPPolicy(nn.Module):
    def __init__(self, in_dim=12, out_dim=CHUNK_SIZE * 3):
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


if __name__ == "__main__":
    ckpt = torch.load(CKPT_PATH, weights_only=False)
    policy = MLPPolicy()
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    obs_mean, obs_std = ckpt["mean"], ckpt["std"]

    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")

    data.qpos[:] = [0.0, 0.4, 0.8]
    data.mocap_pos[0] = [0.35, 0.0, 0.40]
    mujoco.mj_forward(model, data)

    # Rolling queue of future action predictions for live Temporal Ensembling
    future_buf = deque([[] for _ in range(CHUNK_SIZE)], maxlen=CHUNK_SIZE)
    cmd = data.qpos.copy()

    print("Neural Network ACT Arm Live! Double-click GREEN ball -> Ctrl + Right-Click Drag.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        step = 0
        while viewer.is_running():
            step_start = time.time()

            if step % FRAME_SKIP == 0:
                ee_pos = data.site_xpos[ee_id].copy()
                target_pos = data.mocap_pos[0].copy()
                obs = np.concatenate([data.qpos, data.qvel, ee_pos, target_pos])
                obs_norm = ((obs - obs_mean) / obs_std).astype(np.float32)

                with torch.no_grad():
                    chunk = policy(torch.from_numpy(obs_norm).unsqueeze(0)).squeeze(0).numpy().reshape(CHUNK_SIZE, 3)

                for k in range(CHUNK_SIZE):
                    future_buf[k].append(chunk[k])

                preds = np.array(future_buf.popleft())
                future_buf.append([])
                weights = np.exp(-0.5 * np.arange(len(preds)))
                weights /= weights.sum()
                cmd = (weights[:, None] * preds).sum(axis=0)

            data.qfrc_applied[:] = data.qfrc_bias
            data.ctrl[:] = cmd
            mujoco.mj_step(model, data)
            viewer.sync()

            if step % 250 == 0:
                err_mm = np.linalg.norm(data.mocap_pos[0] - data.site_xpos[ee_id]) * 1000.0
                print(f"ACT neural net error: {err_mm:5.2f} mm")
            step += 1

            sleep_time = model.opt.timestep - (time.time() - step_start)
            if sleep_time > 0:
                time.sleep(sleep_time)
