# Physical AI Lab

Hands-on robotics, optimal control, reinforcement learning, imitation learning, and C++20 edge inference benchmarks built from scratch in **MuJoCo**, **PyTorch**, and **Modern C++**.

---

## Project 1: Classical Control vs. Reinforcement Learning (`01_mujoco_control/`)

### 1. Cart-Pole: Optimal LQR vs. From-Scratch PyTorch PPO
Built a custom MuJoCo Cart-Pole (`cartpole.xml`), derived optimal state-feedback gains via discrete-time LQR (`mjd_transitionFD` + `solve_discrete_are`), and benchmarked it head-to-head against an Actor-Critic PPO policy trained from scratch in PyTorch (50 Hz policy over 500 Hz physics, ~93 s on CPU, reaching `249.3 / 250` mean episode reward).

| Scenario | LQR (500 Hz Math) Max Tilt | PPO (50 Hz Neural Net) Max Tilt |
| :--- | :---: | :---: |
| **15 N Horizontal Kick** | `1.95°` | `2.34°` |
| **50 N Horizontal Kick** | `8.81°` | `12.41°` |
| **25° Initial Tilt + 30 N Kick** | `3.25°` | `4.94°` |

![LQR vs PPO Comparison](01_mujoco_control/lqr_vs_ppo.png)

### 2. 3-DOF Robot Arm: Damped Least-Squares Jacobian IK
Implemented a real-time 3-DOF manipulator (`arm3dof.xml`) with gravity compensation (`qfrc_bias`) and damped least-squares Jacobian Inverse Kinematics:
- **Moving 3D circular trajectory:** `~11–13 mm` dynamic tracking lag with automatic disturbance recovery.
- **Interactive mouse target (`06_arm_ik_interactive.py`):** **`0.00 mm`** steady-state error inside the workspace, with smooth singularity handling at full reach.

---

## Project 2: 12-DOF Quadruped Locomotion & Residual PPO (`02_rl_locomotion/`)

Designed a 12-DOF Spot-style quadruped (`quadruped.xml`) with 3 actuators per leg (hip abduction, thigh, knee), implemented a diagonal open-loop trot baseline, and trained a closed-loop **Residual PPO** policy (35-dim proprioceptive + virtual IMU observation space, 12-dim residual action space) with **Domain Randomization** (mass `0.8x–1.3x`, real ice/floor+foot friction `0.30–1.30`, and 35 N external impulses).

| Scenario (6.0 s Walk) | Blind Trot (Dist / Drift / Survival) | DR-PPO AI (Dist / Drift / Survival) |
| :--- | :---: | :---: |
| **Normal Floor (3× 25 N Shoves)** | `+3.24 m` / `0.64 m` (6.0 s) | **`+4.11 m`** / `0.68 m` (6.0 s) |
| **Slippery Ice (`mu=0.35`, 3× 25 N)** | `-0.16 m` / `0.06 m` (**Fell at 2.0 s**) | **`+3.82 m`** / `0.89 m` (**6.0 s**) |
| **Heavy +25% Mass (3× 35 N Shoves)** | `+2.92 m` / `0.98 m` (6.0 s) | **`+4.05 m`** / **`0.47 m`** (6.0 s) |

![Quadruped Benchmark](02_rl_locomotion/quadruped_benchmark.png)

---

## Project 3: Imitation Learning — 1-Step BC vs. Action Chunking (`03_imitation_vla/`)

Collected 150 expert trajectories (9,000 state-action steps, `0.00 mm` teacher error) from the 3-DOF Jacobian IK arm, then trained and benchmarked **1-Step Behavior Cloning (BC)** against an **8-Step Action Chunking Policy (mini-ACT)** with exponential **Temporal Ensembling** across 50 unseen 3D targets.

| Test Condition (50 Unseen Targets) | 1-Step BC (Err / Succ / Jitter) | 8-Step ACT (Err / Succ / Jitter) |
| :--- | :---: | :---: |
| **Clean Sensors** | `47.15 mm` / `18.0%` / `0.0236` | **`8.24 mm`** / **`74.0%`** / **`0.0105`** |
| **Noisy Sensors (`std=0.02`)** | `143.50 mm` / `0.0%` / `0.2118` | **`26.92 mm`** / **`4.0%`** / **`0.0633`** |

![BC vs ACT Comparison](03_imitation_vla/bc_vs_act.png)

---

## Project 4: Zero-Allocation C++20 Policy Engine & Safety Watchdog (`04_cpp_inference/`)

Exported the trained 12-DOF quadruped actor (`22,668` float32 parameters) to **ONNX** (`opset 18`) and raw binary weights, then built a zero-dependency, zero-heap-allocation **C++20 inference engine** wrapped with a real-time **Safety Watchdog** (catches `NaN`/`Inf` and out-of-bounds sensor spikes, clamps motor commands to `[-1, 1]`, and triggers safe E-Stop zeroing).

| Metric (10,000 Single-Step Calls) | Python / PyTorch | C++20 Engine + Watchdog |
| :--- | :---: | :---: |
| **Mean Latency** | `11.79 µs` | **`7.62 µs`** (`-35%`) |
| **p50 Latency** | `11.63 µs` | **`7.43 µs`** (`-36%`) |
| **p99 Latency** | `14.27 µs` | **`8.97 µs`** (`-37%`) |
| **PyTorch Parity (10 Golden Vectors)** | Reference | **`0.0000001` max abs error** |
| **Fault Injection (`NaN` + `999.0` spike)** | — | **2/2 E-Stop trips caught** |

---

## Quickstart (Linux / `uv` + `g++`)

```bash
# Project 1: Cart-Pole LQR vs PPO & Interactive 3-DOF Arm IK
uv run python 01_mujoco_control/03_balance_lqr.py
uv run python 01_mujoco_control/07_ppo_cartpole.py
uv run python 01_mujoco_control/06_arm_ik_interactive.py

# Project 2: 12-DOF Quadruped Trot, Residual PPO & Stress Benchmark
uv run python 02_rl_locomotion/02_trot_gait.py
uv run python 02_rl_locomotion/04_play_quadruped.py
uv run python 02_rl_locomotion/05_dr_benchmark.py

# Project 3: Imitation Learning (BC vs ACT) & Live Neural Arm Viewer
uv run python 03_imitation_vla/01_collect_demos.py
uv run python 03_imitation_vla/02_train_bc_vs_act.py
uv run python 03_imitation_vla/03_play_act_arm.py

# Project 4: Export Policy & Run C++20 Inference Engine + Watchdog
uv run python 04_cpp_inference/01_export_policy.py
make -C 04_cpp_inference && ./04_cpp_inference/inference_engine
```

## Roadmap
- [x] **01_mujoco_control:** Cart-Pole PD/LQR, from-scratch PyTorch PPO, 3-DOF Jacobian IK
- [x] **02_rl_locomotion:** 12-DOF Quadruped open-loop trot, Residual PPO, Domain Randomization
- [x] **03_imitation_vla:** Behavior Cloning vs. 8-Step Action Chunking (mini-ACT) + Temporal Ensembling
- [x] **04_cpp_inference:** ONNX export, zero-allocation C++20 inference engine & Safety Watchdog
