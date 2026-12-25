# Physical AI Lab

Hands-on robotics, optimal control, and reinforcement learning benchmarks built from scratch in **MuJoCo**, **PyTorch**, and **Modern C++**.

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

**Engineering Notes:**
- **MuJoCo Contact Friction Fix:** Randomizing only floor friction initially had zero effect because MuJoCo's default contact combination uses `max(geom1, geom2)`. Randomizing both the floor and all 4 foot geoms exposed the open-loop trot's failure on ice (`2.0 s` collapse) and proved DR-PPO's 100% survival.
- **Reward Shaping for Drift:** Increasing lateral velocity and yaw-rate penalties cut sideways drift under heavy +25% payload and 35 N shoves by **52%** (`0.98 m → 0.47 m`).

---

## Quickstart (Linux / `uv`)

```bash
# Project 1: Cart-Pole LQR vs PPO & Interactive 3-DOF Arm IK
uv run python 01_mujoco_control/03_balance_lqr.py
uv run python 01_mujoco_control/07_ppo_cartpole.py
uv run python 01_mujoco_control/06_arm_ik_interactive.py

# Project 2: 12-DOF Quadruped Trot, Residual PPO & Stress Benchmark
uv run python 02_rl_locomotion/02_trot_gait.py
uv run python 02_rl_locomotion/04_play_quadruped.py
uv run python 02_rl_locomotion/05_dr_benchmark.py
```

## Roadmap
- [x] **01_mujoco_control:** Cart-Pole PD/LQR, from-scratch PyTorch PPO, 3-DOF Jacobian IK
- [x] **02_rl_locomotion:** 12-DOF Quadruped open-loop trot, Residual PPO, Domain Randomization
- [ ] **04_cpp_inference:** Deterministic C++20 ONNX Runtime policy deployment & safety watchdog
- [ ] **03_imitation_vla:** Visuomotor imitation learning (ACT / Diffusion / SmolVLA via LeRobot)
