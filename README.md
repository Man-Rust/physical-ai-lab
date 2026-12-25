# Physical AI Lab

Hands-on robotics, optimal control, and reinforcement learning benchmarks built from scratch in **MuJoCo** and **PyTorch**.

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

## Quickstart (Linux / `uv`)

```bash
# 1. Interactive PD / LQR Cart-Pole viewer
uv run python 01_mujoco_control/03_balance_lqr.py

# 2. Train PyTorch PPO from scratch & run LQR vs. PPO benchmark
uv run python 01_mujoco_control/07_ppo_cartpole.py

# 3. Interactive 3-DOF Arm (double-click green ball, Ctrl + Right-Click drag)
uv run python 01_mujoco_control/06_arm_ik_interactive.py
```

## Roadmap
- [x] **01_mujoco_control:** Cart-Pole PD/LQR, from-scratch PyTorch PPO, 3-DOF Jacobian IK
- [ ] **02_rl_locomotion:** 12-DOF Quadruped RL locomotion & domain randomization
- [ ] **03_imitation_vla:** Visuomotor imitation learning (ACT / Diffusion / SmolVLA via LeRobot)
- [ ] **04_cpp_inference:** Deterministic C++ ONNX Runtime policy deployment
