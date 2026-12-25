import numpy as np
import scipy.linalg
import matplotlib.pyplot as plt
import mujoco

model = mujoco.MjModel.from_xml_path("01_mujoco_control/cartpole.xml")
data = mujoco.MjData(model)

# 1. Compute optimal LQR gain K
mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)
nx, nu = 2 * model.nv, model.nu
A = np.zeros((nx, nx))
B = np.zeros((nx, nu))
mujoco.mjd_transitionFD(model, data, 1e-6, True, A, B, None, None)

Q = np.diag([10.0, 100.0, 1.0, 10.0])
R = np.array([[0.1]])
P = scipy.linalg.solve_discrete_are(A, B, Q, R)
K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


def run_test(kick_force, duration=6.0):
    """Run LQR for `duration` seconds with a 0.05s horizontal kick at t=2.0s."""
    mujoco.mj_resetData(model, data)
    data.qpos[1] = 0.15  # Start tilted ~8.6 degrees

    steps = int(duration / model.opt.timestep)
    times, positions, angles, forces = [], [], [], []

    for step in range(steps):
        t = step * model.opt.timestep
        cart_pos = data.qpos[0]
        pole_angle = (data.qpos[1] + np.pi) % (2 * np.pi) - np.pi
        state = np.array([cart_pos, pole_angle, data.qvel[0], data.qvel[1]])

        u = float(np.clip(-(K @ state)[0], -30.0, 30.0))
        data.ctrl[0] = u
        data.qfrc_applied[0] = kick_force if (2.0 <= t < 2.05) else 0.0

        mujoco.mj_step(model, data)

        times.append(t)
        positions.append(cart_pos)
        angles.append(np.degrees(pole_angle))
        forces.append(u)

    return np.array(times), np.array(positions), np.array(angles), np.array(forces)


# 2. Run a survivable kick (15 N) and a strong kick (50 N)
t1, x1, ang1, u1 = run_test(kick_force=15.0)
t2, x2, ang2, u2 = run_test(kick_force=50.0)

print(f"15 N kick -> Max angle after kick: {np.max(np.abs(ang1[t1 >= 2.0])):.2f} deg")
print(f"50 N kick -> Max angle after kick: {np.max(np.abs(ang2[t2 >= 2.0])):.2f} deg")

# 3. Save a 3-panel comparison plot
fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)

axes[0].plot(t1, ang1, label="15 N kick")
axes[0].plot(t2, ang2, label="50 N kick", linestyle="--")
axes[0].axvline(2.0, color="red", linestyle=":", label="Kick at t=2.0s")
axes[0].set_ylabel("Pole Angle (deg)")
axes[0].set_title("Cart-Pole LQR Disturbance Rejection Benchmark")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(t1, x1, label="15 N kick")
axes[1].plot(t2, x2, label="50 N kick", linestyle="--")
axes[1].axvline(2.0, color="red", linestyle=":")
axes[1].set_ylabel("Cart Position (m)")
axes[1].grid(True, alpha=0.3)

axes[2].plot(t1, u1, label="15 N kick")
axes[2].plot(t2, u2, label="50 N kick", linestyle="--")
axes[2].axhline(30, color="gray", linestyle="-.", alpha=0.6, label="Motor limit (±30 N)")
axes[2].axhline(-30, color="gray", linestyle="-.", alpha=0.6)
axes[2].axvline(2.0, color="red", linestyle=":")
axes[2].set_ylabel("Motor Force (N)")
axes[2].set_xlabel("Time (s)")
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("01_mujoco_control/lqr_benchmark.png", dpi=150)
print("Saved graph to 01_mujoco_control/lqr_benchmark.png")
