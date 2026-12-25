import time
import numpy as np
import scipy.linalg
import mujoco
import mujoco.viewer

# 1. Load the robot blueprint
model = mujoco.MjModel.from_xml_path("01_mujoco_control/cartpole.xml")
data = mujoco.MjData(model)

# 2. Ask MuJoCo to measure the physics (A and B) right at the upright position (all zeros)
mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)

nx = 2 * model.nv  # 4 states: [cart_pos, pole_angle, cart_vel, pole_vel]
nu = model.nu      # 1 motor:  [slide_motor]
A = np.zeros((nx, nx))
B = np.zeros((nx, nu))

# MuJoCo nudges each joint/motor slightly to measure how the robot reacts
mujoco.mjd_transitionFD(model, data, 1e-6, True, A, B, None, None)

# 3. Tell LQR what we care about (Q = state error penalty, R = motor effort penalty)
# Order: [cart_pos, pole_angle, cart_vel, pole_vel]
Q = np.diag([10.0, 100.0, 1.0, 10.0])
R = np.array([[0.1]])

# 4. Solve for the mathematically optimal gains K
P = scipy.linalg.solve_discrete_are(A, B, Q, R)
K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)

print("Old guessed gains:  [10.00, 100.00, 10.00, 20.00]")
print("Optimal LQR gains: ", np.round(-K[0], 2))
print("-" * 55)

# 5. Start tilted ~11.5 degrees and run the simulation
data.qpos[1] = 0.2

with mujoco.viewer.launch_passive(model, data) as viewer:
    step = 0
    while viewer.is_running():
        step_start = time.time()

        cart_pos = data.qpos[0]
        pole_angle = (data.qpos[1] + np.pi) % (2 * np.pi) - np.pi
        cart_vel = data.qvel[0]
        pole_vel = data.qvel[1]

        # Compute optimal motor force: u = -K * state
        state = np.array([cart_pos, pole_angle, cart_vel, pole_vel])
        force = float(-(K @ state)[0])
        data.ctrl[0] = np.clip(force, -30.0, 30.0)

        # At t = 2.0s (step 1000), inject a 15 N horizontal kick for 0.05s (25 steps)
        if 1000 <= step < 1025:
            data.qfrc_applied[0] = 15.0
            if step == 1000:
                print(">>> KICK! Applied 15 N push to the cart!")
        else:
            data.qfrc_applied[0] = 0.0

        mujoco.mj_step(model, data)
        viewer.sync()

        if step % 250 == 0:
            print(f"t={step*0.002:4.1f}s | cart: {cart_pos:+.3f} m | angle: {pole_angle:+.3f} rad | force: {data.ctrl[0]:+.2f} N")
        step += 1

        sleep_time = model.opt.timestep - (time.time() - step_start)
        if sleep_time > 0:
            time.sleep(sleep_time)
