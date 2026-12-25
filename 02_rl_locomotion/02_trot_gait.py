import time
import numpy as np
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("02_rl_locomotion/quadruped.xml")
data = mujoco.MjData(model)

# Reset to standing pose
mujoco.mj_resetDataKeyframe(model, data, 0)

# Trot tuning parameters
FREQ = 2.2          # Steps per second (Hz)
STRIDE = 0.22       # How far each thigh swings forward/back (rad)
LIFT = 0.45         # How high each knee bends to clear the floor (rad)

# Standing neutral angles for each leg: [hip, thigh, calf]
BASE_THIGH = 0.65
BASE_CALF = -1.30


def leg_angles(phase):
    """Return [hip, thigh, calf] target angles for one leg at a given gait phase."""
    swing = max(0.0, np.sin(phase))       # > 0 when foot is lifting in the air
    thigh = BASE_THIGH + STRIDE * np.cos(phase)
    calf = BASE_CALF - LIFT * swing       # Bend knee more negative to lift foot
    return [0.0, thigh, calf]


with mujoco.viewer.launch_passive(model, data) as viewer:
    step = 0
    while viewer.is_running():
        step_start = time.time()
        t = step * model.opt.timestep

        # Smoothly ramp up motion over the first 0.5 seconds so it doesn't jerk
        ramp = min(1.0, t / 0.5)
        phase = 2.0 * np.pi * FREQ * t

        # Diagonal pairs are half a cycle (pi radians) apart
        pair_a = leg_angles(phase)           # Front-Left & Rear-Right
        pair_b = leg_angles(phase + np.pi)   # Front-Right & Rear-Left

        stand = [0.0, BASE_THIGH, BASE_CALF]
        fl = (1 - ramp) * np.array(stand) + ramp * np.array(pair_a)
        fr = (1 - ramp) * np.array(stand) + ramp * np.array(pair_b)
        rl = (1 - ramp) * np.array(stand) + ramp * np.array(pair_b)
        rr = (1 - ramp) * np.array(stand) + ramp * np.array(pair_a)

        # Send all 12 joint targets to the motors
        data.ctrl[0:3] = fl
        data.ctrl[3:6] = fr
        data.ctrl[6:9] = rl
        data.ctrl[9:12] = rr

        mujoco.mj_step(model, data)
        viewer.sync()

        if step % 250 == 0:
            x = data.qpos[0]
            h = data.qpos[2]
            vx = data.qvel[0]
            print(f"t={t:4.1f}s | distance x: {x:+.2f} m | speed: {vx:+.2f} m/s | height: {h:.3f} m")
        step += 1

        sleep_time = model.opt.timestep - (time.time() - step_start)
        if sleep_time > 0:
            time.sleep(sleep_time)
