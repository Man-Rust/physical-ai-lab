import time
import numpy as np
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("02_rl_locomotion/quadruped.xml")
data = mujoco.MjData(model)

# Reset the dog directly into our saved "stand" keyframe (key index 0)
mujoco.mj_resetDataKeyframe(model, data, 0)

# Save the standing joint targets (all 12 motors)
stand_pose = data.ctrl.copy()

print(f"Loaded Quadruped! Motors: {model.nu} | State size (qpos): {model.nq}")
print("Double-click the yellow body, then hold Ctrl + Right-Click Drag to push it!")

with mujoco.viewer.launch_passive(model, data) as viewer:
    step = 0
    while viewer.is_running():
        step_start = time.time()

        # Hold the standing joint angles
        data.ctrl[:] = stand_pose

        mujoco.mj_step(model, data)
        viewer.sync()

        if step % 250 == 0:
            height = data.qpos[2]
            print(f"t={step*0.002:4.1f}s | body height: {height:.3f} m | x: {data.qpos[0]:+.3f} m")
        step += 1

        sleep_time = model.opt.timestep - (time.time() - step_start)
        if sleep_time > 0:
            time.sleep(sleep_time)
