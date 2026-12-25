import time
import mujoco
import mujoco.viewer

# 1. Load the static blueprint (model) and the live state (data)
model = mujoco.MjModel.from_xml_path("01_mujoco_control/cartpole.xml")
data = mujoco.MjData(model)

# 2. Tilt the pole slightly (0.1 radians ≈ 5.7 degrees) so gravity pulls it down
data.qpos[1] = 0.1

# 3. Open the 3D window and run physics for 5 seconds
with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()
    while viewer.is_running() and (time.time() - start) < 5.0:
        # Advance physics by 1 tiny step (0.002 seconds)
        mujoco.mj_step(model, data)
        # Update the 3D screen
        viewer.sync()
        time.sleep(model.opt.timestep)

print(f"Final cart position (m): {data.qpos[0]:.3f}")
print(f"Final pole angle (rad):  {data.qpos[1]:.3f}")
