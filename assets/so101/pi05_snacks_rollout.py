from pi05_snacks_preflight import RGB, STATE, configuration, frozen_policy
import pi05_snacks_pilot as sim
import numpy as np
def observe(envs):
    for env in envs:
        sim.mj.mj_forward(env.model, env.data)
    frames = {k: np.stack([env.camera_image(k) for env in envs]) for k in RGB}
    frames["states"] = np.stack([env.joint_state() for env in envs])
    return frames
