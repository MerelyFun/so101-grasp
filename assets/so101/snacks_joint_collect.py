import numpy as np
import mujoco as mj
import pi05_snacks_pilot as sim
from pi05_snacks_rollout_metrics import Score
CARTON = "snack_carton"

def score_actions(env, name, actions, *, states=None):
    score = Score(env, name)
    env.physics_step = score.step
    for cmd in actions:
        mj.mj_forward(env.model, env.data)
        if states is not None:
            states.append(env.joint_state().copy())
        env.step(0.05, joints=cmd[:5], jaw=cmd[5], linear=True)
    mj.mj_forward(env.model, env.data)
    env.physics_step = env._step_physics
    return score.result()
