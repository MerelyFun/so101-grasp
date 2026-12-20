from hashlib import sha256
from pi05_snacks_data import SNACK_OBJECTS, SNACK_OPEN, SnackPolicyEnv
from snack_viewer import SOFT_SCENE, reset_scene
import mujoco as mj
import numpy as np
CAMERAS = ("overhead", "snack_overview")

HZ = 20

DT = 1 / HZ

SIZE = 224

def build_model(path, container):
    spec = mj.MjSpec.from_file(str(path))
    if container == "basket":
        # Same centre and floor height. Inside 144 x 116 mm, rim top 18 mm.
        tray = spec.body("snack_tray")
        geometry = [
            ((.076, .062, .002), (0, 0, .002)),
            ((.002, .062, .007), (-.074, 0, .011)),
            ((.002, .062, .007), (.074, 0, .011)),
            ((.072, .002, .007), (0, -.060, .011)),
            ((.072, .002, .007), (0, .060, .011)),
        ]
        for geom, (size, pos) in zip(tray.geoms, geometry, strict=True):
            geom.size[:], geom.pos[:] = size, pos
    model = spec.compile()
    if not np.isclose(model.opt.timestep * 25, DT):
        raise ValueError("Expected a 2 ms physics step")
    return model

def reset(env, seed, swap, *, offset_fruit=None, offset_mm=(0, 0)):
    """Same layout for both instructions, including passive soft-body settling."""
    rng = np.random.default_rng(seed)
    reset_scene(env.model, env.data)
    env.fracture.reset()
    env.steps = 0
    a, b = (env.data.joint(f"{name}_free").qpos for name in SNACK_OBJECTS)
    # First pair per scene reproduces the exact two layouts of the review.
    group = (seed - 50000) // 2
    if group:
        jitter = .004 if group == 1 else .007
        a[:2] += rng.uniform(-jitter, jitter, 2)
        b[:2] += rng.uniform(-jitter, jitter, 2)
        angle = np.deg2rad(rng.uniform(-4, 4)) / 2
        b[3:] = (np.cos(angle), 0, 0, np.sin(angle))
    if swap:
        a[:2], b[:2] = b[:2].copy(), a[:2].copy()
    if offset_fruit is not None:
        env.data.joint(f"{offset_fruit}_free").qpos[:2] += np.asarray(offset_mm) * .001
    mj.mj_forward(env.model, env.data)
    env.step(1.25, jaw=SNACK_OPEN)
    mj.mj_forward(env.model, env.data)
    signature = mj.mjtState.mjSTATE_INTEGRATION
    buf = np.empty(mj.mj_stateSize(env.model, signature))
    mj.mj_getState(env.model, env.data, buf, signature)
    return sha256(buf.tobytes() + env.fracture.overload_time.tobytes()).hexdigest()
