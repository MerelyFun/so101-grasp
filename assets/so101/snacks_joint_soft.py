import numpy as np
import mujoco as mj
import pi05_snacks_pilot as sim
from pi05_snacks_rollout_metrics import Score
def verts(m, d, name):
    i = mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, name)
    assert i >= 0
    a = m.flex_vertadr[i]
    return d.flexvert_xpos[a : a + m.flex_vertnum[i]]

specs = {
    "chips_bag": (201, -113, 16, 18, 0, 1.05, 0.22),
    "soft_bread": (306, -154, 6, 32, 0, 0.86, 0.05),
    "jelly_pouch": (205, 6, -2, 12, -30, 0.51, -0.07),
}

def score_actions(env, name, actions, frames=None, trace=False):
    m, d = env.model, env.data
    v = verts(m, d, name)
    origin = v.mean(0).copy()
    i = mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, name)
    jaws = {m.body("gripper").id: 1, m.body("moving_jaw_so101_v1").id: 2}
    others = {m.body(k).id: k for k in ["apple", "banana", "snack_carton"]}
    others.update({k: "chip" for k in env.fracture.bond_by_body})
    flexes = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, j) for j in range(m.nflex)]
    j1, j2 = jaws.keys()
    broken = False
    touched = set()
    peak = held = run = stable = mask = contact = pinched = 0
    floor = False
    realstep = env.physics_step

    def step(m, d):
        nonlocal floor, mask, broken, contact, pinched, peak, held, run
        broken |= bool(env.fracture.step(d))
        mask = 0
        floor = False
        for p in (
            d.contact[k]
            for k in np.flatnonzero(
                (d.contact.flex == i).any(1)
                | (
                    (m.geom_bodyid[d.contact.geom] == j1)
                    | (m.geom_bodyid[d.contact.geom] == j2)
                ).any(1)
            )
        ):
            if p.efc_address < 0:
                continue
            a, b = p.geom
            if a < 0:
                a, b = b, a
            if a < 0:
                continue
            if b < 0:
                k = max(p.flex)
                if k == i:
                    mask |= jaws.get(m.geom_bodyid[a], 0)
                    floor |= bool(a == env.tray_floor)
                elif m.geom_bodyid[a] in jaws and k >= 0:
                    touched.add(flexes[k])
            else:
                A, B = m.geom_bodyid[a], m.geom_bodyid[b]
                if A in jaws and B in others:
                    touched.add(others[B])
                if B in jaws and A in others:
                    touched.add(others[A])
        rise = v[:, 2].mean() - origin[2]
        peak = max(peak, rise)
        contact |= mask
        pinched |= int(mask == 3)
        run = run + 1 if mask == 3 and rise >= 0.02 and v[:, 2].min() > 0.001 else 0
        held = max(held, run)

    env.physics_step = step
    prior = v.copy()
    try:
        for j, a in enumerate(actions):
            mj.mj_forward(m, d)
            if frames is not None:
                frames["states"].append(env.joint_state().copy())
                if j == 0 and "overhead" not in frames:
                    for camera in sim.CAMERAS:
                        frames[camera] = env.camera_image(camera).copy()
            env.step(sim.DT, joints=a[:5], jaw=a[5], linear=True)
            margin = (
                env.tray_half_size_xy_m
                - np.abs(v[:, :2] - d.geom_xpos[env.tray_floor, :2]).max(0)
            ).min() - m.flex_radius[i]
            speed = np.linalg.norm(v - prior, axis=1).mean() / sim.DT
            prior[:] = v
            stable = (
                stable + 1 if floor and not mask and margin >= 0 and speed < 0.01 else 0
            )

            if trace and j in [33, 45, 63, 90, 106, 118, 155]:
                print(
                    name,
                    j,
                    (v.mean(0) * 1000).round(2),
                    mask,
                    contact,
                    held,
                    round(margin * 1000, 2),
                    floor,
                    round(speed * 1000, 2),
                    flush=True,
                )
    finally:
        env.physics_step = realstep
    return dict(
        success=bool(
            held >= 75
            and stable >= 20
            and not touched
            and not broken
            and not d.warning.number.any()
        ),
        target_lifted=bool(held >= 75),
        target_pinched=bool(pinched),
        target_contact=bool(contact),
        peak_mm=float(peak * 1000),
        held_seconds=held * 0.002,
        stable_frames=stable,
        margin_mm=float(margin * 1000),
        center_mm=(v.mean(0) * 1000).tolist(),
        floor=bool(floor),
        non_target_contacts=sorted(touched),
        broken=broken,
    )
