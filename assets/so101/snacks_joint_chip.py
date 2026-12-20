import numpy as np
import mujoco as mj
import pi05_snacks_pilot as sim
from pi05_snacks_rollout_metrics import Score
def step(env, cmd):
    mj.mj_forward(env.model, env.data)
    env.step(0.05, joints=cmd[:5], jaw=cmd[5], linear=True)

def inside(env, bond):
    m, d = env.model, env.data
    for body in (m.eq_obj1id[bond], m.eq_obj2id[bond]):
        gid = m.body_geomadr[body]
        mesh = m.geom_dataid[gid]
        addr = m.mesh_vertadr[mesh]
        xy = (
            m.mesh_vert[addr : addr + m.mesh_vertnum[mesh]]
            @ d.geom_xmat[gid].reshape(3, 3)[:2].T
        )
        offset = d.geom_xpos[gid, :2] - d.geom_xpos[env.tray_floor, :2]
        if np.any(np.abs(xy + offset) > env.tray_half_size_xy_m):
            return False
        a = m.body_dofadr[body]
        if (
            np.linalg.norm(d.qvel[a : a + 3]) >= 0.01
            or np.linalg.norm(d.qvel[a + 3 : a + 6]) >= 0.5
        ):
            return False
    return True

def score_actions(env, name, actions, *, states=None):
    m, d = env.model, env.data
    f = env.fracture
    bonds = list(f.dof_by_bond)
    wanted = {
        b
        for b in bonds
        if (m.eq(b).name == "chip_bond_trial") == (name == "table_chip")
    }
    ids = m.eq_obj1id[bonds]
    initial = d.xpos[ids, 2].copy()
    held = np.zeros(len(bonds), int)
    best = held.copy()
    stable = held.copy()
    peak = initial.copy()
    touched, pinched, placed, raised = set(), set(), set(), set()
    items = {m.body(n).id: n for n in ("apple", "banana", "snack_carton")}
    items.update(f.bond_by_body)
    tray = m.body("snack_tray").id

    def monitor(model, data):
        f.step(data)
        hits = {}
        on_floor = set()
        for c in data.contact:
            if c.efc_address < 0:
                continue
            for side in (0, 1):
                geom = c.geom[side]
                if geom < 0:
                    continue
                a = m.geom_bodyid[geom]
                if a not in f.jaw_bits and a != tray:
                    continue
                other = c.geom[1 - side]
                obj = (
                    items.get(m.geom_bodyid[other])
                    if other >= 0
                    else mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, c.flex[1 - side])
                )
                if obj is None:
                    continue
                if a == tray:
                    placed.add(obj)
                    if geom == env.tray_floor:
                        on_floor.add(obj)
                else:
                    touched.add(obj)
                    hits[obj] = hits.get(obj, 0) | f.jaw_bits[a]
                    if hits[obj] == 3:
                        pinched.add(obj)
        for i, b in enumerate(bonds):
            z = data.xpos[ids[i], 2]
            peak[i] = max(peak[i], z)
            lifted = z - initial[i] >= 0.02
            if lifted:
                raised.add(b)
            held[i] = held[i] + 1 if lifted and hits.get(b) == 3 else 0
            best[i] = max(best[i], held[i])
            stable[i] = (
                stable[i] + 1
                if b in on_floor and b not in hits and inside(env, b)
                else 0
            )

    prev = env.physics_step
    try:
        env.physics_step = monitor
        for cmd in actions:
            if states is not None:
                states.append(env.joint_state())
            step(env, cmd)
        mj.mj_forward(m, d)
    finally:
        env.physics_step = prev
    i = max(
        (i for i, b in enumerate(bonds) if b in wanted),
        key=lambda j: (best[j], peak[j] - initial[j]),
    )
    b = bonds[i]
    dt = m.opt.timestep
    broken = [m.eq(k).name for k in bonds if not d.eq_active[k]]

    def names(objs):
        return sorted(o if isinstance(o, str) else m.eq(o).name for o in objs)

    lift = bool(best[i] * dt >= 0.15)
    warning = bool(d.warning.number.any())
    success = bool(
        lift
        and stable[i] * dt >= 1
        and not (raised | placed | touched) - {b}
        and not warning
        and not broken
    )
    return dict(
        success=success,
        target_lifted=lift,
        held_seconds=float(best[i] * dt),
        peak_mm=float(1000 * (peak[i] - initial[i])),
        target_contact=bool(touched & wanted),
        target_pinched=bool(pinched & wanted),
        wrong_lift=bool(raised - {b}),
        stable_seconds=float(stable[i] * dt),
        broken_chips=broken,
        non_target_contacts=names(touched - {b}),
        non_target_tray_contacts=names(placed - {b}),
        mujoco_warning=warning,
        selected_chip=m.eq(b).name,
        final_xyz=d.xpos[ids[i]].tolist(),
    )
