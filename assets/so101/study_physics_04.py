"""Read-only all-item diagnostics for six-chip snack-table trials."""
from snacks_joint import score  # Initialize PyTorch before OSMesa.
import mujoco as mj
import numpy as np


from snacks_joint_chip import inside
from snacks_joint_soft import verts


class Monitor:
    def __init__(self, env):
        self.env = env
        m, d = env.model, env.data
        self.dt = float(m.opt.timestep)
        self.initial_warning = d.warning.number.copy()
        self.jaws = env.fracture.jaw_bits
        self.tray = m.body("snack_tray").id
        # MuJoCo uses geom -1 for flex surfaces, so reserve a false sentinel.
        self.actor = np.r_[np.isin(m.geom_bodyid,[*self.jaws,self.tray]),False]
        self.bonds = {m.eq(i).name:i for i in env.fracture.dof_by_bond}
        self.rigid = {m.body(n).id:n for n in ("apple", "banana", "snack_carton")}
        self.bodies = dict(self.rigid)
        self.bodies.update({b:m.eq(i).name for b,i in env.fracture.bond_by_body.items()})
        self.flex = {i:mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, i) for i in range(m.nflex)}
        self.vertices = {n:verts(m,d,n) for n in self.flex.values()}
        self.z = {n:d.xpos[b] for b,n in self.rigid.items()}
        self.z.update({n:d.xpos[m.eq_obj1id[i]] for n,i in self.bonds.items()})
        self.origin = self.heights()
        self.peak = dict.fromkeys(self.origin, 0.)
        self.run = dict.fromkeys(self.origin, 0)
        self.best = self.run.copy()
        self.contact, self.pinch, self.tray_hits = set(), set(), set()
        self.floor = set()
        self.steps = 0

    def heights(self):
        z = {n:float(p[2]) for n,p in self.z.items()}
        z.update({n:float(v[:,2].mean()) for n,v in self.vertices.items()})
        return z

    def observe(self, m, d):
        self.steps += 1
        hits = {}
        self.floor.clear()
        pairs = d.contact
        for index in np.flatnonzero(self.actor[pairs.geom].any(1) & (pairs.efc_address >= 0)):
            c = pairs[index]
            a,b = c.geom
            for g,o,side in ((a,b,1),(b,a,0)):
                if g < 0:
                    continue
                actor = m.geom_bodyid[g]
                if actor != self.tray and actor not in self.jaws:
                    continue
                item = self.bodies.get(m.geom_bodyid[o]) if o >= 0 else self.flex.get(c.flex[side])
                if not item:
                    continue
                if actor == self.tray:
                    self.tray_hits.add(item)
                    if g == self.env.tray_floor:
                        self.floor.add(item)
                else:
                    hits[item] = hits.get(item,0) | self.jaws[actor]
        for n,z in self.heights().items():
            rise = z - self.origin[n]
            self.peak[n] = max(rise,self.peak[n])
            if n in hits:
                self.contact.add(n)
            if hits.get(n) == 3:
                self.pinch.add(n)
            held = hits.get(n) == 3 and rise >= .02
            if held and n in self.vertices:
                held = self.vertices[n][:,2].min() > .001
            self.run[n] = self.run[n]+1 if held else 0
            self.best[n] = max(self.best[n],self.run[n])

    def final_in_tray(self,n):
        # Floor contact plus full footprint; chip helper also checks settling.
        if n not in self.floor:
            return False
        env = self.env
        if n in self.bonds:
            return inside(env,self.bonds[n])
        if n in self.vertices:
            center = env.data.geom_xpos[env.tray_floor,:2]
            radius = env.model.flex_radius[mj.mj_name2id(env.model,mj.mjtObj.mjOBJ_FLEX,n)]
            return bool(np.all(np.abs(self.vertices[n][:,:2]-center)+radius <= env.tray_half_size_xy_m))
        return bool(env.measure_placement(n)["fully_within_tray_rim"])

    def result(self, name, legacy):
        if not self.steps:
            raise ValueError("No physics steps observed")
        selected = legacy.get("selected_chip",name)
        if selected not in self.origin:
            raise ValueError(f"Untracked object: {selected}")
        d = self.env.data
        warning = bool(np.any(d.warning.number != self.initial_warning))
        broken = {n for n,i in self.bonds.items() if not d.eq_active[i]}
        items = {}
        for n in self.origin:
            held = self.best[n]*self.dt
            items[n] = dict(contact=n in self.contact, pinched=n in self.pinch,
                            peak_mm=self.peak[n]*1000, held_seconds=held, lifted=held>=.15,
                            tray_contact=n in self.tray_hits, final_floor=n in self.floor,
                            final_in_tray=self.final_in_tray(n),
                            broken=n in broken if n in self.bonds else None)
        def others(field):
            return sorted(n for n,x in items.items() if n!=selected and x[field])
        lifts = others("lifted")
        strict = bool(legacy["success"] and items[selected]["lifted"] and not
                      (lifts or others("contact") or others("tray_contact") or broken or warning))
        return dict(items=items, selected=selected, physics_steps=self.steps,
                    non_target_contacts=others("contact"), non_target_pinches=others("pinched"),
                    non_target_lifts=lifts, wrong_lift=bool(lifts),
                    non_target_tray_contacts=others("tray_contact"),
                    non_target_final_in_tray=others("final_in_tray"),
                    broken_chips=sorted(broken), mujoco_warning=warning, strict_success=strict)


def score_extra(env, name, actions):
    monitor = Monitor(env)
    original = env.physics_step

    def commands():
        # The legacy scorer installs its hook before iterating commands.
        hook = env.physics_step
        def observed(m,d):
            hook(m,d)
            monitor.observe(m,d)
        env.physics_step = observed
        yield from actions

    try:
        result = score(env,name,commands())
    finally:
        env.physics_step = original
    return dict(result,physics=monitor.result(name,result))
