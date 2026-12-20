"""Read-only scoring for continuous two-fruit rollouts on either snack table."""

import mujoco as mj
import numpy as np


FRUITS = ("apple", "banana")


class Score:
    """Install step as env.physics_step after settling. Never feed scores to the policy."""

    def __init__(self, env, fruit):
        self.targets = (*FRUITS, "snack_carton") if fruit == "snack_carton" else FRUITS
        if fruit not in self.targets:
            raise ValueError(f"Unsupported target {fruit!r}")
        self.env, self.fruit = env, fruit
        m, data = env.model, env.data
        self.dt = float(m.opt.timestep)
        self.initial_warning = data.warning.number.copy()
        self.jaws = env.fracture.jaw_bits
        self.tray = m.body("snack_tray").id
        self.items = {m.body(name).id: name for name in (*FRUITS, "snack_carton")}
        for body, bond in env.fracture.bond_by_body.items():
            self.items[body] = m.eq(bond).name
        self.flex = {i: mj.mj_id2name(m, mj.mjtObj.mjOBJ_FLEX, i) for i in range(m.nflex)}
        self.broken = {bond for bond in env.fracture.dof_by_bond if not data.eq_active[bond]}
        self.touched, self.pinched, self.tray_contacts = set(), set(), set()
        self.base_z = {name: float(data.body(name).xpos[2]) for name in self.targets}
        self.peak = dict.fromkeys(self.targets, 0.)
        self.run = dict.fromkeys(self.targets, 0)
        self.longest = dict.fromkeys(self.targets, 0)
        self.lifted = set()
        self.first_lift = None
        self.stable_steps = 0

    def step(self, model, data):
        # ChipFracture.step includes the sole mj_step, even after a failed grasp.
        self.broken.update(self.env.fracture.step(data))
        hits = {}
        on_floor = False
        bodies = model.geom_bodyid
        for pair in data.contact:
            if pair.efc_address < 0:
                continue
            g0, g1 = pair.geom
            a = bodies[g0] if g0 >= 0 else -1
            b = bodies[g1] if g1 >= 0 else -1
            if a in self.jaws or a == self.tray:
                actor, geom, other, side = a, g0, b, 1
            elif b in self.jaws or b == self.tray:
                actor, geom, other, side = b, g1, a, 0
            else:
                continue
            obj = self.items.get(other) if other >= 0 else self.flex.get(pair.flex[side])
            if obj is None:
                continue
            if actor == self.tray:
                self.tray_contacts.add(obj)
                if obj == self.fruit and geom == self.env.tray_floor:
                    on_floor = True
            else:
                self.touched.add(obj)
                hits[obj] = hits.get(obj, 0) | self.jaws[actor]
                if hits[obj] == 3:
                    self.pinched.add(obj)

        for name in self.targets:
            rise = float(data.body(name).xpos[2]) - self.base_z[name]
            self.peak[name] = max(self.peak[name], rise)
            held = hits.get(name) == 3 and rise >= .020
            self.run[name] = self.run[name] + 1 if held else 0
            self.longest[name] = max(self.longest[name], self.run[name])
            if self.run[name] * self.dt >= .15:
                self.lifted.add(name)
        if self.first_lift is None and self.lifted:
            self.first_lift = next(iter(self.lifted)) if len(self.lifted) == 1 else "both"

        # A rim touch or any interruption restarts the terminal hold clock.
        placed = on_floor and self.env.measure_placement(self.fruit)["placed"]
        self.stable_steps = self.stable_steps + 1 if placed else 0

    def result(self):
        target = self.fruit
        final = self.env.measure_placement(target)
        stable_s = self.stable_steps * self.dt if final["placed"] else 0.
        wrong_lift = bool(self.lifted - {target})
        other_contacts = sorted(self.touched - {target})
        other_tray = sorted(self.tray_contacts - {target})
        warning = bool(np.any(self.env.data.warning.number != self.initial_warning))
        # Match the demonstration audit's strict exclusion of collateral contact.
        success = (target in self.lifted and stable_s >= 1. and not wrong_lift
                   and not other_contacts and not other_tray and not self.broken and not warning)
        return dict(
            success=success, first_lift=self.first_lift, target_lifted=target in self.lifted,
            wrong_lift=wrong_lift, peak_mm=self.peak[target] * 1000,
            held_seconds=self.longest[target] * self.dt, target_contact=target in self.touched,
            target_pinched=target in self.pinched, stable_seconds=stable_s, final_placement=final,
            non_target_contacts=other_contacts, non_target_pinches=sorted(self.pinched - {target}),
            non_target_tray_contacts=other_tray,
            broken_chips=[self.env.model.eq(i).name for i in sorted(self.broken)],
            mujoco_warning=warning,
        )
