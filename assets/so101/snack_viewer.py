"""Open the interactive SO-101 snack table in the MuJoCo viewer."""

import argparse
from pathlib import Path
from threading import Event
import time

import mujoco
import mujoco.viewer
import numpy as np


SCENE = Path(__file__).with_name("scene_snacks.xml")
SOFT_SCENE = Path(__file__).with_name("scene_snacks_soft.xml")

# Park the arm beside the work area so the snacks are visible from above.
READY_POSE = {
    "shoulder_pan": 1.02,
    "shoulder_lift": -0.54,
    "elbow_flex": -0.11,
    "wrist_flex": 1.65,
    "wrist_roll": 1.64,
    "gripper": 0.62,
}


def reset_scene(model, data):
    mujoco.mj_resetData(model, data)
    for joint, angle in READY_POSE.items():
        data.joint(joint).qpos[0] = angle
        data.actuator(joint).ctrl[0] = angle
    mujoco.mj_forward(model, data)


def load_scene(scene=SCENE):
    model = mujoco.MjModel.from_xml_path(str(scene))
    model.actuator_forcerange[model.actuator("gripper").id] = (-0.75, 0.75)
    data = mujoco.MjData(model)
    reset_scene(model, data)
    return model, data


class ChipFracture:
    """Release a chip's seam when a firm pinch overloads the bond."""

    contact_force = 0.02        # N per jaw
    fracture_force = 0.12       # N through the seam
    fracture_moment = 0.002     # N m through the seam
    fracture_duration = 0.004   # seconds above the limit

    def __init__(self, model):
        self.model = model
        self.jaw_bits = {
            model.body("gripper").id: 1,
            model.body("moving_jaw_so101_v1").id: 2,
        }
        self.bond_by_body = {}
        self.dof_by_bond = {}
        for bond in range(model.neq):
            if model.eq(bond).name.startswith("chip_bond_"):
                left, right = model.eq_obj1id[bond], model.eq_obj2id[bond]
                self.bond_by_body[left] = self.bond_by_body[right] = bond
                self.dof_by_bond[bond] = model.body_dofadr[left]
        self.overload_time = np.zeros(model.neq)
        self.wrench = np.empty(6)
        self.generalized_force = np.empty(model.nv)

    def reset(self):
        self.overload_time.fill(0)

    def pinched_bonds(self, data):
        touched_by = {}
        for index, contact in enumerate(data.contact):
            first, second = contact.geom
            if first < 0 or second < 0 or contact.efc_address < 0:
                continue
            body_a = self.model.geom_bodyid[first]
            body_b = self.model.geom_bodyid[second]
            if body_b in self.jaw_bits:
                body_a, body_b = body_b, body_a
            bond = self.bond_by_body.get(body_b)
            jaw = self.jaw_bits.get(body_a)
            if bond is None or jaw is None or not data.eq_active[bond]:
                continue
            mujoco.mj_contactForce(self.model, data, index, self.wrench)
            if self.wrench[0] >= self.contact_force:
                touched_by[bond] = touched_by.get(bond, 0) | jaw
        return {bond for bond, jaws in touched_by.items() if jaws == 3}

    def seam_load(self, data, bond):
        equality = data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        multipliers = np.where(equality & (data.efc_id == bond), data.efc_force, 0.0)
        mujoco.mj_mulJacTVec(self.model, data, self.generalized_force, multipliers)
        start = self.dof_by_bond[bond]
        force, moment = np.split(self.generalized_force[start:start + 6], 2)
        return np.linalg.norm(force), np.linalg.norm(moment)

    def step(self, data):
        mujoco.mj_step(self.model, data)
        pinches = self.pinched_bonds(data)
        broken = []
        for bond in self.dof_by_bond:
            if bond not in pinches:
                self.overload_time[bond] = 0
                continue
            force, moment = self.seam_load(data, bond)
            if force < self.fracture_force and moment < self.fracture_moment:
                self.overload_time[bond] = 0
                continue
            self.overload_time[bond] += self.model.opt.timestep
            if self.overload_time[bond] >= self.fracture_duration:
                data.eq_active[bond] = 0
                self.overload_time[bond] = 0
                broken.append(bond)
        return broken


def bag_width(model, data):
    bag = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "chips_bag")
    start = model.flex_vertadr[bag]
    end = start + model.flex_vertnum[bag]
    # The bag's lattice is ordered by length, width, then thickness.
    center = data.flexvert_xpos[start:end].reshape(9, 5, 2, 3)[3:6]
    return float(np.mean(np.linalg.norm(center[:, -1] - center[:, 0], axis=-1)))


def demonstrate(fracture, data, kind, viewer=None):
    from sort_demo import SortDemo

    model = fracture.model
    robot = SortDemo(model, data, viewer, 1.0,
                     physics_step=lambda _model, state: fracture.step(state))
    robot.next_frame = time.monotonic()
    if viewer is not None:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = model.camera(f"{kind}_closeup").id
        viewer.set_texts((100, None, "Squeezing the bag" if kind == "bag" else "Pinching the chip", ""))

    robot.step(0.6)
    if kind == "bag":
        xy = (0.2074, -0.1002)
        robot.move(xy, 0.115, 30, 0.70, 0.90)
        robot.move(xy, 0.018, 15, 0.65)
        before = bag_width(model, data)
        robot.step(0.36, jaw=-0.04, linear=True)
        robot.step(0.264)
        squeezed = bag_width(model, data)
        robot.step(0.32, jaw=0.90)
        robot.move(xy, 0.115, 30, 0.60)
        robot.step(0.60)
        released = bag_width(model, data)
        print(f"Bag width (mm)  Before {before * 1000:.1f}  "
              f"Pinched {squeezed * 1000:.1f}  Released {released * 1000:.1f}")
        success = before - squeezed >= 0.003 and released > squeezed
    else:
        xy = (0.26692, -0.03494)
        trial = model.eq("chip_bond_trial").id
        robot.move(xy, 0.115, 28, 0.70, 0.90)
        robot.move(xy, 0.008, 20, 0.65)
        robot.step(0.36, jaw=-0.04, linear=True)
        robot.step(0.22)
        robot.step(0.28, jaw=0.90)
        robot.move(xy, 0.115, 28, 0.65)
        robot.step(0.50)
        left, right = model.eq_obj1id[trial], model.eq_obj2id[trial]
        separation = np.linalg.norm(data.xpos[left] - data.xpos[right])
        success = not data.eq_active[trial] and separation >= 0.003
        print(f"Chip snapped into two pieces, separation {separation * 1000:.1f} mm"
              if success else "Chip did not separate")
    return success and not any(warning.number for warning in data.warning)


def launch(model, data, demo):
    fracture = ChipFracture(model)
    reset = Event()
    reset.set()
    paused = Event()

    def key_callback(keycode):
        if keycode == ord("R"):
            reset.set()
        elif keycode == ord(" "):
            if paused.is_set():
                paused.clear()
            else:
                paused.set()

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        while viewer.is_running():
            if reset.is_set():
                reset.clear()
                with viewer.lock():
                    reset_scene(model, data)
                    fracture.reset()
                if demo is not None:
                    try:
                        success = demonstrate(fracture, data, demo, viewer)
                    except InterruptedError:
                        break
                    status = "Demo complete" if success else "Demo check failed"
                    viewer.set_texts((100, None, status, "R: replay   Space: pause"))
                else:
                    viewer.set_texts((100, None, "R: reset   Space: pause", ""))
            start = time.monotonic()
            steps = max(1, round(1 / (60 * model.opt.timestep)))
            with viewer.lock():
                if not paused.is_set():
                    for _ in range(steps):
                        fracture.step(data)
            viewer.sync()
            time.sleep(max(0, steps * model.opt.timestep - (time.monotonic() - start)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soft", action="store_true", help="include the soft bread and jelly pouch")
    parser.add_argument("--demo", choices=("bag", "chip"), help="play a gripper demonstration")
    parser.add_argument("--headless", action="store_true", help="check the selected demonstration without a window")
    args = parser.parse_args()
    if args.headless and args.demo is None:
        parser.error("--headless requires --demo")
    model, data = load_scene(SOFT_SCENE if args.soft else SCENE)
    if args.headless:
        raise SystemExit(0 if demonstrate(ChipFracture(model), data, args.demo) else 1)
    launch(model, data, args.demo)

