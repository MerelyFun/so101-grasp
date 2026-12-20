"""Pinch, lift, and release a deformable cube with the SO-101 in MuJoCo."""

import argparse
import json
from pathlib import Path
from threading import Event

import mujoco
import mujoco.viewer
import numpy as np

from sort_demo import SortDemo


SCENE = Path(__file__).with_name("scene_soft_cube.xml")
JAW_OPEN = 0.85
JAW_CLOSED = 0.02


class SoftCubeDemo(SortDemo):
    def __init__(self, model, data, viewer, speed, video=None):
        super().__init__(model, data, viewer, speed)
        self.video = video
        self.flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "soft_cube")
        start = model.flex_vertadr[self.flex_id]
        self.vertices = slice(start, start + model.flex_vertnum[self.flex_id])
        self.radius = float(model.flex_radius[self.flex_id])
        self.jaws = (self.tcp_body, model.body("moving_jaw_so101_v1").id)
        self.rest_shape = None
        self.rest_width = None
        self.phase = ""

    def cube_vertices(self):
        return self.data.flexvert_xpos[self.vertices]

    def width(self):
        vertices = self.cube_vertices()
        centered = vertices - vertices.mean(axis=0)
        # Measure along the same material axis even when the cube rotates.
        along_pinch = self.rest_shape[1] @ centered
        return float(self.rest_width * np.linalg.norm(along_pinch))

    def clearance(self):
        return float(self.cube_vertices()[:, 2].min() - self.radius)

    def jaw_forces(self):
        forces = np.zeros(2)
        wrench = np.empty(6)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if contact.efc_address < 0:
                continue
            for side in range(2):
                geom = contact.geom[1 - side]
                if contact.flex[side] == self.flex_id and geom >= 0:
                    body = self.model.geom_bodyid[geom]
                    if body in self.jaws:
                        mujoco.mj_contactForce(self.model, self.data, index, wrench)
                        forces[self.jaws.index(body)] += wrench[0]
        return forces

    def status(self, detail):
        self.phase = detail
        print(detail, flush=True)

    def render(self):
        if self.viewer is not None or self.video is not None:
            detail = self.phase
            if self.rest_shape is not None:
                detail += f"   |   Cube width {self.width() * 1000:.1f} mm"
            if self.viewer is not None:
                self.viewer.set_texts((None, None, "SO-101 / Soft cube", detail))
            if self.video is not None:
                self.video.frame(self.data, detail)
        super().render()

    def run(self):
        self.rest_shape = None
        self.steps = 0
        self.reset()
        self.status("Ready")
        self.step(0.8, jaw=JAW_OPEN)
        rest = self.cube_vertices().copy()
        center = rest.mean(axis=0)
        self.rest_shape = np.linalg.pinv(rest - center)
        self.rest_width = float(np.ptp(rest[:, 1]))
        xy = center[:2].copy()

        self.status("Approach")
        self.move(xy, 0.115, 28, 0.70, JAW_OPEN)
        self.move(xy, 0.021, 15, 0.75)
        self.status("Pinch")
        self.step(0.60, jaw=JAW_CLOSED)
        pinch_width = self.width()
        pinch_forces = self.jaw_forces()

        self.status("Lift")
        self.move(xy, 0.125, 27, 0.90)
        self.status("Hold in the air")
        hold_clearance, hold_forces = [], []
        for _ in range(10):
            self.step(0.1)
            hold_clearance.append(self.clearance())
            hold_forces.append(self.jaw_forces())

        self.status("Lower")
        self.move(xy, 0.025, 15, 0.95)
        self.status("Open and let the cube rebound")
        self.step(0.65, jaw=JAW_OPEN)
        self.move(xy, 0.115, 28, 0.7, JAW_OPEN)
        self.status("Rebound")
        self.step(0.8)
        final_width = self.width()
        compression = self.rest_width - pinch_width
        recovery_error = abs(final_width - self.rest_width)
        warnings = {mujoco.mjtWarning(i).name: int(warning.number)
                    for i, warning in enumerate(self.data.warning) if warning.number}
        force_during_hold = np.min(hold_forces, axis=0)
        passed = bool(
            compression >= 0.0015
            and min(hold_clearance) >= 0.020
            and np.all(force_during_hold > 0.01)
            and recovery_error <= 0.001
            and np.all(self.jaw_forces() < 0.01)
            and -0.003 < self.clearance() < 0.003
            and not warnings
        )
        report = {
            "success": passed,
            "initial_width_mm": self.rest_width * 1000,
            "pinched_width_mm": pinch_width * 1000,
            "released_width_mm": final_width * 1000,
            "compression_mm": compression * 1000,
            "recovery_error_mm": recovery_error * 1000,
            "pinch_jaw_forces_n": pinch_forces.tolist(),
            "hold_min_jaw_forces_n": force_during_hold.tolist(),
            "hold_min_table_clearance_mm": min(hold_clearance) * 1000,
            "hold_seconds": 1.0,
            "released_table_clearance_mm": self.clearance() * 1000,
            "physics_warnings": warnings,
        }
        self.status(("Done" if passed else "Check failed") + "   |   R: replay")
        self.step(0.7)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="run once without opening the viewer")
    parser.add_argument("--speed", type=float, default=1.0, help="viewer playback speed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed must be positive")

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    model.actuator_forcerange[model.actuator("gripper").id] = (-0.90, 0.90)
    args.output.mkdir(parents=True, exist_ok=True)

    def run_once(demo):
        report = demo.run()
        results = args.output / "report.json"
        results.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Report: {results}\n{json.dumps(report, indent=2)}", flush=True)
        return report["success"]

    if args.headless:
        return 0 if run_once(SoftCubeDemo(model, data, None, args.speed)) else 1

    replay = Event()

    def key_callback(keycode):
        if keycode == ord("R"):
            replay.set()

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = model.camera("demo").id
            viewer.opt.geomgroup[3:] = 0
        demo = SoftCubeDemo(model, data, viewer, args.speed)
        while viewer.is_running():
            replay.clear()
            try:
                run_once(demo)
            except InterruptedError:
                break
            while viewer.is_running() and not replay.wait(0.04):
                viewer.sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

