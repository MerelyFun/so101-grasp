"""Sort colored blocks with Cartesian waypoints and MuJoCo joint control."""

import argparse
from pathlib import Path
from threading import Event
import time

import mujoco
import mujoco.viewer
import numpy as np
from scipy.optimize import least_squares


SCENE = Path(__file__).with_name("scene_sort.xml")
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
BLOCKS = ("red_1", "blue_1", "red_2", "blue_2")
TCP = np.array([0.006, 0.0, -0.096])
UP = np.array([0.0, 0.0, 1.0])
SHOULDER_X = 0.0388353
OPEN, RELEASE, CLOSED = 0.62, 0.65, -0.04
PICK_HEIGHT = 0.017
DROP_HEIGHT = 0.076
HOME = np.array([0.24, 0.0, 0.16])


class SortDemo:
    def __init__(self, model, data, viewer, speed, *, physics_step=mujoco.mj_step):
        self.model = model
        self.data = data
        self.kinematics = mujoco.MjData(model)
        self.viewer = viewer
        self.speed = speed
        self.physics_step = physics_step
        self.tcp_body = model.body("gripper").id
        self.joints = [model.joint(name).id for name in ARM_JOINTS]
        self.arm_qpos = model.jnt_qposadr[self.joints]
        self.arm_ctrl = [model.actuator(name).id for name in ARM_JOINTS]
        self.jaw_ctrl = model.actuator("gripper").id
        limits = model.jnt_range[self.joints]
        self.lower, self.upper = limits[:, 0] + 0.002, limits[:, 1] - 0.002
        self.frame_steps = max(1, round(1 / (35 * model.opt.timestep)))
        self.steps = 0
        self.next_frame = 0.0
        self.sorted = 0

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        home_joints = self.solve(HOME, 35)
        self.data.qpos[self.arm_qpos] = home_joints
        self.data.qpos[self.model.joint("gripper").qposadr[0]] = OPEN
        self.data.ctrl[self.arm_ctrl] = home_joints
        self.data.ctrl[self.jaw_ctrl] = OPEN
        mujoco.mj_forward(self.model, self.data)
        self.next_frame = time.monotonic()
        self.sorted = 0

    def solve(self, target, tilt_degrees, *, roll_degrees=0):
        previous = self.data.ctrl[self.arm_ctrl].copy()
        radial = np.array([target[0] - SHOULDER_X, target[1], 0.0])
        radial /= np.linalg.norm(radial)
        side = np.cross(UP, radial)
        tilt = np.radians(tilt_degrees)
        gripper_up = np.cos(tilt) * UP - np.sin(tilt) * radial
        roll = np.radians(roll_degrees)
        closing_axis = np.cos(roll) * side + np.sin(roll) * np.cross(gripper_up, side)

        def residual(joints):
            self.kinematics.qpos[self.arm_qpos] = joints
            mujoco.mj_kinematics(self.model, self.kinematics)
            rotation = self.kinematics.xmat[self.tcp_body].reshape(3, 3)
            position = self.kinematics.xpos[self.tcp_body] + rotation @ TCP
            return np.concatenate(
                (2 * (position - target), 0.15 * (rotation[:, 2] - gripper_up),
                 0.035 * (rotation[:, 0] - closing_axis))
            )

        result = least_squares(
            residual, np.clip(previous, self.lower, self.upper), bounds=(self.lower, self.upper)
        )
        error = np.linalg.norm(residual(result.x)[:3]) / 2
        if error > 0.007:
            raise RuntimeError(f"Cannot reach {np.round(target, 3)} (error {error:.3f} m)")
        return result.x

    def render(self):
        if self.viewer is not None:
            if not self.viewer.is_running():
                raise InterruptedError
            self.viewer.sync()
            self.next_frame += self.frame_steps * self.model.opt.timestep / self.speed
            time.sleep(max(0, self.next_frame - time.monotonic()))

    def step(self, duration, joints=None, jaw=None, *, linear=False):
        start = self.data.ctrl.copy()
        finish = start.copy()
        if joints is not None:
            finish[self.arm_ctrl] = joints
        if jaw is not None:
            finish[self.jaw_ctrl] = jaw
        count = round(duration / self.model.opt.timestep)
        transition = count if linear else max(1, round((duration - 0.2) / self.model.opt.timestep))
        for index in range(1, count + 1):
            progress = min(index / transition, 1.0)
            weight = progress if linear else progress * progress * (3.0 - 2.0 * progress)
            self.data.ctrl[:] = start + weight * (finish - start)
            self.physics_step(self.model, self.data)
            self.steps += 1
            if self.steps % self.frame_steps == 0:
                self.render()

    def move(self, xy, height, tilt, duration, jaw=None):
        self.step(duration, joints=self.solve(np.r_[xy, height], tilt), jaw=jaw)

    def status(self, detail):
        print(f"[{self.sorted}/{len(BLOCKS)}] {detail}", flush=True)
        if self.viewer is not None:
            self.viewer.set_texts((None, None, "SO-101 / Color sorting", detail))

    def block_color(self, name):
        geom = self.model.geom(name)
        rgba = self.model.mat_rgba[geom.matid[0]]
        return "red" if rgba[0] > rgba[2] else "blue"

    def run(self):
        self.reset()
        self.status("Ready")
        self.step(1.25)
        bin_usage = {"red": 0, "blue": 0}
        for name in BLOCKS:
            block = self.model.body(name).id
            color = self.block_color(name)
            center = self.data.body(f"{color}_bin").xpos[:2].copy()
            drop_xy = center + np.array([0.018 * (2 * bin_usage[color] - 1), 0.0])
            pick_xy = self.data.xpos[block, :2].copy()
            self.status(f"Picking {color}")
            self.move(pick_xy, 0.115, 28, 0.70, OPEN)
            self.move(pick_xy, PICK_HEIGHT, 15, 0.75)
            self.step(0.55, jaw=CLOSED)
            self.move(pick_xy, 0.135, 35, 0.90)
            if self.data.xpos[block, 2] < 0.045:
                raise RuntimeError(f"Grasp failed for {name}: {self.data.xpos[block].round(3)}")
            self.status(f"Carrying {color} to {color} bin")
            self.move(drop_xy, 0.120, 30, 1.0)
            self.move(drop_xy, DROP_HEIGHT, 22, 0.55)
            self.step(0.60, jaw=RELEASE)
            self.verify_block(name, color)
            bin_usage[color] += 1
            self.sorted += 1
        self.step(0.8, joints=self.solve(HOME, 35))
        self.step(0.4)
        for name in BLOCKS:
            self.verify_block(name, self.block_color(name))
        self.status("Done: 4/4 sorted   |   R: replay")

    def verify_block(self, name, color):
        x, y, z = self.data.body(name).xpos
        bin_x, bin_y = self.data.body(f"{color}_bin").xpos[:2]
        if abs(x - bin_x) >= 0.043 or abs(y - bin_y) >= 0.039 or not 0.009 < z < 0.040:
            raise RuntimeError(f"{name} missed {color} bin: ({x:.3f}, {y:.3f}, {z:.3f})")
        print(f"{name} in {color} bin at ({x:.3f}, {y:.3f}, {z:.3f})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Run and verify without a window")
    parser.add_argument("--speed", type=float, default=1.0, help="Viewer playback speed")
    args = parser.parse_args()
    if not 0.15 <= args.speed <= 5:
        parser.error("--speed must be between 0.15 and 5")
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    if args.headless:
        SortDemo(model, data, None, args.speed).run()
        return

    replay = Event()

    def on_key(key):
        if key == ord("R"):
            replay.set()

    with mujoco.viewer.launch_passive(
        model, data, key_callback=on_key, show_left_ui=False, show_right_ui=False
    ) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = (0.19, 0, 0.10)
            viewer.cam.distance = 0.85
            viewer.cam.azimuth = 120
            viewer.cam.elevation = -28
        demo = SortDemo(model, data, viewer, args.speed)
        try:
            while viewer.is_running():
                replay.clear()
                try:
                    demo.run()
                except RuntimeError as error:
                    demo.status(f"{error}   |   R: replay")
                while viewer.is_running() and not replay.wait(1 / 30):
                    viewer.sync()
        except InterruptedError:
            pass


if __name__ == "__main__":
    main()

