"""Run the SO-101 sorting policy learned from rendered demonstrations."""

import argparse
from pathlib import Path
from threading import Event
import time

import mujoco
import mujoco.viewer
import numpy as np

from sort_demo import BLOCKS, SCENE, SortDemo
from sort_policy import JointPolicy
from sort_vision import VisionPolicy


WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "so101_sort"
IMAGE_SIZE = 256
# This camera-ready pose is shared with the scripted demonstrations.
HOME_JOINTS = np.array([0.027608, -0.584472, 0.138723, 1.405879, 1.642215, 0.62])
STAGE_SECONDS = (0.70, 0.75, 0.55, 0.90, 1.0, 0.55, 0.60)


class LearnedSortDemo(SortDemo):
    def __init__(self, model, data, viewer, speed, renderer, vision, policy):
        super().__init__(model, data, viewer, speed)
        self.renderer = renderer
        self.vision = vision
        self.policy = policy
        self.qpos_addresses = np.r_[self.arm_qpos, model.joint("gripper").qposadr[0]]
        self.control_indices = [*self.arm_ctrl, self.jaw_ctrl]
        self.block_geoms = [model.geom(name).id for name in BLOCKS]
        self.block_materials = model.geom_matid[self.block_geoms].copy()
        self.bins = {
            color: model.body(f"{color}_bin").pos[:2].copy() for color in ("red", "blue")
        }

    def reset_layout(self, seed):
        mujoco.mj_resetData(self.model, self.data)
        materials = self.block_materials.copy()
        if seed is not None:
            rng = np.random.default_rng(seed)
            for name in BLOCKS:
                address = self.model.joint(self.model.body(name).jntadr[0]).qposadr[0]
                self.data.qpos[address:address + 2] += rng.uniform(-0.004, 0.004, 2)
            for start in (0, 2):
                if rng.integers(2):
                    materials[start:start + 2] = materials[start:start + 2][::-1]
        self.model.geom_matid[self.block_geoms] = materials
        self.data.qpos[self.qpos_addresses] = HOME_JOINTS
        self.data.ctrl[self.control_indices] = HOME_JOINTS
        mujoco.mj_forward(self.model, self.data)
        self.steps = self.sorted = 0
        self.next_frame = time.monotonic()

    def status(self, detail):
        print(detail, flush=True)
        if self.viewer is not None:
            self.viewer.set_texts((None, None, "SO-101 / Learned visual policy", detail))

    def observe(self):
        self.renderer.update_scene(self.data, camera="overhead")
        by_color = {"red": [], "blue": []}
        for color, xy in self.vision.detect(self.renderer.render()):
            by_color[color].append(np.asarray(xy))
        for color, coordinates in by_color.items():
            if len(coordinates) != 2 or not np.all(np.isfinite(coordinates)):
                raise RuntimeError(f"Camera model did not find both {color} cubes")
            coordinates.sort(key=lambda xy: xy[0])
        return by_color

    def run(self, seed=None):
        self.reset_layout(seed)
        self.status("Reading the overhead camera")
        self.step(1.25)
        by_color = self.observe()
        queue = zip(by_color["red"], by_color["blue"], strict=True)
        for slot, (red, blue) in enumerate(queue):
            for color, pick in (("red", red), ("blue", blue)):
                drop = self.bins[color] + np.array([0.018 * (2 * slot - 1), 0.0])
                goal = self.policy.predict(pick, drop, self.data.qpos[self.qpos_addresses])
                if goal.shape != (len(STAGE_SECONDS), 6) or not np.all(np.isfinite(goal)):
                    raise RuntimeError("Joint policy produced an invalid action chunk")
                limits = self.model.actuator_ctrlrange[self.control_indices]
                action = np.clip(goal, limits[:, 0], limits[:, 1])
                self.status(f"{2 * slot + (color == 'blue') + 1}/4 | Picking {color} from camera")
                for stage, (seconds, target) in enumerate(zip(STAGE_SECONDS, action, strict=True)):
                    if stage == 4:
                        self.status(f"Moving {color} to its bin")
                    self.step(seconds, joints=target[:5], jaw=target[5])
        self.step(0.8, joints=HOME_JOINTS[:5], jaw=HOME_JOINTS[5])
        self.step(0.4)

        # Ground truth is used only to score the final outcome.
        for name in BLOCKS:
            try:
                self.verify_block(name, self.block_color(name))
            except RuntimeError as error:
                print(error, flush=True)
            else:
                self.sorted += 1
        self.status(f"Done: {self.sorted}/4 sorted   |   R: replay")
        return self.sorted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Score without opening a window")
    parser.add_argument("--trials", type=int, default=1, help="Number of headless trials")
    parser.add_argument("--seed", type=int, help="Vary the initial cube positions and color arrangement")
    parser.add_argument("--speed", type=float, default=1.0, help="Viewer playback speed")
    args = parser.parse_args()
    if not 0.15 <= args.speed <= 5:
        parser.error("--speed must be between 0.15 and 5")
    if args.trials < 1 or (args.trials > 1 and not args.headless):
        parser.error("multiple trials require --headless")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    vision = VisionPolicy(WEIGHTS / "vision.pt")
    policy = JointPolicy(WEIGHTS / "actions.pt")
    scene = mujoco.MjSpec.from_file(str(SCENE))
    scene.modelname = "SO-101 AI Sorting"
    model = scene.compile()
    data = mujoco.MjData(model)
    with mujoco.Renderer(model, height=IMAGE_SIZE, width=IMAGE_SIZE) as renderer:
        if args.headless:
            demo = LearnedSortDemo(model, data, None, args.speed, renderer, vision, policy)
            if args.seed is None:
                seeds = [None, *range(args.trials - 1)]
            else:
                seeds = range(args.seed, args.seed + args.trials)
            scores = [demo.run(seed) for seed in seeds]
            print(f"Trials: {scores} cubes sorted out of 4 per trial", flush=True)
            return 0 if all(score == len(BLOCKS) for score in scores) else 1
        show(model, data, renderer, vision, policy, args)
    return 0


def show(model, data, renderer, vision, policy, args):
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
        demo = LearnedSortDemo(model, data, viewer, args.speed, renderer, vision, policy)
        try:
            while viewer.is_running():
                replay.clear()
                try:
                    demo.run(args.seed)
                except RuntimeError as error:
                    demo.status(f"{error}   |   R: replay")
                while viewer.is_running() and not replay.wait(1 / 30):
                    viewer.sync()
        except InterruptedError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())

