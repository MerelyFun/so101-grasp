"""Record verified SO-101 sorting demonstrations as a local LeRobotDataset."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import numpy as np
# Load PyTorch dependencies before MuJoCo's OSMesa backend in WSL.
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import mujoco

from sort_demo import ARM_JOINTS, BLOCKS, CLOSED, DROP_HEIGHT, OPEN, PICK_HEIGHT, RELEASE, SCENE, SortDemo


PROJECT = Path(__file__).resolve().parents[2]
DATASET_ID = "local/so101_smolvla"
DATASET_ROOT = PROJECT / "outputs" / "so101_smolvla_dataset"
IMAGE_KEY = "observation.images.camera1"
STATE_KEY = "observation.state"
IMAGE_SIZE = 128
DATASET_FPS = 5  # Waypoint index clock. MuJoCo advances for the stage duration below.
JOINTS = (*ARM_JOINTS, "gripper")
HOME_JOINTS = np.array([0.027608, -0.584472, 0.138723, 1.405879, 1.642215, OPEN])
STAGE_SECONDS = (0.70, 0.75, 0.55, 0.90, 1.0, 0.55, 0.60)
COLORS = ("red", "blue")
TASKS = {
    "red": "Put only the red cubes into the red bin.",
    "blue": "Put only the blue cubes into the blue bin.",
    "both": "Sort the red and blue cubes into their matching bins.",
}
TASK_COLORS = {"red": ("red",), "blue": ("blue",), "both": COLORS}
TASK_CHUNKS = {task: 2 * len(colors) for task, colors in TASK_COLORS.items()}


class SmolVLASortEnv(SortDemo):
    """The same camera, robot state, and waypoint executor for recordings and rollouts."""

    def __init__(self, model, data, renderer, viewer=None, speed=1.0, frame_callback=None):
        super().__init__(model, data, viewer, speed)
        self.renderer = renderer
        self.frame_callback = frame_callback
        self.qpos_addresses = np.r_[self.arm_qpos, model.joint("gripper").qposadr[0]]
        self.control_indices = [*self.arm_ctrl, self.jaw_ctrl]
        self.control_limits = model.actuator_ctrlrange[self.control_indices]
        self.block_geoms = [model.geom(name).id for name in BLOCKS]
        self.block_materials = model.geom_matid[self.block_geoms].copy()
        self.block_addresses = [model.joint(model.body(name).jntadr[0]).qposadr[0] for name in BLOCKS]

    def reset_layout(self, seed=None):
        mujoco.mj_resetData(self.model, self.data)
        materials = self.block_materials.copy()
        if seed is not None:
            rng = np.random.default_rng(seed)
            for address in self.block_addresses:
                self.data.qpos[address : address + 2] += rng.uniform(-0.004, 0.004, 2)
            for first in (0, 2):
                if rng.integers(2):
                    materials[first : first + 2] = materials[first : first + 2][::-1]
        self.model.geom_matid[self.block_geoms] = materials
        self.data.qpos[self.qpos_addresses] = HOME_JOINTS
        self.data.ctrl[self.control_indices] = HOME_JOINTS
        mujoco.mj_forward(self.model, self.data)
        self.steps = self.sorted = 0
        self.next_frame = time.monotonic()
        self.step(1.25)

    def render(self):
        super().render()
        if self.frame_callback is not None:
            self.frame_callback()

    def observe(self):
        self.renderer.update_scene(self.data, camera="overhead")
        return {
            IMAGE_KEY: self.renderer.render(),
            STATE_KEY: self.joint_state(),
        }

    def joint_state(self):
        return self.data.qpos[self.qpos_addresses].astype(np.float32)

    def execute_chunk(self, actions):
        actions = np.asarray(actions)
        if actions.shape != (len(STAGE_SECONDS), len(JOINTS)) or not np.isfinite(actions).all():
            raise ValueError("Expected one finite, seven-waypoint chunk of six joint targets per waypoint")
        actions = np.clip(actions, self.control_limits[:, 0], self.control_limits[:, 1])
        for seconds, target in zip(STAGE_SECONDS, actions, strict=True):
            self.step(seconds, joints=target[:5], jaw=target[5])

    def finish(self):
        self.step(0.4)

    def score(self, task):
        requested_colors = TASK_COLORS[task]
        placements = {color: dict.fromkeys((*COLORS, "outside"), 0) for color in COLORS}
        for name in BLOCKS:
            color = self.block_color(name)
            x, y, z = self.data.body(name).xpos
            location = "outside"
            for bin_color in COLORS:
                bin_x, bin_y = self.data.body(f"{bin_color}_bin").xpos[:2]
                if abs(x - bin_x) < 0.043 and abs(y - bin_y) < 0.039 and 0.009 < z < 0.040:
                    location = bin_color
                    break
            placements[color][location] += 1
        target = sum(placements[color][color] for color in requested_colors)
        wrong = sum(placements[color][bin_color] for color in COLORS for bin_color in COLORS) - target
        expected = TASK_CHUNKS[task]
        return {
            "target": target,
            "wrong": wrong,
            "expected": expected,
            "success": target == expected and wrong == 0,
            "placements": placements,
        }

    def demonstrate(self, task):
        by_color = {color: [name for name in BLOCKS if self.block_color(name) == color] for color in COLORS}
        frames = []
        for slot in range(2):
            for color in TASK_COLORS[task]:
                name = by_color[color][slot]
                pick = self.data.body(name).xpos[:2].copy()
                drop = self.data.body(f"{color}_bin").xpos[:2] + np.array([0.018 * (2 * slot - 1), 0.0])
                stages = (
                    (pick, 0.115, 28, OPEN),
                    (pick, PICK_HEIGHT, 15, OPEN),
                    (None, None, None, CLOSED),
                    (pick, 0.135, 35, CLOSED),
                    (drop, 0.120, 30, CLOSED),
                    (drop, DROP_HEIGHT, 22, CLOSED),
                    (None, None, None, RELEASE),
                )
                # Inference samples the camera once per chunk. Hold that image
                # for its seven dataset rows and record fresh encoder state at each waypoint.
                image = self.observe()[IMAGE_KEY]
                for stage, (seconds, (xy, z, tilt, jaw)) in enumerate(zip(STAGE_SECONDS, stages, strict=True)):
                    joints = self.data.ctrl[self.arm_ctrl].copy() if xy is None else self.solve(np.r_[xy, z], tilt)
                    action = np.r_[joints, jaw].astype(np.float32)
                    frames.append({IMAGE_KEY: image, STATE_KEY: self.joint_state(), "action": action, "task": TASKS[task]})
                    self.step(seconds, joints=action[:5], jaw=action[5])
                    if stage == 3 and self.data.body(name).xpos[2] < 0.045:
                        raise RuntimeError(f"Expert failed to lift {name}")
        self.finish()
        score = self.score(task)
        if not score["success"]:
            raise RuntimeError(f"Expert failed '{task}' sorting: {score}")
        return frames


def record_dataset(root, layouts, seed):
    if root.exists():
        raise FileExistsError(f"Dataset already exists: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    features = {
        IMAGE_KEY: {"dtype": "image", "shape": (IMAGE_SIZE, IMAGE_SIZE, 3), "names": ["height", "width", "channels"]},
        STATE_KEY: {"dtype": "float32", "shape": (len(JOINTS),), "names": list(JOINTS)},
        "action": {"dtype": "float32", "shape": (len(JOINTS),), "names": list(JOINTS)},
    }
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    with TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as staging:
        staged_root = Path(staging) / "dataset"
        dataset = LeRobotDataset.create(
            repo_id=DATASET_ID,
            fps=DATASET_FPS,
            root=staged_root,
            robot_type="so101_sim",
            features=features,
            use_videos=False,
        )
        try:
            with mujoco.Renderer(model, height=IMAGE_SIZE, width=IMAGE_SIZE) as renderer:
                env = SmolVLASortEnv(model, data, renderer)
                for index in range(layouts):
                    layout_seed = seed + index
                    for task in TASKS:
                        env.reset_layout(layout_seed)
                        try:
                            frames = env.demonstrate(task)
                        except RuntimeError as error:
                            raise RuntimeError(f"Failed to record layout {layout_seed}, task {task}") from error
                        for frame in frames:
                            dataset.add_frame(frame)
                        dataset.save_episode()
                    print(f"Recorded layout {index + 1}/{layouts} (seed {layout_seed}, 3 verified tasks)", flush=True)
        finally:
            dataset.finalize()
        staged_root.rename(root)
    print(f"Saved {layouts * len(TASKS)} episodes to {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--layouts", type=int, default=48, help="Number of layouts, each recorded with all three tasks")
    parser.add_argument("--seed", type=int, default=0, help="First layout seed")
    args = parser.parse_args()
    if args.layouts < 1 or args.seed < 0:
        parser.error("--layouts must be positive and --seed nonnegative")
    record_dataset(args.root.resolve(), args.layouts, args.seed)


if __name__ == "__main__":
    main()

