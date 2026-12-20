"""Train and load the SO-101 sorter's local joint-waypoint policy.

The expert solver supplies training labels. During inference, learned
polynomial regressors map detected coordinates and joint state to actions.
"""

import argparse
from pathlib import Path

import numpy as np
import torch


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parents[2] / "models" / "so101_sort" / "actions.pt"
)
PICK_CENTERS = ((0.25, -0.05), (0.25, 0.05), (0.32, 0.065), (0.32, -0.065))
DROP_CENTERS = ((0.197, 0.18), (0.197, -0.18), (0.233, 0.18), (0.233, -0.18))
RADIUS = 0.012


def features(offset, joints):
    x, y = offset.unbind(dim=-1)
    position = torch.stack(
        (torch.ones_like(x), x, y, x*x, x*y, y*y, x*x*x, x*x*y, x*y*y, y*y*y),
        dim=-1,
    )
    return torch.cat((position, joints), dim=-1)


class JointPolicy:
    """Predict seven absolute joint waypoint commands from one camera target."""

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT):
        self.weights = torch.load(checkpoint, map_location="cpu", weights_only=True)

    def predict(self, pick_xy, drop_xy, current_joints):
        state = torch.as_tensor(current_joints, dtype=torch.float64)
        chunks = []
        for name, point in (("pick", pick_xy), ("drop", drop_xy)):
            centers = self.weights[f"{name}_centers"]
            delta = torch.as_tensor(point, dtype=torch.float64) - centers
            index = torch.linalg.vector_norm(delta, dim=-1).argmin()
            terms = features(delta[index] / self.weights["radius"], state)
            motion = terms @ self.weights[f"{name}_weights"][index]
            chunks.append(motion.reshape(-1, 6) + state)
        return torch.cat(chunks).numpy()


def actions_from_expert(expert, xy, stages, joints):
    expert.data.ctrl[:] = joints
    labels = []
    for height, angle, jaw in stages:
        if height is not None:
            expert.data.ctrl[expert.arm_ctrl] = expert.solve(np.r_[xy, height], angle)
        expert.data.ctrl[expert.jaw_ctrl] = jaw
        labels.append(expert.data.ctrl.copy())
    return np.array(labels)


def fit_region(expert, center, stages, rng, samples, initial_joints):
    points = rng.uniform(-1.0, 1.0, size=(samples + 25, 2))
    jitter = rng.uniform(-0.1, 0.1, size=(len(points), 6))
    encoder_states = initial_joints + jitter
    labels = [
        actions_from_expert(expert, center + offset * RADIUS, stages, initial_joints)
        for offset in points
    ]
    inputs = features(torch.from_numpy(points), torch.from_numpy(encoder_states))
    deltas = torch.from_numpy(np.array(labels) - encoder_states[:, None, :])
    targets = deltas.flatten(1)
    learned = torch.linalg.lstsq(inputs[:samples], targets[:samples]).solution
    error = (inputs[samples:] @ learned - targets[samples:]).abs()
    return learned, error


def train(checkpoint, samples, seed):
    import mujoco

    from sort_demo import CLOSED, DROP_HEIGHT, OPEN, PICK_HEIGHT, RELEASE, SCENE, SortDemo

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    expert = SortDemo(model, mujoco.MjData(model), None, 1)
    expert.reset()
    initial_joints = expert.data.ctrl.copy()
    schedules = {
        "pick": (
            PICK_CENTERS,
            ((0.115, 28, OPEN), (PICK_HEIGHT, 15, OPEN), (None, 0, CLOSED), (0.135, 35, CLOSED)),
        ),
        "drop": (
            DROP_CENTERS,
            ((0.120, 30, CLOSED), (DROP_HEIGHT, 22, CLOSED), (None, 0, RELEASE)),
        ),
    }
    rng = np.random.default_rng(seed)
    payload = {"radius": RADIUS}
    for name, (centers, stages) in schedules.items():
        weights, errors = [], []
        for center in centers:
            weight, error = fit_region(expert, center, stages, rng, samples, initial_joints)
            weights.append(weight)
            errors.append(error.flatten())
        error = torch.cat(errors)
        print(f"{name}: mean={error.mean():.6f} rad, max={error.max():.6f} rad on 100 held-out targets")
        payload[f"{name}_centers"] = torch.tensor(centers, dtype=torch.float64)
        payload[f"{name}_weights"] = torch.stack(weights)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint)
    print(f"Saved {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--samples-per-region", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples_per_region < 32:
        parser.error("--samples-per-region must be at least 32")
    train(args.checkpoint, args.samples_per_region, args.seed)


if __name__ == "__main__":
    main()

