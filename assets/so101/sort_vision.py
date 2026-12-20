"""Train and run an RGB block detector for the fixed overhead sorting camera."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy import ndimage
import torch
from torch import nn


IMAGE_SIZE = 256
CAMERA = "overhead"
COLORS = ("red", "blue")
SCENE_PATH = Path(__file__).with_name("scene_sort.xml")
CHECKPOINT_PATH = Path(__file__).resolve().parents[2] / "models" / "so101_sort" / "vision.pt"


def pixel_model():
    return nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 3))


def image_plane(rows, columns, height, width, calibration):
    """Intersect overhead camera rays with the plane across the tops of the blocks."""
    eye = np.array(calibration["eye"])
    rotation = np.array(calibration["rotation"]).reshape(3, 3)
    half_fov = np.tan(np.radians(calibration["fovy"] / 2))
    x = ((columns + 0.5) * 2 - width) / height * half_fov
    y = 1 - (rows + 0.5) * 2 / height
    rays = np.stack([x, y * half_fov, -np.ones_like(x)], axis=-1) @ rotation.T
    depth = (calibration["block_top"] - eye[2]) / rays[..., 2]
    return eye[:2] + rays[..., :2] * depth[..., None]


def workspace(height, width, calibration):
    rows, columns = np.indices((height, width))
    points = image_plane(rows, columns, height, width, calibration)
    # The pickup area excludes the two colored destination boxes.
    return (points[..., 0] >= 0.208) & (points[..., 0] <= 0.367) & (abs(points[..., 1]) <= 0.125)


class VisionPolicy:
    def __init__(self, checkpoint=CHECKPOINT_PATH):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = pixel_model().eval()
        self.model.load_state_dict(saved["weights"])
        self.calibration = saved["calibration"]

    @torch.inference_mode()
    def detect(self, image_rgb):
        height, width, channels = image_rgb.shape
        if channels != 3 or image_rgb.dtype != np.uint8:
            raise ValueError("Expected an RGB uint8 image from the overhead camera")
        region = workspace(height, width, self.calibration)
        image = torch.from_numpy(np.ascontiguousarray(image_rgb[region])).float().div_(255)
        classes = np.zeros((height, width), dtype=np.uint8)
        classes[region] = self.model(image).argmax(1).numpy()
        detections = []
        for category, color in enumerate(COLORS, 1):
            components, count = ndimage.label(classes == category)
            sizes = np.bincount(components.ravel())
            for component in range(1, count + 1):
                if sizes[component] < max(5, height * width / 2500):
                    continue
                rows, columns = np.nonzero(components == component)
                xy = image_plane(rows.mean(), columns.mean(), height, width, self.calibration)
                detections.append((color, xy))
        return sorted(detections, key=lambda detection: (round(detection[1][0] / 0.04), detection[0] != "red"))


def synthesize(model, rng, count):
    from sort_demo import BLOCKS, SortDemo

    data = mujoco.MjData(model)
    demo = SortDemo(model, data, None, 1)
    demo.reset()
    camera = model.camera(CAMERA)
    geom_ids = [model.geom(name).id for name in BLOCKS]
    materials = model.geom_matid[geom_ids].copy()
    joint_addresses = [model.jnt_qposadr[model.body(name).jntadr[0]] for name in BLOCKS]
    centers = np.array([data.body(name).xpos[:2] for name in BLOCKS])
    camera_id = camera.id
    calibration = {
        "eye": data.cam_xpos[camera_id].tolist(),
        "rotation": data.cam_xmat[camera_id].tolist(),
        "fovy": float(camera.fovy[0]),
        "block_top": float(data.qpos[joint_addresses[0] + 2] + model.geom_size[geom_ids[0], 2]),
    }
    rgb, labels, positions = [], [], []
    with mujoco.Renderer(model, height=IMAGE_SIZE, width=IMAGE_SIZE) as renderer:
        for index in range(count):
            jitter = rng.uniform(-0.009, 0.009, size=centers.shape)
            if index == count - 1:
                jitter[:] = 0
            expected_colors = rng.permutation([1, 2, 1, 2]) if index < count - 1 else [1, 2, 1, 2]
            for idx, address in enumerate(joint_addresses):
                data.qpos[address : address + 2] = centers[idx] + jitter[idx]
                model.geom_matid[geom_ids[idx]] = materials[expected_colors[idx] - 1]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=CAMERA)
            rgb.append(renderer.render())
            renderer.enable_segmentation_rendering()
            masks = renderer.render()
            renderer.disable_segmentation_rendering()
            target = np.zeros(masks.shape[:2], dtype=np.uint8)
            for geom_id, color in zip(geom_ids, expected_colors):
                match = (masks[..., 0] == geom_id) & (masks[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)
                target[match] = color
            labels.append(target)
            positions.append([(COLORS[color - 1], xy) for color, xy in zip(expected_colors, centers + jitter)])
    return np.array(rgb), np.array(labels), positions, calibration


def train(checkpoint, frames):
    rng = np.random.default_rng(101)
    torch.manual_seed(101)
    torch.set_num_threads(2)
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    rgb, masks, expected, calibration = synthesize(model, rng, frames)
    print(f"Rendered {frames} labeled images", flush=True)

    validation_frames = 8
    region = workspace(IMAGE_SIZE, IMAGE_SIZE, calibration)
    features = rgb[:-validation_frames, region].reshape(-1, 3)
    labels = masks[:-validation_frames, region].ravel()
    tensors = [torch.from_numpy(features[labels == label]).float() / 255 for label in range(3)]
    network = pixel_model()
    target = torch.arange(3).repeat_interleave(128)
    parameters = tuple(network.parameters())
    velocity = [torch.zeros_like(param) for param in parameters]
    # Keep the small model on PyTorch's eager CPU path.
    for _ in range(550):
        pixels = torch.cat([group[torch.randint(len(group), (128,))] for group in tensors])
        gain = torch.rand((len(pixels), 1)) * 0.12 + 0.94
        pixels = (pixels * gain + torch.randn_like(pixels) * 0.008).clamp(0, 1)
        loss = nn.functional.cross_entropy(network(pixels), target)
        gradients = torch.autograd.grad(loss, parameters)
        with torch.no_grad():
            for param, momentum, gradient in zip(parameters, velocity, gradients):
                momentum.mul_(0.85).add_(gradient)
                param.add_(momentum, alpha=-0.05)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": network.cpu().state_dict(), "calibration": calibration}, checkpoint)
    detector = VisionPolicy(checkpoint)
    max_error = 0.0
    for index in range(frames - validation_frames, frames):
        detections = detector.detect(rgb[index])
        if len(detections) != len(expected[index]):
            raise RuntimeError(f"Image {index}: detected {detections}, expected {expected[index]}")
        for color, xy in expected[index]:
            error = min((np.linalg.norm(xy - point) for code, point in detections if code == color), default=np.inf)
            max_error = max(error, max_error)
    print(
        f"Validated {4 * validation_frames} blocks in {validation_frames} images. "
        f"Max XY error: {1000 * max_error:.2f} mm"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--frames", type=int, default=36, help="Synthetic training and validation images")
    arguments = parser.parse_args()
    if arguments.frames < 16:
        parser.error("--frames must be at least 16")
    train(arguments.checkpoint, arguments.frames)

