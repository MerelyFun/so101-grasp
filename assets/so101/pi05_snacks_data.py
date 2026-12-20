"""Record verified fruit-to-tray demonstrations on the SO-101 snack table."""

import numpy as np

from smolvla_data import IMAGE_KEY, STATE_KEY
from snack_viewer import SCENE as SNACK_SCENE, ChipFracture, reset_scene
from sort_demo import CLOSED, SHOULDER_X, TCP, SortDemo
import mujoco


SNACK_OBJECTS = ("apple", "banana")
SNACK_STAGES = ("approach", "descend", "align", "close", "lift", "carry", "lower", "release", "retreat")
SNACK_SECONDS = (0.80, 0.80, 0.45, 0.60, 0.80, 1.20, 0.80, 0.60, 0.80)
SNACK_ACTION_ROWS = (0, 1, 1, 2, 3, 4, 5, 6, 6)
SNACK_SETTLE_S = 1.0
SNACK_JITTER_M = 0.008
SNACK_OPEN = 0.90
MIN_LIFT_M = 0.03

_STAGE_INSTRUCTIONS = (
    "Move above the {fruit} with the gripper open.",
    "Lower the open gripper around the {fruit}.",
    "Align the open gripper around the {fruit}.",
    "Close the gripper around the {fruit} while keeping the arm steady.",
    "Lift the {fruit} while keeping the gripper closed.",
    "Carry the {fruit} over the green tray while holding it.",
    "Lower the {fruit} into the green tray while holding it.",
    "Open the gripper to release the {fruit} into the green tray.",
    "Lift the open gripper away from the green tray.",
)


def snack_instruction(object_name, stage_index):
    if object_name not in SNACK_OBJECTS:
        raise ValueError(f"Unsupported snack object: {object_name}")
    instruction = f"Pick up the {object_name} and place it in the green tray."
    stage = _STAGE_INSTRUCTIONS[stage_index].format(fruit=object_name)
    return f"{instruction} {stage}"


class SnackPolicyEnv(SortDemo):
    """Apply modeled joint targets and observe the same snack scene during training and evaluation."""

    def __init__(self, model, data, renderer):
        self.fracture = ChipFracture(model)
        super().__init__(model, data, None, 1.0, physics_step=self._step_physics)
        model.actuator_forcerange[self.jaw_ctrl] = (-0.75, 0.75)
        self.renderer = renderer
        self.frame_callback = None
        self.qpos_addresses = np.r_[self.arm_qpos, model.joint("gripper").qposadr[0]]
        self.control_indices = [*self.arm_ctrl, self.jaw_ctrl]
        self.control_limits = model.actuator_ctrlrange[self.control_indices].copy()
        self.tray_floor = model.geom("snack_tray_base").id
        self.tray_half_size_xy_m = model.geom_size[self.tray_floor, :2] - 0.004
        self.jaw_bodies = {model.body(name).id for name in ("gripper", "moving_jaw_so101_v1")}
        self.fruit_geoms = {}
        for name in (*SNACK_OBJECTS, "snack_carton"):
            body = model.body(name)
            start = int(body.geomadr[0])
            self.fruit_geoms[name] = set(range(start, start + int(body.geomnum[0])))

    def _step_physics(self, _model, data):
        self.fracture.step(data)

    def reset_layout(self, seed=None, *, banana_yaw_deg=0.0):
        reset_scene(self.model, self.data)
        self.fracture.reset()
        if seed is not None:
            rng = np.random.default_rng(seed)
            for name in SNACK_OBJECTS:
                position = self.data.joint(f"{name}_free").qpos
                position[:2] += rng.uniform(-SNACK_JITTER_M, SNACK_JITTER_M, size=2)
        if banana_yaw_deg:
            pose = self.data.joint("banana_free").qpos
            half_yaw = np.radians(banana_yaw_deg) / 2
            rotation = np.array([np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)])
            mujoco.mju_mulQuat(pose[3:7], rotation, pose[3:7].copy())
        if seed is not None or banana_yaw_deg:
            mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.step(1.25, jaw=SNACK_OPEN)

    def render(self):
        if self.frame_callback is not None:
            self.frame_callback()

    def joint_state(self):
        return self.data.qpos[self.qpos_addresses].astype(np.float32)

    def tcp_position(self):
        rotation = self.data.xmat[self.tcp_body].reshape(3, 3)
        return self.data.xpos[self.tcp_body] + rotation @ TCP

    def camera_image(self, camera):
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    def observe(self):
        return {IMAGE_KEY: self.camera_image("overhead"), STATE_KEY: self.joint_state()}

    def _fruit_contacts(self, object_name):
        fruit_geoms = self.fruit_geoms[object_name]
        contacts = set()
        for contact in self.data.contact:
            first, second = map(int, contact.geom)
            if min(first, second) < 0 or contact.efc_address < 0:
                continue
            if first in fruit_geoms:
                contacts.add(second)
            elif second in fruit_geoms:
                contacts.add(first)
        return contacts

    def _fruit_xy_bounds(self, object_name):
        lower, upper = [], []
        for geom in self.fruit_geoms[object_name]:
            center = self.data.geom_xpos[geom, :2]
            axes = self.data.geom_xmat[geom].reshape(3, 3)[:2]
            size = self.model.geom_size[geom]
            kind = self.model.geom_type[geom]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = self.model.geom_dataid[geom]
                start = self.model.mesh_vertadr[mesh]
                count = self.model.mesh_vertnum[mesh]
                outline = self.model.mesh_vert[start:start + count] @ axes.T + center
                lower.append(outline.min(axis=0))
                upper.append(outline.max(axis=0))
                continue
            if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                extent = np.linalg.norm(axes * size, axis=1)
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                extent = np.abs(axes) @ size
            else:  # The remaining fruit geoms are capsules.
                extent = size[0] + np.abs(axes[:, 2]) * size[1]
            lower.append(center - extent)
            upper.append(center + extent)
        return np.min(lower, axis=0), np.max(upper, axis=0)

    def measure_placement(self, object_name):
        contacts = self._fruit_contacts(object_name)
        jaws = {int(self.model.geom_bodyid[geom]) for geom in contacts} & self.jaw_bodies
        lower, upper = self._fruit_xy_bounds(object_name)
        center = self.data.geom_xpos[self.tray_floor, :2]
        margin = np.minimum(lower - (center - self.tray_half_size_xy_m), center + self.tray_half_size_xy_m - upper)
        inside = bool(np.min(margin) >= 0)
        on_tray = self.tray_floor in contacts
        released = not jaws
        velocity = self.data.joint(int(self.model.body(object_name).jntadr[0])).qvel
        speed = float(np.linalg.norm(velocity[:3]))
        angular_speed = float(np.linalg.norm(velocity[3:]))
        settled = speed <= 0.01 and angular_speed <= 0.5
        return {
            "placed": inside and on_tray and released and settled,
            "fully_within_tray_rim": inside,
            "touching_tray_floor": on_tray,
            "no_jaw_contact": released,
            "settled": settled,
            "center_m": self.data.body(object_name).xpos.tolist(),
            "speed_m_s": speed,
            "angular_speed_rad_s": angular_speed,
            "tray_margin_m": float(np.min(margin)),
            "jaw_contacts": len(jaws),
        }


def _banana_grasp(env, *, adapt_heading):
    fruit = env.data.body("banana")
    center = fruit.xpos[:2]
    offset = np.array([-0.0055, -0.0001])
    roll = -120.0
    if adapt_heading:
        orientation = fruit.xmat.reshape(3, 3)
        yaw = np.arctan2(orientation[1, 0], orientation[0, 0])
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        rotated_offset = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]]) @ offset
        nominal = center + offset - (SHOULDER_X, 0)
        rotated = center + rotated_offset - (SHOULDER_X, 0)
        bearing_change = np.arctan2(rotated[1], rotated[0]) - np.arctan2(nominal[1], nominal[0])
        roll += np.degrees(yaw - bearing_change)
        offset = rotated_offset
    return center + offset, roll


def _demo_targets(env, object_name, *, adapt_banana_heading=False):
    """Use the settled fruit pose to adapt the recorded grasp and tray route."""
    fruit_xy = env.data.body(object_name).xpos[:2]
    if object_name == "apple":
        # Offsets and heights from outputs/so101-snacks/apple-ik-explanation/trace.json.
        pick_xy = fruit_xy + (-0.006876, -0.004961)
        drop_xy = (0.315, 0.200)
        return (
            (pick_xy, 0.120, 35, 0, SNACK_OPEN),
            (pick_xy, 0.033, 24, 0, SNACK_OPEN),
            (None, 0.0, 0, 0, SNACK_OPEN),
            (None, 0.0, 0, 0, CLOSED),
            (pick_xy, 0.120, 35, 0, CLOSED),
            (drop_xy, 0.130, 45, 0, CLOSED),
            (drop_xy, 0.052, 36, 0, CLOSED),
            (None, 0.0, 0, 0, SNACK_OPEN),
            ((0.300, 0.196), 0.116, 45, 0, SNACK_OPEN),
        )

    pick_xy, pick_roll = _banana_grasp(env, adapt_heading=adapt_banana_heading)
    drop_xy = (0.308, 0.206)
    return (
        (pick_xy, 0.115, 28, pick_roll, 0.42),
        (pick_xy, 0.015, 14, pick_roll, 0.42),
        (None, 0.0, 0, 0, 0.42),
        (None, 0.0, 0, 0, 0.04),
        (pick_xy, 0.115, 28, pick_roll, 0.04),
        (drop_xy, 0.130, 36, -40, 0.04),
        (drop_xy, 0.031, 31, -40, 0.04),
        (None, 0.0, 0, 0, SNACK_OPEN),
        ((0.298, 0.198), 0.120, 44, -40, SNACK_OPEN),
    )


def record_snack_demo(env, seed, object_name):
    """Record observations before each stage and keep successful pick-and-place episodes."""
    frames, _ = record_snack_groundtruth(env, seed, object_name)
    return frames


def record_snack_groundtruth(env, seed, object_name, *, banana_yaw_deg=0.0, descent_offset_m=None):
    """Record a verified episode with optional yaw and open-jaw descent perturbations."""
    if object_name not in SNACK_OBJECTS:
        raise ValueError(f"Unsupported snack object: {object_name}")
    if object_name != "banana" and (banana_yaw_deg or descent_offset_m is not None):
        raise ValueError("Yaw and descent perturbations require the banana target")
    env.reset_layout(seed, banana_yaw_deg=banana_yaw_deg)
    fruit = env.data.body(object_name)
    start_height = float(fruit.xpos[2])
    start_center = fruit.xpos.tolist()
    settled_yaw_deg = float(np.degrees(np.arctan2(fruit.xmat[3], fruit.xmat[0])))
    adapt_heading = bool(banana_yaw_deg)
    targets = _demo_targets(env, object_name, adapt_banana_heading=adapt_heading)
    alignment = None
    frames = []
    for stage, (seconds, target) in enumerate(zip(SNACK_SECONDS, targets, strict=True)):
        xy, height, tilt, roll, jaw = target
        observed = env.observe()
        stage_name = SNACK_STAGES[stage]
        is_recovery = stage_name == "align" and descent_offset_m is not None
        if is_recovery:
            xy, roll = _banana_grasp(env, adapt_heading=adapt_heading)
            height, tilt = targets[1][1:3]
            correction_target = np.r_[xy, height]
            before = env.tcp_position()
        if xy is None:
            joints = env.data.ctrl[env.arm_ctrl].copy()
        else:
            joints = env.solve(np.r_[xy, height], tilt, roll_degrees=roll)
        frames.append({**observed, "action": np.r_[joints, jaw].astype(np.float32), "stage": stage, "object": object_name})
        commanded_joints = joints
        if stage_name == "descend" and descent_offset_m is not None:
            # Keep the intended descent label, then execute the offset so the next camera frame sees the drift.
            commanded_joints = env.solve(np.r_[xy, height] + descent_offset_m, tilt, roll_degrees=roll)
        env.step(seconds, joints=commanded_joints, jaw=jaw)
        if is_recovery:
            after = env.tcp_position()
            error_before = float(np.linalg.norm(before - correction_target))
            error_after = float(np.linalg.norm(after - correction_target))
            if error_before - error_after < 0.002:
                raise RuntimeError(f"Snack expert failed to correct banana at seed {seed}: {error_before:.4f} to {error_after:.4f} m")
            alignment = {
                "target_tcp_m": correction_target.tolist(),
                "before_tcp_m": before.tolist(),
                "after_tcp_m": after.tolist(),
                "before_error_m": error_before,
                "after_error_m": error_after,
            }
        if stage_name == "lift":
            lifted_m = float(fruit.xpos[2] - start_height)
            lift_jaw_contacts = env.measure_placement(object_name)["jaw_contacts"]
            if lifted_m < MIN_LIFT_M or lift_jaw_contacts != 2:
                raise RuntimeError(f"Snack expert failed to lift {object_name} at seed {seed}")
    env.step(SNACK_SETTLE_S)
    placement = env.measure_placement(object_name)
    other = next(name for name in SNACK_OBJECTS if name != object_name)
    other_on_tray = env.measure_placement(other)["touching_tray_floor"]
    if not placement["placed"] or other_on_tray:
        raise RuntimeError(f"Snack expert failed to place {object_name} at seed {seed}: {placement}")
    return frames, {
        "start_center_m": start_center,
        "settled_yaw_deg": settled_yaw_deg,
        "lifted_m": lifted_m,
        "lift_jaw_contacts": lift_jaw_contacts,
        "placement": placement,
        "other_on_tray": other_on_tray,
        "alignment": alignment,
    }

