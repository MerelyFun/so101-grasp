"""Refine SmolVLA waypoint targets with camera geometry and inverse kinematics."""

from dataclasses import dataclass

import mujoco
import numpy as np

from smolvla_data import JOINTS, STAGE_SECONDS
from sort_demo import CLOSED, DROP_HEIGHT, OPEN, PICK_HEIGHT, RELEASE, TCP, SortDemo


# The 30 mm radius keeps neighboring pickup sites distinct in the sorting scene.
# At 128×128, their overhead camera scale is roughly 5 mm per pixel.
PICK_RADIUS = 0.030
PICK_MARGIN = 0.005
BIN_RADIUS = 0.090
RETRY_RADIUS = 0.010
SLOT_OFFSETS = np.array([[-0.018, 0.0], [0.018, 0.0]])


@dataclass(frozen=True)
class GeometryCandidate:
    waypoints: np.ndarray
    pick_xy: np.ndarray
    bin_xy: np.ndarray
    release_xy: np.ndarray
    bin_index: int
    slot_index: int
    cube_class: str | None = None


class GeometryController:
    """Fit a physical grasp and release to the policy's chosen pickup and bin."""

    def __init__(self, env, vision, detail_renderer=None):
        self.env = env
        self.vision = vision
        self.detail_renderer = detail_renderer
        self.solver = SortDemo(env.model, mujoco.MjData(env.model), None, 1.0)
        # Order by fixture position. The color lookup is used only in matching mode.
        fixtures = [(color, env.model.body(f"{color}_bin").pos[:2].copy()) for color in ("red", "blue")]
        fixtures.sort(key=lambda item: item[1][1])
        self.bin_centers = np.array([center for _, center in fixtures])
        self.bin_index_by_color = {color: index for index, (color, _) in enumerate(fixtures)}
        self.attempted_slots = np.zeros((len(self.bin_centers), len(SLOT_OFFSETS)), dtype=bool)

    def tcp_xy(self, arm_angles):
        solver = self.solver
        data = solver.kinematics
        data.qpos[solver.arm_qpos] = arm_angles
        mujoco.mj_kinematics(solver.model, data)
        rotation = data.xmat[solver.tcp_body].reshape(3, 3)
        return (data.xpos[solver.tcp_body] + rotation @ TCP)[:2]

    def detections(self, image):
        # Use geometric order as well, so equal scores cannot inherit the detector's color order.
        valid = [(color, xy) for color, xy in self.vision.detect(image) if np.all(np.isfinite(xy))]
        return sorted(valid, key=lambda detection: tuple(detection[1]))

    def detail_image(self):
        self.detail_renderer.update_scene(self.env.data, camera="overhead")
        return self.detail_renderer.render()

    def refine(self, raw_waypoints, image):
        trace = {"mode": "direct_fallback"}
        if raw_waypoints.shape != (len(STAGE_SECONDS), len(JOINTS)) or not np.all(np.isfinite(raw_waypoints)):
            raise ValueError("Geometry controller requires a finite SO-101 waypoint chunk")
        limits = self.env.control_limits
        waypoints = np.clip(raw_waypoints, limits[:, 0], limits[:, 1])
        pick = np.mean([self.tcp_xy(waypoints[stage, :5]) for stage in (1, 2)], axis=0)
        release = np.mean([self.tcp_xy(waypoints[stage, :5]) for stage in (5, 6)], axis=0)
        # Ignore the detector's class labels. The predicted grasp chooses among all visible cubes.
        cubes = np.asarray([xy for _, xy in self.detections(image)]).reshape(-1, 2)
        trace.update(predicted_pick_xy=pick.tolist(), predicted_release_xy=release.tolist(), detected_xy=cubes.tolist())

        distances = np.linalg.norm(cubes - pick, axis=1)
        order = np.argsort(distances)
        if len(order) == 0 or distances[order[0]] > PICK_RADIUS:
            trace["reason"] = "no_nearby_cube"
            return raw_waypoints, trace
        if len(order) > 1 and distances[order[1]] - distances[order[0]] < PICK_MARGIN:
            trace["reason"] = "ambiguous_cube"
            return raw_waypoints, trace
        selected_pick = cubes[order[0]]
        trace["selected_pick_xy"] = selected_pick.tolist()

        # Select the release independently from the pickup, using only the policy's release XY.
        bin_distances = np.linalg.norm(self.bin_centers - release, axis=1)
        bin_index = int(np.argmin(bin_distances))
        if bin_distances[bin_index] > BIN_RADIUS:
            trace["reason"] = "no_nearby_bin"
            return raw_waypoints, trace
        bin_center = self.bin_centers[bin_index]
        trace["selected_bin_xy"] = bin_center.tolist()
        slots = bin_center + SLOT_OFFSETS
        available = np.flatnonzero(~self.attempted_slots[bin_index])
        if len(available) == 0:
            trace["reason"] = "bin_slots_already_attempted"
            return raw_waypoints, trace
        closest = np.argmin(np.linalg.norm(slots[available] - release, axis=1))
        slot_index = int(available[closest])
        selected_release = slots[slot_index]
        trace["selected_release_xy"] = selected_release.tolist()

        try:
            refined = self.solve_waypoints(selected_pick, selected_release)
        except RuntimeError as error:
            trace.update(reason="ik_unreachable", detail=str(error))
            return raw_waypoints, trace
        self.attempted_slots[bin_index, slot_index] = True
        trace["mode"] = "geometry"
        return refined, trace

    def candidates(self, image, matching=False):
        """Enumerate feasible motions over all visible blocks and available geometric slots."""
        candidates = []
        for color, pick_xy in self.detections(image):
            bin_indices = (self.bin_index_by_color[color],) if matching else range(len(self.bin_centers))
            for bin_index in bin_indices:
                bin_xy = self.bin_centers[bin_index]
                slots = bin_xy + SLOT_OFFSETS
                available = np.flatnonzero(~self.attempted_slots[bin_index])
                for slot_index in available:
                    release_xy = slots[slot_index]
                    try:
                        waypoints = self.solve_waypoints(pick_xy, release_xy)
                    except RuntimeError:
                        continue
                    candidates.append(
                        GeometryCandidate(
                            waypoints, pick_xy, bin_xy, release_xy, bin_index, int(slot_index),
                            color if matching else None,
                        )
                    )
                    if matching:
                        break
        return candidates

    def commit(self, candidate):
        # Track issued attempts without querying final simulator placements.
        self.attempted_slots[candidate.bin_index, candidate.slot_index] = True

    def retry_matching_pick(self, candidate):
        """Retry the same source and destination once if the selected cube still appears at its source."""
        trace = {"status": "source_not_observed"}
        matches = [
            xy for color, xy in self.detections(self.detail_image())
            if color == candidate.cube_class and np.linalg.norm(xy - candidate.pick_xy) <= RETRY_RADIUS
        ]
        if not matches:
            return None, trace
        updated_pick = min(matches, key=lambda xy: np.linalg.norm(xy - candidate.pick_xy))
        trace["pick_xy"] = updated_pick.tolist()
        try:
            targets = self.solve_waypoints(updated_pick, candidate.release_xy)
        except RuntimeError as error:
            trace.update(status="ik_unreachable", detail=str(error))
            return None, trace
        trace["status"] = "executed"
        return targets, trace

    def solve_waypoints(self, pick, release):
        solver = self.solver
        solver.data.ctrl[:] = self.env.data.ctrl
        stages = (
            (pick, 0.115, 28, OPEN),
            (pick, PICK_HEIGHT, 15, OPEN),
            (None, None, None, CLOSED),
            (pick, 0.135, 35, CLOSED),
            (release, 0.120, 30, CLOSED),
            (release, DROP_HEIGHT, 22, CLOSED),
            (None, None, None, RELEASE),
        )
        targets = []
        for xy, height, tilt, jaw in stages:
            if xy is not None:
                solver.data.ctrl[solver.arm_ctrl] = solver.solve(np.r_[xy, height], tilt)
            targets.append(np.r_[solver.data.ctrl[solver.arm_ctrl], jaw])
        return np.array(targets)

