"""Verify fruit placement from the camera and repeat a missed pickup in place."""

import numpy as np

from pi05_snacks_data import SNACK_OBJECTS, SNACK_OPEN, SNACK_STAGES
from pi05_snacks_vision import classify_snack
from smolvla_data import IMAGE_KEY
from snack_viewer import READY_POSE
from sort_demo import ARM_JOINTS, TCP
import mujoco


VERIFY_INTERVAL_S = 0.20
STABLE_IMAGE_SHIFT_M = 0.004
PARK_MIN_TIP_HEIGHT_M = 0.075
PARK_MIN_JAW_RAD = 0.55
RETAIN_STAGES = frozenset(("close", "lift", "carry", "lower"))


def _classify_scene(observation):
    return {name: classify_snack(observation[IMAGE_KEY], name) for name in SNACK_OBJECTS}


def _verify_scene(env):
    """Check that the same visible fruit remains near its image position as we wait."""
    before = _classify_scene(env.observe())
    env.step(VERIFY_INTERVAL_S)
    after = _classify_scene(env.observe())
    for name in SNACK_OBJECTS:
        first, last = before[name], after[name]
        first_center, last_center = first.get("center_xy_m"), last.get("center_xy_m")
        shift = None
        if first_center is not None and last_center is not None:
            shift = float(np.linalg.norm(np.asarray(first_center) - last_center))
        last["stable"] = (
            first["status"] == last["status"]
            and shift is not None and shift <= STABLE_IMAGE_SHIFT_M
        )
        last["observed_shift_m"] = shift
    return after


def _clear_return_path(env, state, ready):
    if not np.isfinite(state).all():
        return False
    for joints in np.linspace(state[:5], ready, num=25):
        env.kinematics.qpos[env.arm_qpos] = joints
        mujoco.mj_kinematics(env.model, env.kinematics)
        body = env.tcp_body
        tip = env.kinematics.xpos[body] + env.kinematics.xmat[body].reshape(3, 3) @ TCP
        if tip[2] < PARK_MIN_TIP_HEIGHT_M:
            return False
    return True


def _park_clear_arm(env, state):
    """Clear the camera with the open arm along a high joint path."""
    ready = np.array([READY_POSE[name] for name in ARM_JOINTS])
    if state[-1] < PARK_MIN_JAW_RAD or not _clear_return_path(env, state, ready):
        return False
    env.step(1.25, joints=ready, jaw=SNACK_OPEN)
    return True


def park_after_empty_pick(env):
    """Open in place and wait for the jaw encoder before returning to the camera-clear pose."""
    ready = np.array([READY_POSE[name] for name in ARM_JOINTS])
    if not _clear_return_path(env, env.joint_state(), ready):
        return False
    env.step(0.4, jaw=SNACK_OPEN)
    for _ in range(3):
        if env.joint_state()[-1] >= PARK_MIN_JAW_RAD:
            break
        env.step(0.2)
    return _park_clear_arm(env, env.joint_state())


def _forced_open_predictor(predict):
    """Inject a first-attempt failure to pick up, without moving fruit in the simulator."""
    def forced_open(observation, object_name, stage_index):
        action = predict(observation, object_name, stage_index)
        if hasattr(predict, "last_visual_correction"):
            forced_open.last_visual_correction = predict.last_visual_correction
        if SNACK_STAGES[stage_index] in RETAIN_STAGES:
            action = action.copy()
            action[-1] = SNACK_OPEN
        return action

    return forced_open


def _next_action(vision, target, other):
    """Decide from images which outcome the last attempt left us with."""
    if vision[other]["status"] in ("placed", "edge"):
        return "other_fruit_at_tray"
    observed = vision[target]
    if observed["status"] == "unknown":
        return "target_uncertain"
    if not observed["stable"]:
        return "target_unstable"
    if observed["status"] == "placed":
        return "placed"
    if observed["status"] == "edge":
        return "target_at_tray_edge"
    if observed["status"] == "source":
        return "retry"
    return "outside_pickup_region"


def rollout_snacks_with_retry(env, predictor_for_attempt, object_name, *, rollout,
                             max_attempts=3, inject_first_miss=False):
    """Try a fresh learned rollout on each attempt, leaving the fruit where it landed.

    ``rollout`` can record ground-truth results for benchmarking. Only the image
    classifications and observed arm state drive the decisions here.
    """
    if object_name not in SNACK_OBJECTS or max_attempts < 1:
        raise ValueError("Choose a supported fruit and at least one attempt")
    other = next(name for name in SNACK_OBJECTS if name != object_name)
    vision = _classify_scene(env.observe())
    attempts = []
    latest = {}
    stop_reason = "attempt_limit"
    if vision[object_name]["status"] == "placed":
        vision = _verify_scene(env)
        stop_reason = _next_action(vision, object_name, other)
        if stop_reason == "placed":
            stop_reason = "already_placed"
        elif stop_reason == "retry":
            stop_reason = "target_unstable"
    elif vision[other]["status"] in ("placed", "edge"):
        stop_reason = "other_fruit_at_tray"
    else:
        for attempt in range(max_attempts):
            before = vision
            predict = predictor_for_attempt(attempt)
            forced_open = inject_first_miss and attempt == 0
            if forced_open:
                predict = _forced_open_predictor(predict)
            latest = rollout(env, predict, object_name)
            parked = bool(latest.get("early_empty_stage")) or _park_clear_arm(env, env.joint_state())
            vision = _verify_scene(env)
            attempts.append({
                **latest,
                "attempt": attempt + 1,
                "vision_before": before,
                "vision_after": vision,
                "forced_open": forced_open,
                "arm_parked": parked,
            })
            stop_reason = _next_action(vision, object_name, other)
            if stop_reason != "retry":
                break
            if attempt + 1 == max_attempts:
                stop_reason = "attempt_limit"
                break
            if not parked:
                stop_reason = "arm_not_clear_for_retry"
                break

    target_placed = stop_reason in ("already_placed", "placed")
    defaults = {
        "object": object_name,
        "success": target_placed,
        "target_placed": target_placed,
        "wrong_object_placed": vision[other]["status"] == "placed",
        "stages": [],
    }
    return {
        **defaults,
        **latest,
        "attempts": attempts,
        "vision": vision,
        "stop_reason": stop_reason,
        "retry_count": max(0, len(attempts) - 1),
    }

