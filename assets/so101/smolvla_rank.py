"""Score feasible SO-101 trajectories against a policy's learned action field."""

import numpy as np
import torch
from lerobot.utils.constants import ACTION


@torch.inference_mode()
def rank_waypoints(policy, preprocessor, observation, waypoints):
    """Compare candidate chunks under the same observation, text, and noise."""
    device = torch.device(policy.config.device)
    actions = torch.as_tensor(np.asarray(waypoints), dtype=torch.float32, device=device)
    count = len(actions)
    batch = {
        key: value.expand(count, *value.shape[1:]) if isinstance(value, torch.Tensor) else [value] * count
        for key, value in observation.items()
    }
    batch[ACTION] = actions
    batch = preprocessor(batch)
    shape = (1, policy.config.chunk_size, policy.config.max_action_dim)
    noise = torch.randn(shape, device=device).expand(count, -1, -1)
    # Moderate noise tests how well each proposed trajectory fits the learned
    # field. High noise also asks whether the observation alone supports it.
    noise_levels = (0.50, 0.75, 0.95)
    if policy.name == "pi05":
        from pi05_sort import candidate_costs

        return candidate_costs(policy, batch, noise, noise_levels)

    costs = torch.zeros(count, device=device)
    for level in noise_levels:
        time = torch.full((count,), level, device=device)
        for shared_noise in (noise, -noise):
            loss, _ = policy(batch, noise=shared_noise, time=time, reduction="none")
            costs += loss
    return (costs / (2 * len(noise_levels))).cpu().numpy()

