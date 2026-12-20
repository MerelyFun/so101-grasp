from pathlib import Path
from hashlib import file_digest
import torch
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS
from pi05_sort import (FeatureType, PI05Config, PolicyFeature, load_weights,
                       make_pi05_pre_post_processors, place_pi05_on_cuda)
CAMERAS = ("overhead", "snack_overview")

WINDOW = 16

def check(condition, reason):
    if not condition:
        raise ValueError(reason)

def file_hash(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()
STATE = "observation.state"

RGB = {key: f"observation.images.{key}" for key in CAMERAS}
BASE = Path(__file__).resolve().parents[2] / "models/pi05_base"

def configuration(device):
    cfg = PI05Config.from_pretrained(BASE, local_files_only=True, cli_overrides=[f"--device={device}"])
    cfg.device = device
    cfg.input_features = {name: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for name in RGB.values()}
    cfg.input_features[STATE] = PolicyFeature(FeatureType.STATE, (6,))
    cfg.output_features = {"action": PolicyFeature(FeatureType.ACTION, (6,))}
    cfg.chunk_size = WINDOW
    cfg.n_action_steps = 4
    cfg.use_relative_actions = False
    cfg.text_tokenizer_name = str(BASE / "tokenizer")
    cfg.dtype = torch.bfloat16
    cfg.freeze_vision_encoder = True
    cfg.train_expert_only = False
    cfg.gradient_checkpointing = True
    cfg.push_to_hub = False
    cfg.validate_features()
    return cfg

def frozen_policy(cfg):
    device = torch.device(cfg.device)
    policy = load_weights(BASE, cfg)
    if device.type == "cuda":
        # The project loader compares against an indexed torch.device.
        place_pi05_on_cuda(policy, torch.device("cuda", torch.cuda.current_device()))
    policy.train()
    check(not any(p.requires_grad for p in policy.parameters()), "Backbone must stay frozen")
    return policy
