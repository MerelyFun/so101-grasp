"""CPU check of LeRobot's relative-action processors on the recorded SO-101 windows."""
from pathlib import Path
import numpy as np
import torch
from official_study import native
from official_run import STATE, read_data, make_batch, make_pi05_pre_post_processors, save
from lerobot.datasets.compute_stats import compute_relative_action_stats

NAMES=["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper"]


def relative_stats(cfg,data):
    _,demos,pools,stats=data
    cfg.use_relative_actions=True
    cfg.action_feature_names=NAMES.copy()
    cfg.relative_exclude_joints=["gripper"]
    cfg.validate_features()
    n=cfg.chunk_size
    valid=[(e,i) for pool in pools.values() for e,i in pool if 4*i+n<=len(demos[e]["action"])]
    # Each complete window forms one independent stats segment. Only the
    # first state is used by compute_relative_action_stats for a length-n segment.
    dataset={"action":np.concatenate([demos[e]["action"][4*i:4*i+n] for e,i in valid]),
             STATE:np.repeat(np.stack([demos[e][STATE][i] for e,i in valid]),n,axis=0),
             "episode_index":np.repeat(np.arange(len(valid)),n)}
    action=compute_relative_action_stats(dataset,{"action":{"shape":(6,),"names":NAMES}},n,["gripper"])
    return {STATE:stats[STATE],"action":{k:v.tolist() for k,v in action.items()}},len(valid)
