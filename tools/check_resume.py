"""Load the real policy and optimizer on CUDA without running a training step."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path("assets/so101").resolve()))
from study_06 import dual_load
from official_study import active
from study_resume_04 import restore_state
import random
import torch

cfg, policy = dual_load(resident_vision=True)
params = list(active(policy).values())
optimizer = cfg.get_optimizer_preset().build(params)
scheduler = cfg.get_scheduler_preset().build(optimizer, 2048)
step, _, _ = restore_state(Path("models/study-dual-09"), policy, optimizer, scheduler, random.Random())
if len(params) != 104 or len(optimizer.state) != len(params):
    raise RuntimeError("Incomplete optimizer")
print(f"CUDA restore OK: step {step}, {len(params)} tensors, no updates")
