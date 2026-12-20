"""Single-process expert checkpoints. The caller checks the recipe and training log."""
import os
from pathlib import Path
import tempfile

import torch


def _parameters(policy, opt):
    params = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    names = {id(p): name for name, p in params.items()}
    groups = [[names[id(p)] for p in g["params"]] for g in opt.param_groups]
    devices = {p.device for p in params.values() if p.is_cuda}
    if len(devices) > 1 or {name for group in groups for name in group} != set(params):
        raise ValueError("Expected a single-device expert with all trainable parameters")
    return params, groups, next(iter(devices), None)


def save_state(out, step, policy, opt, sched, rng, remaining, seconds):
    """Call synchronously after an optimizer update, before drawing the next batch."""
    params, groups, device = _parameters(policy, opt)
    state = dict(step=step, seconds=seconds, remaining=remaining, rng=rng.getstate(),
                 cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device) if device else None,
                 weights={k: p.detach() for k, p in params.items()}, groups=groups,
                 optimizer=opt.state_dict(), scheduler=sched.state_dict())
    # torch.save stages individual GPU storages on CPU without cloning the model.
    target = Path(out) / "expert-resume.pt"
    with tempfile.NamedTemporaryFile(dir=out, prefix=".expert-", delete=False) as stream:
        temp = Path(stream.name)
        try:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


@torch.no_grad()
def restore_state(out, policy, opt, sched, rng):
    params, groups, device = _parameters(policy, opt)
    state = torch.load(Path(out) / "expert-resume.pt", weights_only=True,
                       map_location="cpu", mmap=True)
    weights = state["weights"]
    if state["groups"] != groups or weights.keys() != params.keys():
        raise ValueError("Expert parameters or optimizer ordering changed")
    if (state["cuda"] is None) != (device is None):
        raise ValueError("Expert checkpoint device type changed")
    if any(t.shape != params[k].shape or t.dtype != params[k].dtype for k, t in weights.items()):
        raise ValueError("Expert shape or dtype changed")
    for k, p in params.items():
        p.copy_(weights[k])
    opt.state.clear()
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    rng.setstate(state["rng"])
    torch.set_rng_state(state["cpu"])
    if device is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    return state["step"], state["remaining"], state["seconds"]
