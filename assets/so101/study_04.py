"""Run the approved SO-101 sampling experiment with the official PI05 expert."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from safetensors import safe_open
from official_study import active, load, train
from official_run import check, file_hash, make_pi05_pre_post_processors, read_data, save, torch
from official_eval import run

ORIGINAL = Path("models/study-expert-01")
def screen(policy,pre,post,folder,*,callback=None):
    from study_screen_04 import run_screen
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"screen.json").exists():
        return json.loads((folder/"screen.json").read_text())
    result=run_screen(policy,pre,post,folder)
    if callback: callback()
    print("Screen",folder,result["passes"],flush=True)
    return result

def evaluate(policy,pre,post,model,step,folder,conditions,*,callback=None,scene_seed=50001,control=None):
    from study_physics_04 import score_extra
    path=model/f"step-{step}.safetensors"
    params=active(policy)
    with safe_open(str(path),framework="pt") as f,torch.no_grad():
        check(set(f.keys())==set(params),"Expert keys mismatch")
        for k,v in params.items():
            v.copy_(f.get_tensor(k))
    folder.mkdir(parents=True,exist_ok=True)
    source=dict(file=str(path),sha256=file_hash(path))
    if (folder/"source.json").exists():
        check(source==json.loads((folder/"source.json").read_text()),"Checkpoint changed")
    else:
        save(folder/"source.tmp",source)
        (folder/"source.tmp").replace(folder/"source.json")
    policy.eval()
    screen(policy,pre,post,folder,callback=callback)
    for index,(seed,swap) in enumerate(conditions):
        if control:
            control.boundary()
        dest=folder/f"noise-{seed}-{'swap' if swap else 'original'}"
        if not (dest/"report.json").exists():
            if dest.exists():
                from time import time_ns
                dest.rename(dest.with_name(dest.name+f"-partial-{time_ns()}"))
            run(policy,pre,post,dest,seed=scene_seed,swap=swap,noise_seed=seed,scorer=score_extra,
                **({"progress":control.decision} if control else {}))
            if callback: callback()
        trials=json.loads((dest/"report.json").read_text())["trials"]
        check(len(trials)==8,"Incomplete trials")
        if control:
            check(all((dest/t[key]).stat().st_size > 0
                  for t in trials for key in ("actions","video")), "评测文件不完整。")
            control.group(index+1)
