"""Local data adapter and run records. Training loss/sampling belong to LeRobot."""
import argparse
import json
import random
from pathlib import Path
from time import monotonic
from importlib.metadata import version
import numpy as np
import torch
from lerobot.datasets.utils import delta_window
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from pi05_snacks_preflight import BASE, RGB, STATE, OBS_LANGUAGE_TOKENS, check, file_hash, make_pi05_pre_post_processors
from snacks_joint import ENGLISH, prompt, save


def read_data(bowl, *, fruit_index=None):
    prior = json.loads(Path("outputs/native-replay-01/index.json").read_text())["episodes"]
    rows = [r for r in prior if r["score"]["success"] and r["object"]!="bowl_chip"]
    extra = json.loads(bowl.read_text())["episodes"]
    check(len(extra)==1 and extra[0]["object"]=="bowl_chip","Expected one bowl demo")
    rows.extend(extra)
    if fruit_index is not None:
        fruit_index = Path(fruit_index)
        audit = json.loads(fruit_index.with_name("audit.json").read_text())
        check(file_hash(fruit_index)==audit["index_sha256"], "Fruit audit mismatch")
        manifest = json.loads(fruit_index.read_text())
        check((manifest["hz"],manifest["stride"],manifest["layout"])==(20,4,"original_six"),
              "Incompatible fruit data")
        pairs = {}
        known = {(r["start"],r["task"]) for r in rows}
        for r in manifest["episodes"]:
            check(r["score"]["physics"]["strict_success"] and (r["start"],r["task"]) not in known,
                  "Rejected or repeated fruit example")
            known.add((r["start"],r["task"]))
            pairs.setdefault((r["start"],r["initial_rgb"]),[]).append(r["object"])
        check(len(pairs)==audit["layouts"] and all(sorted(v)==["apple","banana"] for v in pairs.values()),
              "Unpaired fruit data")
        rows.extend(manifest["episodes"])
    demos = []
    pools = {k:[] for k in ENGLISH}
    for r in rows:
        path = Path(r["file"])
        check(r["score"]["success"] and r["seed"]<60000 and file_hash(path)==r["sha256"],"Unverified demo")
        with np.load(path) as f:
            x = {k:f[k] for k in RGB}
            x[STATE],x["action"] = f["states"].astype(np.float32),f["actions"].astype(np.float32)
            x["task"] = str(f["task"])
        check(x["task"]==r["task"]==prompt(r["object"]),"Unexpected label")
        n = len(x[STATE])
        check(x[STATE].shape==(n,6) and x["action"].shape==(r["frames"],6)
              and n==(r["frames"]+3)//4 and all(x[k].shape==(n,224,224,3) for k in RGB),"Bad demo shape")
        pools[r["object"]].extend((len(demos),i) for i in range(n))
        demos.append(x)
    check(all(pools.values()),"Need all eight tasks")
    stats = {}
    for k in (STATE,"action"):
        a = np.concatenate([d[k] for d in demos])
        check(np.isfinite(a).all(),"Nonfinite data")
        stats[k] = dict(q01=np.quantile(a,.01,axis=0).tolist(), q99=np.quantile(a,.99,axis=0).tolist(),
                        mean=a.mean(0).tolist(),std=a.std(0).tolist(),min=a.min(0).tolist(),max=a.max(0).tolist())
    return rows,demos,pools,stats


def make_batch(demos,ids,cfg):
    examples = [(demos[e],i) for e,i in ids]
    raw = {v:torch.from_numpy(np.stack([d[k][i] for d,i in examples])).permute(0,3,1,2).float()/255
           for k,v in RGB.items()}
    raw[STATE] = torch.from_numpy(np.stack([d[STATE][i] for d,i in examples]))
    raw["task"] = [d["task"] for d,i in examples]
    windows = []
    for d,i in examples:
        a = d["action"]
        idx,_ = delta_window(i*4,cfg.action_delta_indices,0,len(a))
        windows.append(a[idx])
    raw["action"] = torch.from_numpy(np.stack(windows))
    return raw


def adapter(model):
    return get_peft_model_state_dict(model,save_embedding_layers=False)


def restore(policy,path):
    weights=load_file(str(path))
    check(set(adapter(policy))==set(weights),"Adapter target mismatch")
    set_peft_model_state_dict(policy,weights)
    check(all(torch.equal(v.detach().cpu(),weights[k]) for k,v in adapter(policy).items()),"Adapter mismatch")
