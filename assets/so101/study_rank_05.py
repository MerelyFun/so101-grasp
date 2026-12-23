"""Rank development checkpoints by actual single-command continuous lifts."""
import argparse
import json
from pathlib import Path
from study_goal_eval import _strict, _totals
from snacks_joint import ENGLISH, prompt, save, digest


def rank(folder, *, scene_seed=50001, noise_seeds=(101,102)):
    if len(noise_seeds)!=2 or len(set(noise_seeds))!=2:
        raise ValueError("Expected two distinct development noise seeds")
    screen=json.loads((folder/"screen.json").read_text())
    source=json.loads((folder/"source.json").read_text())
    if digest(Path(source["file"]))!=source["sha256"]:
        raise ValueError("Checkpoint no longer matches evaluation")
    cases={}
    for seed in noise_seeds:
        for swap in (False,True):
            tag=f"noise-{seed}-{'swap' if swap else 'original'}"
            path=folder/tag/"report.json"
            if not path.exists():
                continue
            report=json.loads(path.read_text())
            assert report["noise_seed"]==seed and report["stride"]==10
            assert [r["target"] for r in report["trials"]]==list(ENGLISH)
            for r in report["trials"]:
                name=r["target"]
                assert r["swap"]==swap and r["seed"]==scene_seed and r["frames"]==250
                assert r["task"]==prompt(name) and r["encoder_inputs"]==[r["task"]]*25
                assert len(r["physics"]["items"])==13
                cases.setdefault(name,[]).append(dict(r,**_strict(name,r)))
    scores=[]
    for name,records in cases.items():
        totals=_totals(records)
        scores.append(dict(name=name,task=prompt(name),count=len(records),**totals,
                           original_grasps=sum(r["strict_grasp"] for r in records if not r["swap"]),
                           swapped_grasps=sum(r["strict_grasp"] for r in records if r["swap"])))
    scores.sort(key=lambda v:(-v["strict_grasp"],-v["strict_placement"],v["wrong_contact"]))
    complete=len(scores)==8 and all(r["count"]==4 for r in scores)
    best=scores[0] if complete and scores[0]["strict_grasp"] else None
    return dict(source=source,complete=complete,first10=screen["first10"],scores=scores,candidate=best)
