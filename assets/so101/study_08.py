"""Joint PI05 LoRA with expanded fruit coverage, official 50-step training."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace
from functools import partial
from study_04 import (ORIGINAL, read_data, check, file_hash, evaluate, train, screen,
                      torch, make_pi05_pre_post_processors)
from study_06 import TARGETS, dual_load, relative_stats, native
from study_rank_05 import rank

ROOT=Path("outputs/study-08")
MODEL=Path("models/study-dual-08")
FRUIT=Path("outputs/study-fruits-05/index.json")


def plan_for(pools,seed=50001):
    rng=random.Random(seed)
    remaining={k:[] for k in pools}
    batches=[]
    for _ in range(2048):
        batch=[]
        for k,pool in pools.items():
            if not remaining[k]:
                remaining[k]=rng.sample(pool,len(pool))
            batch.append(list(remaining[k].pop()))
        batches.append(batch)
    for j,pool in enumerate(pools.values()):
        check(set(tuple(b[j]) for b in batches)==set(pool),"Missing observations")
    digest=hashlib.sha256(json.dumps(batches).encode()).hexdigest()
    return dict(baseline=batches,weighted=batches,source=str(ORIGINAL/"recipe.json")),digest


def main():
    global ROOT, MODEL
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["check","train","compare"])
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--extend",action="store_true")
    parser.add_argument("--checkpoint",type=int,choices=[256,512,1024,2048])
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.checkpoint is not None or args.output is not None:
        if args.phase!="compare" or args.output is None or args.checkpoint is None or args.output.exists():
            parser.error("Use compare --checkpoint STEP --output NEW_DIRECTORY")
    seed=50001
    if args.extend:
        seed=50002
        parent=MODEL/"step-2048.safetensors"
        parent_sha=file_hash(parent)
        check(parent_sha=="377ee9a9b1c6768c605dcafd3a4da3240f57e64730da26744a4e3bfed8159c51","Parent changed")
        ROOT,MODEL=Path("outputs/study-09"),Path("models/study-dual-09")
    check(file_hash(FRUIT)=="73254b19076eb91977006d3cd18bea1359e2f31c72baab217520005b60005397","Fruit manifest changed")
    data=read_data(Path("outputs/native-bowl-03/index.json"),fruit_index=FRUIT)
    plan,digest=plan_for(data[2],seed)
    print("Plan",digest,{k:len(v) for k,v in data[2].items()},flush=True)
    torch.manual_seed(50001)
    if args.phase=="check":
        cfg=native.configuration("cpu")
        cfg.chunk_size=cfg.n_action_steps=50
    else:
        cfg,policy=dual_load(resident_vision=args.extend and args.phase=="train")
    stats,count=relative_stats(cfg,data)
    check(count==1222 and stats==json.loads(Path("outputs/study-relative-fruits-05/report.json").read_text())["stats"],
          "Wrong normalization")
    if args.phase=="check":
        if args.extend:
            recipe=json.loads((MODEL/"recipe.json").read_text())
            check(recipe["sources"]==data[0] and recipe["stats"]==stats
                  and recipe["plan_sha256"]==digest and recipe["parent"]["sha256"]==parent_sha
                  and recipe["peft_targets"]==TARGETS,"Resume recipe mismatch")
            check(Path(recipe["base"]).resolve()==Path("models/pi05_base").resolve(),"Base path mismatch")
            state=torch.load(MODEL/"expert-resume.pt",map_location="cpu",weights_only=True)
            lines=(MODEL/"training.jsonl").read_text().splitlines()
            check(len(state["weights"])==len(state["optimizer"]["state"])==104 and
                  len(lines)>=state["step"] and json.loads(lines[state["step"]-1])["step"]==state["step"],
                  "Incomplete checkpoint")
            print("Verified resume step",state["step"],flush=True)
        return
    def progress():
        print(ROOT,list(ROOT.glob("*/*/report.json")),flush=True)
    if args.phase=="train":
        opts=SimpleNamespace(model=MODEL,resume=args.resume,mode="dual",steps=2048,micro=4,
                             plan=plan,plan_sha=digest,relative=True,expanded=True,targets=TARGETS,
                             screen=partial(screen,callback=progress),output=ROOT)
        if args.extend:
            from official_study import active
            from safetensors.torch import load_file
            weights=load_file(str(parent))
            params=active(policy)
            check(params.keys()==weights.keys(),"Parent mismatch")
            with torch.no_grad():
                for name,p in params.items():
                    p.copy_(weights[name])
                    check(torch.equal(p.cpu(),weights[name]),"Warm start failed")
            opts.parent=dict(file=str(parent),sha256=parent_sha)
            opts.train_seed=seed
            print("Warm start verified",parent_sha,flush=True)
        train(opts,cfg,policy,(*data[:3],stats))
        return
    recipe=json.loads((MODEL/"recipe.json").read_text())
    check(recipe["plan_sha256"]==digest and recipe["stats"]==stats and recipe["sources"]==data[0],"Recipe changed")
    pre,post=make_pi05_pre_post_processors(cfg,stats)
    if args.output:
        ROOT=args.output
    for step in ([args.checkpoint] if args.checkpoint else (2048,1024,512,256)):
        folder=ROOT/f"weighted-{step}"
        evaluate(policy,pre,post,MODEL,step,folder,[(101,False),(101,True),(102,False),(102,True)],
                 callback=progress)
        report=rank(folder)
        (folder/"development.json").write_text(json.dumps(report,indent=2))
        print(step,report["scores"],flush=True)


if __name__=="__main__":
    main()
