"""Compare official PI05 expert-only and PEFT configurations."""
import argparse
import json
import random
from pathlib import Path
from time import monotonic
from official_pi05 import native, BASE, torch
from official_run import (read_data, make_batch, save, check, make_pi05_pre_post_processors,
                          save_file, load_file, adapter, restore, file_hash)


def active(policy):
    return {k:v for k,v in policy.named_parameters() if v.requires_grad}


def load(mode):
    cfg = native.configuration("cuda")
    cfg.pretrained_path = BASE
    cfg.chunk_size = cfg.n_action_steps = 50
    cfg.gradient_checkpointing = True
    cfg.train_expert_only = mode=="expert"
    if mode=="high":
        cfg.optimizer_lr = 2.5e-4
        cfg.scheduler_decay_lr = 2.5e-5
    cfg.validate_features()
    base = native.frozen_policy(cfg)
    if mode=="expert":
        for name,p in base.named_parameters():
            if ".paligemma." not in name and ".lm_head." not in name:
                p.requires_grad_(True)
        check(sum(p.numel() for p in active(base).values())==430098464,"Unexpected expert")
        policy=base
    else:
        policy=base.wrap_with_peft(peft_cli_overrides=dict(method_type="LORA",r=16,lora_alpha=32))
    print(mode, sum(p.numel() for p in active(policy).values()),flush=True)
    return cfg,policy


def train(args,cfg,policy,data):
    rows,demos,pools,stats=data
    plan=getattr(args,"plan",None)
    control=getattr(args,"control",None)
    dual=args.mode=="dual"
    expanded=getattr(args,"expanded",False)
    if plan is not None:
        from study_resume_04 import save_state, restore_state
        permitted = (4,8) if plan.get("study")==11 else (4,)
        check(args.mode in ("expert","dual") and args.steps==(2048 if expanded else 512)
              and args.micro in permitted, "Unexpected configuration")
    out=args.model
    probe=getattr(args,"probe",False)
    if not probe:
        out.mkdir(parents=True,exist_ok=args.resume)
    pre,post=make_pi05_pre_post_processors(cfg,stats)
    params=list(active(policy).values())
    preset=cfg.get_optimizer_preset()
    opt=preset.build(params)
    sched=cfg.get_scheduler_preset().build(opt,args.steps)
    recipe=dict(mode=args.mode,base=str(BASE),tasks=[r["task"] for r in rows],sources=rows,
                stats=stats,params=sum(p.numel() for p in params),steps=args.steps,micro=args.micro,
                batch=8,seed=50001,optimizer=str(preset),schedule=str(cfg.get_scheduler_preset()))
    if plan is not None and plan.get("study") == 11:
        # The recovery dataset has a separate pinned index, split and normalization.
        from study_11_data import recipe_for
        recipe = recipe_for(recipe, args, cfg)
    elif plan is not None:
        expected=json.loads(Path(plan["source"]).read_text())
        if expanded:
            # Transferred recipes pin the same model relative to the project root.
            if expected["base"]=="models/pi05_base":
                check(BASE.resolve()==Path(expected["base"]).resolve(),"Unexpected base model directory")
                recipe["base"]=expected["base"]
            check(dual and len(rows)==47 and rows[:11]==expected["sources"],"Unexpected expansion")
            expected.update(sources=rows,tasks=recipe["tasks"],steps=2048)
        if getattr(args,"relative",False):
            from study_relative_check import NAMES
            check(cfg.use_relative_actions and cfg.action_feature_names==NAMES
                  and cfg.relative_exclude_joints==["gripper"],"Relative joint mismatch")
            stats_path="study-relative-fruits-05" if expanded else "study-relative-check-05"
            expected["stats"]=json.loads((Path("outputs")/stats_path/"report.json").read_text())["stats"]
        if dual:
            for field in ("mode","params","optimizer","schedule"):
                expected[field]=recipe[field]
        check(recipe==expected,"Baseline recipe differs")
        if dual:
            recipe.update(peft_targets=args.targets,r=16,lora_alpha=32)
        if getattr(args,"relative",False):
            recipe.update(relative=True,action_feature_names=NAMES,relative_exclude_joints=["gripper"])
        recipe.update(plan_sha256=args.plan_sha,sampling="weighted")
        if expanded:
            recipe.update(sampling="balanced_without_replacement",expanded=True)
            if "sampling" in plan:
                recipe.update(sampling=plan["sampling"],baseline_sha256=plan["baseline_sha256"],
                              development=plan["development"])
        if getattr(args,"parent",None):
            recipe.update(parent=args.parent,seed=args.train_seed,optimizer_reset=True)
    if args.resume:
        check(json.loads((out/"recipe.json").read_text())==recipe,"Changed recipe")
    elif not probe:
        save(out/"recipe.tmp",recipe)
        (out/"recipe.tmp").replace(out/"recipe.json")
    if not args.resume and args.mode!="expert" and not dual:
        policy.peft_config["default"].save_pretrained(out)
    rng=random.Random(recipe["seed"])
    remaining={k:[] for k in pools}
    start=monotonic()
    policy.train()
    torch.manual_seed(recipe["seed"])
    begin=1
    if args.resume and plan is not None:
        step,remaining,seconds=restore_state(out,policy,opt,sched,rng)
        begin=step+1
        start=monotonic()-seconds
    elif args.resume:
        state=torch.load(out/"resume.pt",map_location="cpu",weights_only=True)
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(policy,state["adapter"])
        check(all(torch.equal(v.cpu(),state["adapter"][k]) for k,v in adapter(policy).items()),"Restore mismatch")
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        remaining=state["remaining"]
        rng.setstate(state["rng"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        begin=state["step"]+1
        start=monotonic()-state["seconds"]
        del state
    if args.resume:
        log=out/"training.jsonl"
        old=log.read_bytes().splitlines(keepends=True)
        check(len(old)>=begin-1,"Incomplete log")
        tmp=out/"training.tmp"
        tmp.write_bytes(b"".join(old[:begin-1]))
        (out/f"interrupted-{__import__('time').time_ns()}.jsonl").write_bytes(b"".join(old))
        tmp.replace(log)
    if control:
        control.start(out, begin-1)
    def finish_if_ready(step):
        if step not in ((256,512,1024,2048) if expanded else (256,512)):
            return False
        if control:
            control.screen(step)
        result=args.screen(policy,pre,post,args.output/f"weighted-{step}")
        if control:
            control.after_screen()
        check(policy.training,"Training mode lost after screen")
        if expanded and step<args.steps:
            return False
        if not expanded and step==256 and result["passes"]:
            return False
        save(out/"finished.tmp",dict(step=step,passes=result["passes"],plan_sha256=args.plan_sha))
        (out/"finished.tmp").replace(out/"finished.json")
        return True
    if plan is not None and args.resume and finish_if_ready(begin-1):
        return stats
    for step in range(begin,args.steps+1):
        ids=[]
        for k,pool in pools.items():
            if not remaining[k]:
                remaining[k]=rng.sample(pool,len(pool))
            ids.append(remaining[k].pop())
        if plan is not None:
            check([list(x) for x in ids]==plan["baseline"][step-1],"Baseline sampler mismatch")
            ids=plan["weighted"][step-1]
        opt.zero_grad(set_to_none=True)
        total=0.
        tasks=[]
        for i in range(0,8,args.micro):
            raw=make_batch(demos,ids[i:i+args.micro],cfg)
            tasks.extend(raw["task"])
            expected=raw["action"].clone()
            batch=pre(raw)
            if step==1:
                check((post(batch["action"].clone()).cpu()-expected).abs().max()<1e-5,"Action roundtrip")
            loss,_=policy(batch)
            check(torch.isfinite(loss),"Bad loss")
            (loss*(args.micro/8)).backward()
            total+=loss.item()*args.micro/8
        check(len(set(tasks))==8,"Missing task")
        if step==1:
            missing=[k for k,p in active(policy).items() if p.grad is None]
            check(not missing,str(missing[:5]))
            if dual:
                for group in (".language_model.",".gemma_expert."):
                    gradients=[v.grad.norm().item() for k,v in active(policy).items()
                               if group in k and ".lora_B." in k]
                    check(gradients and min(gradients)>0,f"Missing gradient {group}: {gradients}")
                    print(group,len(gradients),"B gradient minimum",min(gradients),flush=True)
            before=params[-1].detach().clone()
        norm=torch.nn.utils.clip_grad_norm_(params,preset.grad_clip_norm,error_if_nonfinite=True)
        if probe:
            check(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params),"Bad gradients")
            print("CUDA probe OK:",len(params),"gradients, loss",total,"no updates",flush=True)
            return stats
        lr=opt.param_groups[0]["lr"]
        opt.step()
        sched.step()
        row=dict(step=step,loss=total,lr=lr,norm=norm.item(),seconds=monotonic()-start,ids=ids,tasks=tasks,
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
        if step==1:
            row["last_tensor_change"]=(params[-1]-before).abs().max().item()
        with (out/"training.jsonl").open("a") as f:
            print(json.dumps(row),file=f)
        if control:
            control.update(row)
        elif step in (1,2,args.steps) or step%32==0:
            if getattr(args, "progress", None):
                args.progress(row)
            else:
                print(step,total,row["seconds"],row["peak_mib"],flush=True)
        if step in (1,96,256,args.steps) or (expanded and step in (512,1024)):
            opt.zero_grad(set_to_none=True)
            state=active(policy) if args.mode=="expert" or dual else adapter(policy)
            cpu={k:v.detach().cpu().contiguous() for k,v in state.items()}
            check(all(torch.isfinite(v).all() for v in cpu.values()),"Bad weights")
            path=out/f"step-{step}.safetensors"
            save_file(cpu,str(path))
            del cpu
            if step==1:
                with __import__("safetensors").safe_open(str(path),framework="pt") as f:
                    check(all(torch.equal(f.get_tensor(k),v.detach().cpu()) for k,v in state.items()),"Bad save")
                print("Reload verified",flush=True)
        if plan is not None and (control.should_save(step) if control else step==1 or step%32==0):
            opt.zero_grad(set_to_none=True)
            save_state(out,step,policy,opt,sched,rng,remaining,row["seconds"])
            if control:
                control.saved(step)
            else:
                print("Saved expert resume",step,flush=True)
            if finish_if_ready(step):
                return stats
        if args.mode!="expert" and not dual and (step%16==0 or step in (1,args.steps)):
            tmp=out/"resume.tmp"
            torch.save(dict(step=step,adapter=adapter(policy),optimizer=opt.state_dict(),
                            scheduler=sched.state_dict(),remaining=remaining,rng=rng.getstate(),
                            cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                            seconds=row["seconds"]),tmp)
            tmp.replace(out/"resume.pt")
    return stats
