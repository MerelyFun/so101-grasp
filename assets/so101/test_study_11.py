"""Offline regression for study 11. No PI05 forward, gradient or weight update."""
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from safetensors.torch import load_file

import study_06
import study_11 as entry
import study_11_data as dataset


class StopBeforeForward(Exception):
    pass


class Fixture(torch.nn.Module):
    def __init__(self, tensors):
        super().__init__()
        self.stub = {k: torch.nn.Parameter(torch.zeros_like(v)) for k, v in tensors.items()}

    def named_parameters(self, *args, **kwargs):
        return iter(self.stub.items())

    def forward(self, batch):
        assert batch["action"].shape == (self.micro, 50, 6)
        raise StopBeforeForward()


class TestStudy11(unittest.TestCase):
    def test_preparation_and_interrupt(self):
        with TemporaryDirectory() as temp, patch.object(entry, "MODEL", Path(temp)/"model"), \
                patch.object(entry, "OUTPUT", Path(temp)/"results"):
            data, plan, audit, mode = entry.prepare()
            self.assertEqual(mode, "fresh")
            self.assertEqual((audit["episodes"], audit["windows"]), (110, 2090))
            self.assertEqual(sum(audit["recoveries"].values()), 30)
            self.assertEqual(sum(audit["withdrawals"].values()), 9)
            self.assertEqual(audit["plan_sha256"],
                             "30bb8e4f2051f497163ee28b94fe66f978cf43f00c9d28ed5ea5e5752a2112c2")
            for batch in plan["weighted"]:
                self.assertEqual([data[0][i]["object"] for i, _ in batch], list(dataset.ENGLISH))
            cfg = study_06.native.configuration("cpu")
            cfg.chunk_size = cfg.n_action_steps = 50
            cfg.optimizer_lr, cfg.scheduler_decay_lr = 2.5e-4, 2.5e-5
            weights = load_file(str(dataset.PARENT))
            policy = Fixture(weights)
            with patch.object(study_06, "dual_load", return_value=(cfg, policy)):
                for profile,micro in dataset.PROFILES.items():
                    policy.micro=micro
                    with self.assertRaises(StopBeforeForward):
                        entry.fit(data, plan, False, profile, probe=True)
                self.assertFalse(entry.MODEL.exists())
                policy.micro=8
                with self.assertRaises(StopBeforeForward):
                    entry.fit(data, plan, False, "resident8")
            self.assertTrue(all(torch.equal(t, weights[k]) for k,t in policy.named_parameters()))
            self.assertFalse((entry.MODEL/"training.jsonl").exists())
            self.assertEqual(entry.validate_saved(data, plan), "uninitialized")
            # Synthetic metadata for the launcher. The optimizer itself is exercised
            # by test_study_train_04 on a one-parameter CPU regression fixture.
            step = 37  # A user-requested pause can occur between periodic saves.
            state = dict(step=step, weights=weights, optimizer=dict(state={i:dict(step=step) for i in range(104)}),
                         remaining={}, scheduler=dict(last_epoch=step), rng=random.getstate(),
                         cpu=torch.get_rng_state(), cuda=torch.zeros(1, dtype=torch.uint8))
            torch.save(state, entry.MODEL/"expert-resume.pt")
            log = entry.MODEL/"training.jsonl"
            with log.open("w") as dest:
                for i, ids in enumerate(plan["weighted"][:step]):
                    row = dict(step=i+1, loss=.02, ids=ids, tasks=[data[0][e]["task"] for e,_ in ids])
                    print(json.dumps(row), file=dest)
            self.assertEqual(entry.validate_saved(data, plan), "resume")
            with self.assertRaises(ValueError):
                entry.validate_saved(data, dict(plan, plan_sha256="changed"))
            log.write_text("{}\n")
            with self.assertRaises(ValueError):
                entry.validate_saved(data, plan)

    def test_profile(self):
        self.assertEqual(entry.profiles(30), ["resident8","resident4","split4"])
        self.assertEqual(entry.profiles(21), ["resident4","split4"])
        self.assertEqual(entry.profiles(7), ["split4"])
        def attempt(name):
            if name == "resident8":
                raise torch.cuda.OutOfMemoryError()
            return 42
        self.assertEqual(entry.choose_profile(entry.profiles(29),attempt), ("resident4",42))
        with self.assertRaises(RuntimeError):
            entry.choose_profile(["resident8"],attempt)
        with self.assertRaises(ValueError):
            entry.choose_profile(entry.profiles(30),lambda name:int(name))

    def test_model_layout(self):
        # Validate the official model graph and adapter on the meta device.
        from pi05_sort import PI05Policy, init_empty_weights, place_pi05_on_cuda
        from official_study import active
        from safetensors import safe_open
        cfg=study_06.native.configuration("cpu")
        cfg.chunk_size=cfg.n_action_steps=50
        cfg.device=None
        with init_empty_weights(include_buffers=False):
            policy=PI05Policy(cfg)
        cfg.device="cpu"
        policy.eval().requires_grad_(False)
        place_pi05_on_cuda(policy,torch.device("meta"),full_resident=True)
        wrapper=policy.wrap_with_peft(peft_cli_overrides=dict(
            method_type="LORA",r=16,lora_alpha=32,target_modules=dataset.TARGETS))
        params=active(wrapper.get_base_model())
        self.assertEqual((len(params),sum(v.numel() for v in params.values())),(104,1795072))
        with safe_open(str(dataset.PARENT),framework="pt",device="cpu") as f:
            self.assertEqual(set(params),set(f.keys()))
            for k,v in params.items():
                self.assertEqual(list(v.shape),f.get_slice(k).get_shape())

    def test_evaluation_wiring(self):
        """Exercise ranking of synthetic fixtures, never run a PI05 prediction."""
        from contextlib import ExitStack, redirect_stdout
        from io import StringIO
        import official_run, study_04
        source=entry.read(dataset.INDEX)["episodes"][:11]
        starts=["fixture-a","fixture-b"]
        old_model, old_stats=entry.reference()
        new_stats={"fixture":True}
        def fixture(policy, pre, post, model, step, folder, conditions, *, scene_seed, callback):
            self.assertEqual(pre, old_stats if model==old_model else new_stats)
            path=model/f"step-{step}.safetensors"
            entry.atomic(folder/"source.json",dict(file=str(path),sha256=dataset.file_hash(path)))
            entry.atomic(folder/"screen.json",dict(first10={}))
            for noise,swap in conditions:
                loc=folder/f"noise-{noise}-{'swap' if swap else 'original'}"
                loc.mkdir()
                trials=[]
                for name in dataset.ENGLISH:
                    item=next(r for r in source if r["object"]==name)
                    task=item["task"]
                    trials.append(dict(item["score"],target=name,task=task,encoder_inputs=[task]*25,
                        seed=scene_seed,swap=swap,start=starts[int(swap)],camera_hash="fixture",
                        frames=250,actions="stub",video="stub"))
                (loc/"stub").write_bytes(b"fixture")
                entry.atomic(loc/"report.json",dict(trials=trials,noise_seed=noise,stride=10))
        with TemporaryDirectory() as tmp,ExitStack() as ctx:
            root=Path(tmp)
            ctx.enter_context(patch.object(entry,"MODEL",root))
            ctx.enter_context(patch.object(entry,"OUTPUT",root))
            ctx.enter_context(patch.object(entry,"DONE",root/"done.json"))
            ctx.enter_context(patch.object(study_06,"dual_load",
                return_value=(study_06.native.configuration("cpu"),None)))
            ctx.enter_context(patch.object(official_run,"make_pi05_pre_post_processors",
                side_effect=lambda cfg,norm:(norm,None)))
            ctx.enter_context(patch.object(study_04,"evaluate",side_effect=fixture))
            (root/"step-2048.safetensors").write_bytes(b"fixture only")
            entry.atomic(root/"recipe.json",dict(profile="resident8"))
            entry.atomic(root/"finished.json",{})
            with redirect_stdout(StringIO()):
                entry.evaluate_last(new_stats,dict(development_starts=starts))
            result=entry.read(root/"comparison.json")
            self.assertEqual(result["count_per_version"],32)
            self.assertFalse(any(result["total_change"].values()))
            self.assertNotEqual(result["stats_sha256"]["09"],result["stats_sha256"]["11"])
            self.assertEqual(entry.read(entry.DONE)["report_sha256"],dataset.file_hash(root/"comparison.json"))

    def test_pairing(self):
        from copy import deepcopy
        fields = ("target_contact","target_pinched","strict_grasp","strict_placement",
                  "wrong_contact","wrong_grasp","damage","warning")
        scores=[dict(name=name,count=4,**dict.fromkeys(fields,0)) for name in dataset.ENGLISH]
        old=dict(complete=True,scores=scores,source={})
        pair={"09":old,"11":deepcopy(old)}
        starts={"09":list(range(32)),"11":list(range(32))}
        pair["11"]["scores"][0]["strict_grasp"]=1
        result=entry.paired_summary(pair,starts)
        self.assertEqual(result["total_change"]["strict_grasp"],1)
        starts["09"][0]=33
        with self.assertRaises(ValueError):
            entry.paired_summary(pair,starts)


if __name__ == "__main__":
    unittest.main()
