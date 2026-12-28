"""VLA-JEPA action-expert fine-tuning on the audited, frozen snack-table cache.

Run through tools/jepa.sh, which selects the environment and holds both project
locks. Only train writes an experiment. No simulator, base model or robot needed.
"""
import argparse
import hashlib
from importlib.metadata import version
from inspect import unwrap
import json
import math
from pathlib import Path
from time import monotonic, time_ns

import torch
from safetensors.torch import load_file, save_file

if __package__:
    from . import jepa_config as jc
else:
    import jepa_config as jc


SEED = 125025
SIGMA = [.6, 1.3, 1.4, 1.2, .7, 1.1]
AXIS = [1.45, 1., 1.65, 1.15, .85, 1.15]
CHUNK = 7


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def prepare(cfg, device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.vla_jepa.action_head import VLAJEPAActionHead
    from lerobot.policies.vla_jepa.modeling_vla_jepa import VLAJEPAModel

    audit = jc.validate_inputs()
    data = load_file(jc.PACK, device="cpu")
    n = audit["windows"]
    for name, shape, dtype in (
        ("h", (n, 32, 2048), torch.bfloat16), ("key", (n, 3), torch.int64),
        ("state", (n, 1, 6), torch.float32), ("action", (n, CHUNK, 6), torch.float32),
    ):
        value = data[name]
        require(value.shape == shape and value.dtype == dtype and torch.isfinite(value).all(),
                f"冻结特征中的 {name} 维度、类型或数值异常。")
    require(data["action"].abs().max() <= 1, "动作超过缓存的归一化范围。")
    key = data["key"]
    counts = {name: len(key[key[:, 0] == i, 1].unique()) for i, name in enumerate(jc.TASKS)}
    require(counts == audit["counts"], "任务与示范索引不匹配。")
    for name in ("h", "action", "state"):
        data[name] = data[name].to(device)

    # The native loss only uses the policy config and action_model. Construct no
    # vision tower and never ask Hugging Face for weights or a tokenizer.
    class Expert(torch.nn.Module):
        loss = VLAJEPAModel._action_loss

        def __init__(self):
            super().__init__()
            self.config = PreTrainedConfig.from_pretrained(
                jc.BASE, local_files_only=True, cli_overrides=[f"--device={device}"])
            require(self.config.repeated_diffusion_steps == 1 and self.config.freeze_qwen
                    and not self.config.enable_world_model and self.config.num_inference_timesteps == 4
                    and self.config.chunk_size == CHUNK, "VLA-JEPA 配置与缓存不兼容。")
            self.action_model = VLAJEPAActionHead(self.config, cross_attention_dim=data["h"].shape[-1])
            self.action_model.load_state_dict(load_file(jc.PARENT), strict=True)

    net = Expert().to(device).eval()
    plan = jc.phases(cfg)
    recipe = dict(config=cfg, phases=plan, micro=list(jc.micro(cfg)), seed=SEED,
                  steps=sum(p["steps"] for p in plan), expert_params=sum(p.numel() for p in net.parameters()),
                  base=audit["source"], base_sha256=audit["base_sha256"], revision=audit["revision"],
                  parent=str(jc.PARENT), parent_sha256=audit["parent_sha256"],
                  index_sha256=audit["index_hash"], features_sha256=audit["cache_hash"],
                  config_sha256=digest(jc.BASE/"config.json"), trainer_sha256=digest(Path(__file__)),
                  versions={k: version(k) for k in ("torch", "lerobot", "diffusers", "safetensors", "transformers")},
                  counts=counts, instructions=jc.TASKS, windows=n, scale_rad=audit["scale_rad"],
                  control="absolute rad, clip [-1,1] then scale then actuator limits",
                  states="pre-action degrees and continuous opening percentage", hz=20, chunk=CHUNK,
                  qwen="frozen native BF16 cache", world_model=False, dropout_steps=320,
                  optimizer="AdamW reset per phase, cosine, betas .9 .95, eps 1e-8, TF32 matmul",
                  flow="LeRobot VLAJEPAModel._action_loss",
                  sampled_huber="4 differentiable sampler steps, beta .015, final action x2",
                  axis_weights=AXIS, refine_state_std=SIGMA, refine_noise="Gaussian times U[0,1.4)",
                  sampling="balanced with replacement, windows 0,3..8,12..14 doubled",
                  evaluation="Training-observation diagnostics only")
    print("VLA-JEPA · 47 条示范 · 939 个窗口 · 8 条英文指令 · IK02 第 640 步动作专家", flush=True)
    print("配置", json.dumps(cfg), "两阶段微批", recipe["micro"], flush=True)
    return net, data, recipe


def pools(key):
    t = key[:, 2]
    bonus = (t == 0) | ((t >= 3) & (t <= 8)) | ((t >= 12) & (t <= 14))
    result = []
    for i in range(len(jc.TASKS)):
        ok = key[:, 0] == i
        result.append(torch.cat([torch.where(ok)[0], torch.where(ok & bonus)[0]]))
    return result


def sample(groups, phase, rng):
    return torch.cat([p[torch.randint(len(p), (phase["per_task"],), generator=rng)] for p in groups])


def learning_rate(phase, j):
    warm, peak, end = phase["warmup"], phase["peak"], phase["end"]
    if j <= warm:
        return peak*j/warm
    return end + (peak-end)*.5*(1 + math.cos(math.pi*(j-warm)/(phase["steps"]-warm)))


def flow_loss(net, h, a, s):
    # LeRobot's float32 autocast context is a no-op on CPU. Match the
    # action head dtype there, retaining the audited BF16 input path on CUDA.
    return net.loss(h.float() if h.device.type == "cpu" else h, a, s, None)


def gradients(net, data, plan, index, ids):
    """One balanced effective batch, split only for memory. Never update weights here."""
    device = data["h"].device
    head = net.action_model
    net.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    if index:
        std = torch.tensor(SIGMA, device=device)
        weights = torch.tensor(AXIS, device=device).repeat(CHUNK, 1)
        weights[-1] *= 2
        predict = unwrap(type(head).predict_action)
    for i in ids.to(device).split(plan["micro"][index]):
        h, s, a = (data[name][i] for name in ("h", "state", "action"))
        if not index:
            loss = flow_loss(net, h, a, s)
        else:
            noisy = s + torch.randn_like(s)*std*torch.rand(len(i), 1, 1, device=device)*1.4
            out = predict(head, h.float(), noisy, noise=torch.randn_like(a))
            loss = (torch.nn.functional.smooth_l1_loss(out, a, reduction="none", beta=.015)*weights).mean()
        loss = loss * (len(i)/len(ids))
        loss.backward()
        total += loss.detach()
    require(torch.isfinite(total) and all(p.grad is not None for p in net.parameters()),
            "损失值异常或动作专家有参数缺少梯度。")
    grad = torch.nn.utils.clip_grad_norm_(net.parameters(), plan["config"]["grad_clip"], error_if_nonfinite=True)
    return total.item(), grad.item()


def probe(net, data, plan):
    head = net.action_model
    h, s, a = (data[name][:2].float() for name in ("h", "state", "action"))
    noise = torch.randn_like(a)
    test = unwrap(type(head).predict_action)(head, h, s, noise=noise)
    require(test.requires_grad and torch.equal(test, head.predict_action(h, s, noise=noise)),
            "四步去噪的训练与推理输出不一致。")
    del test
    rng = torch.Generator().manual_seed(SEED+1)
    for index, phase in enumerate(plan["phases"]):
        net.train(index == 0)
        ids = sample(pools(data["key"]), phase, rng)
        loss, grad = gradients(net, data, plan, index, ids)
        require(grad > 0, "梯度为零，请检查模型与数据。")
        print(f"阶段 {index+1} 梯度自检通过，损失 {loss:.6g}，梯度范数 {grad:.6g}。", flush=True)
    net.zero_grad(set_to_none=True)
    net.eval()


@torch.no_grad()
def fit(head, data, plan):
    """Errors on the same training windows, never a physical success score."""
    h, s, a, key = (data[name] for name in ("h", "state", "action", "key"))
    eps = torch.randn(a.shape, generator=torch.Generator().manual_seed(404)).to(a.device)
    pred = torch.cat([head.predict_action(h[i].float(), s[i], noise=eps[i])
                      for i in torch.arange(len(a), device=a.device).split(plan["micro"][0])])
    error = (pred.clamp(-1, 1)-a).abs().cpu()
    degrees = torch.rad2deg(error*torch.tensor(plan["scale_rad"]))
    pick = (key[:, 2] >= 3) & (key[:, 2] <= 8)
    groups = {name: degrees[(key[:, 0] == i) & pick].mean((0, 1)).tolist()
              for i, name in enumerate(jc.TASKS)}
    return dict(windows=len(a), mae=error.mean().item(), mae_deg=degrees.mean((0, 1)).tolist(),
                first_deg=degrees[key[:, 2] == 0].mean((0, 1)).tolist(),
                approach_deg=degrees[pick].mean((0, 1)).tolist(), by_task_approach_deg=groups)


def phase_end(folder, step, net, data, plan):
    """A request may have interrupted between saving a boundary and fitting it."""
    path = folder/f"expert-{step}.safetensors"
    report = folder/f"fit-{step}.json"
    state = net.action_model.state_dict()
    if path.exists():
        old = load_file(path)
        require(old.keys() == state.keys() and all(torch.equal(old[k], t.cpu()) for k, t in state.items()),
                "已有阶段权重与完整断点不同，拒绝覆盖。")
        del old
    else:
        tmp = path.with_suffix(".tmp")
        save_file(state, tmp)
        tmp.replace(path)
    sha = digest(path)
    if report.exists():
        metric = json.loads(report.read_bytes())
        require(metric["weights_sha256"] == sha and math.isfinite(metric["mae"]), "拟合记录与权重不一致。")
    else:
        metric = fit(net.action_model, data, plan)
        write_json(report, dict(metric, weights_sha256=sha))
    print(f"第 {step} 步训练集归一化动作 MAE {metric['mae']:.6f}，仅用于拟合诊断。", flush=True)
    return dict(step=step, file=path.name, sha256=sha, fit_sha256=digest(report))


def checkpoint(folder, step, net, opt, rng, records):
    tmp = folder/"expert-resume.tmp"
    torch.save(dict(step=step, expert=net.action_model.state_dict(), optimizer=opt.state_dict(),
                    torch_cpu=torch.get_rng_state(), sampler=rng.get_state(), records=records,
                    torch_cuda=torch.cuda.get_rng_state() if next(net.parameters()).is_cuda else None,
                    recipe_sha256=digest(folder/"recipe.json"), log_sha256=digest(folder/"training.jsonl")), tmp)
    tmp.replace(folder/"expert-resume.pt")


def checked_state(folder, plan, net, data):
    """Only the complete checkpoint determines the step. Never infer it from a log."""
    if not folder.exists():
        return None
    recipe = folder/"recipe.json"
    resume = folder/"expert-resume.pt"
    require(recipe.is_file() and resume.is_file(), "已有实验缺少配方或完整断点，已保护原目录。")
    old = json.loads(recipe.read_bytes())
    jc.check_recipe(old, plan["config"])
    require(old == {**plan, "config": old["config"]}, "原配方、微批、输入或代码版本变化，请恢复原训练环境。")
    state = torch.load(resume, weights_only=True, map_location="cpu")
    step = state["step"]
    require(type(step) is int and 1 <= step <= plan["steps"] and digest(recipe) == state["recipe_sha256"],
            "断点的步数或配方校验失败。")
    split = plan["phases"][0]["steps"]
    phase, j = (plan["phases"][1], step-split) if step > split else (plan["phases"][0], step)
    opt = state["optimizer"]
    group, = opt["param_groups"]
    require(len(group["params"]) == len(opt["state"]) == len(list(net.parameters()))
            and group["lr"] == learning_rate(phase, j)
            and group["weight_decay"] == plan["config"]["weight_decay"], "优化器或学习率调度进度不符。")
    for p, index in zip(net.parameters(), group["params"], strict=True):
        slot = opt["state"][index]
        require(slot["step"].item() == j and slot["exp_avg"].shape == slot["exp_avg_sq"].shape == p.shape,
                "优化器状态不完整或阶段步数异常。")
    if step > split:
        previous, = state["records"]
        require(previous["step"] == split and digest(folder/f"expert-{split}.safetensors") == previous["sha256"]
                and digest(folder/f"fit-{split}.json") == previous["fit_sha256"], "第一阶段的权重或拟合记录有变。")
    log = (folder/"training.jsonl").read_bytes().splitlines(keepends=True)
    require(len(log) >= step and hashlib.sha256(b"".join(log[:step])).hexdigest() == state["log_sha256"],
            "训练日志短于断点或内容与断点不符。")
    groups = pools(data["key"])
    rng = torch.Generator().manual_seed(SEED+1)
    for i, line in enumerate(log[:step], 1):
        row = json.loads(line)
        p = plan["phases"][int(i > split)]
        require(row["step"] == i and row["phase"] == p["name"] and math.isfinite(row["loss"])
                and row["ids"] == sample(groups, p, rng).tolist(), f"第 {i} 步采样或日志不符。")
    require(torch.equal(rng.get_state(), state["sampler"]) and state["torch_cpu"] is not None
            and (state["torch_cuda"] is not None or not group["fused"]), "随机数状态缺失或与采样序列不符。")
    state["extra"] = b"".join(log[step:])
    net.action_model.load_state_dict(state.pop("expert"), strict=True)
    print(f"已核对第 {step} 步完整断点、优化器和采样序列。", flush=True)
    return state


def train(folder, net, data, plan, state, control):
    cfg = plan["config"]
    step = state["step"] if state else 0
    records = state["records"] if state else []
    device = data["h"].device
    groups = pools(data["key"])
    rng = torch.Generator().manual_seed(SEED+1)
    torch.manual_seed(SEED)
    control.start(folder, step)
    log = folder/"training.jsonl"
    if state:
        torch.set_rng_state(state["torch_cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["torch_cuda"])
        rng.set_state(state["sampler"])
        if state["extra"]:
            # Preserve post-checkpoint work from an interrupted run for diagnosis.
            (folder/f"interrupted-{time_ns()}.jsonl").write_bytes(state["extra"])
            with log.open("r+b") as f:
                f.truncate(log.stat().st_size-len(state["extra"]))
    else:
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder/"recipe.json", plan)
    start = 0
    t0 = monotonic()
    with log.open("a", encoding="utf-8") as stream:
        for i, phase in enumerate(plan["phases"]):
            end = start + phase["steps"]
            if step < end:
                torch.set_float32_matmul_precision("high")
                opt = torch.optim.AdamW(net.parameters(), lr=phase["peak"], betas=(.9, .95),
                                        eps=1e-8, weight_decay=cfg["weight_decay"], fused=device.type == "cuda")
                if state:
                    if step > start:
                        opt.load_state_dict(state["optimizer"])
                    state.pop("optimizer")  # release CPU copies of the restored moments
                    state = None
                for j in range(step-start+1, phase["steps"]+1):
                    step = start+j
                    net.train(step <= plan["dropout_steps"])
                    ids = sample(groups, phase, rng)
                    lr = learning_rate(phase, j)
                    opt.param_groups[0]["lr"] = lr
                    loss, grad = gradients(net, data, plan, i, ids)
                    opt.step()
                    peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
                    row = dict(step=step, phase=phase["name"], ids=ids.tolist(), loss=loss, grad=grad, lr=lr,
                               peak_mib=round(peak/2**20), interval=cfg["interval"])
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    control.update(row)
                    if control.should_save(step) or step == end:
                        checkpoint(folder, step, net, opt, rng, records)
                        control.saved(step)
                del opt
            if step == end:
                torch.set_float32_matmul_precision("highest")
                net.eval()
                control.publish(phase="screen", hint=f"第 {step} 步已保存，正在检查训练集拟合误差", eta=None)
                records.append(phase_end(folder, step, net, data, plan))
                control.boundary()
            start = end
    write_json(folder/"finished.json", dict(complete=True, steps=step, weights=records,
               recipe_sha256=digest(folder/"recipe.json"), resume_sha256=digest(folder/"expert-resume.pt"),
               session_seconds=round(monotonic()-t0, 2)))
    control.publish(phase="done", hint="训练和拟合诊断已完成，尚未进行仿真评测。", eta=None)
    print("VLA-JEPA 训练已完成。权重、断点、训练集拟合记录保存在", folder, flush=True)


def run(action, cfg, control=None):
    require(action in ("check", "probe", "train"), "请选择 check、probe 或 train。")
    folder, _ = jc.paths(cfg)
    if action == "train":
        require(not (folder/"finished.json").exists(), "此实验已完成，拒绝重复训练。")
    device = torch.device("cpu" if action == "check" else "cuda")
    require(device.type == "cpu" or torch.cuda.is_available(), "GPU 自检与训练需要可用的 CUDA 设备。")
    net, data, plan = prepare(cfg, device)
    state = checked_state(folder, plan, net, data)
    if action == "check":
        with torch.no_grad():
            h, s, a = (data[name][:1].float() for name in ("h", "state", "action"))
            require(torch.isfinite(flow_loss(net, data["h"][:1], a, s)), "流匹配损失检查失败。")
            pred = net.action_model.predict_action(h, s, noise=torch.zeros_like(a))
            require(pred.shape == a.shape and torch.isfinite(pred).all(), "动作头前向检查失败。")
        print("CPU 数据检查通过，动作头输出 7 × 6，未更新参数。")
        return
    if control:
        control.boundary()
        control.publish(phase="probe", hint="正在核对 VLA-JEPA 两阶段首批梯度")
    probe(net, data, plan)
    if action == "train":
        train(folder, net, data, plan, state, control)
    else:
        print("GPU 两阶段自检通过，未更新参数。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "probe", "train"))
    action = parser.parse_args().action
    cfg = jc.from_env()
    control = jc.Controller(cfg) if action == "train" else None
    try:
        run(action, cfg, control)
    except jc.Paused:
        return
    except Exception as exc:
        if control:
            control.publish(phase="failed", hint=f"VLA-JEPA 训练中断。{exc}", eta=None)
        raise


if __name__ == "__main__":
    main()
