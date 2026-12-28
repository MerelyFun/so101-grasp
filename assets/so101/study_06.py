from study_04 import check, torch
from study_relative_check import native, relative_stats
TARGETS=(r"(.*\.language_model\.layers\.(12|13|14|15|16|17)\.self_attn\.(k|v)_proj|"
         r".*\.gemma_expert\..*\.self_attn\.(q|v)_proj|"
         r"model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))")

def dual_load(*,resident_vision=False,full_resident=False):
    from official_study import BASE, active
    from pi05_sort import load_weights,place_pi05_on_cuda
    cfg=native.configuration("cuda")
    cfg.pretrained_path=BASE
    cfg.chunk_size=cfg.n_action_steps=50
    cfg.optimizer_lr=2.5e-4
    cfg.scheduler_decay_lr=2.5e-5
    cfg.validate_features()
    base=load_weights(BASE,cfg)
    place_pi05_on_cuda(base,torch.device("cuda",torch.cuda.current_device()),resident_tail=6,
                       resident_vision=resident_vision, full_resident=full_resident)
    wrapped=base.wrap_with_peft(peft_cli_overrides=dict(method_type="LORA",r=16,lora_alpha=32,
                                                        target_modules=TARGETS))
    policy=wrapped.get_base_model()
    params=active(policy)
    check(len(params)==104 and all(p.is_cuda for p in params.values()),"Expected 52 GPU LoRA pairs")
    print("dual",len(params),sum(p.numel() for p in params.values()),flush=True)
    return cfg,policy
