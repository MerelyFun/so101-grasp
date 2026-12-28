"""Run the public LeRobot Pi05 base policy with the SO-101 waypoint interface."""

import json

import torch
from accelerate import cpu_offload, init_empty_weights
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, make_att_2d_masks
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from safetensors import safe_open
from safetensors.torch import load_file

from smolvla_data import DATASET_ROOT, IMAGE_KEY, IMAGE_SIZE, JOINTS, STAGE_SECONDS


def load_weights(checkpoint, config):
    weights = checkpoint / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"Pi05 weights are missing: {weights}")

    # Allocate from the checkpoint at the inference dtype. Initializing the
    # full float32 model first exceeds memory on the WSL laptop.
    device = config.device
    try:
        config.device = None
        with init_empty_weights(include_buffers=False):
            policy = PI05Policy(config)
    finally:
        config.device = device

    expected = policy.state_dict()
    with safe_open(weights, framework="pt", device="cpu") as reader:
        keys = reader.keys()
        # Use LeRobot's OpenPI key conversion without cloning the embedding
        # matrix. The same source tensor supplies the tied PaliGemma weights.
        source_indices = {key: torch.tensor(index) for index, key in enumerate(keys)}
        names = policy._convert_openpi_state_dict(source_indices)
        # Transformers 5 flattens the vision tower's inner SigLIP model.
        names = {
            name if name in expected else name.replace(".vision_tower.vision_model.", ".vision_tower."): index
            for name, index in names.items()
        }
        missing = expected.keys() - names.keys()
        unexpected = names.keys() - expected.keys()
        if missing or unexpected:
            raise ValueError(
                f"Pi05 checkpoint mismatch: {len(missing)} missing ({sorted(missing)[:4]}), "
                f"{len(unexpected)} unexpected ({sorted(unexpected)[:4]})"
            )
        converted = {}
        loaded = {}
        for name, source_index in names.items():
            source = keys[source_index.item()]
            key = (source, expected[name].dtype)
            if key not in converted:
                converted[key] = reader.get_tensor(source).to(dtype=key[1])
            loaded[name] = converted[key]
        policy.load_state_dict(loaded, strict=True, assign=True)

    print(f"Loaded all {len(keys)} Pi05 checkpoint tensors from {weights}", flush=True)
    return policy.eval().requires_grad_(False)


def place_pi05_on_cuda(policy, device, *, resident_tail=0, resident_vision=False, full_resident=False):
    core = policy.model
    backbone = core.paligemma_with_expert
    paligemma = backbone.paligemma
    language = paligemma.model.language_model
    if full_resident:
        # Run before installing offload hooks. Preserve LeRobot's mixed dtypes
        # and the shared embedding instead of casting the entire policy.
        policy.to(device=device)
        paligemma.lm_head.weight = language.embed_tokens.weight
        if (any(p.device != device for p in policy.parameters()) or
                any(b.device != device for b in policy.buffers()) or
                paligemma.lm_head.weight is not language.embed_tokens.weight):
            raise RuntimeError("Incomplete PI05 device placement")
        return
    if resident_vision:
        paligemma.model.vision_tower.to(device)
    else:
        cpu_offload(paligemma.model.vision_tower, execution_device=device)
    if resident_tail:
        assert 0 < resident_tail < len(language.layers)
        cpu_offload(language.layers[:-resident_tail], execution_device=device)
        language.layers[-resident_tail:].to(device)
    else:
        cpu_offload(language.layers, execution_device=device)
    for module in (
        language.embed_tokens, language.norm, language.rotary_emb, paligemma.model.multi_modal_projector,
        backbone.gemma_expert.model, core.action_in_proj, core.action_out_proj, core.time_mlp_in, core.time_mlp_out,
    ):
        module.to(device)
    # Pi05 also uses its first parameter to decide where to put input images.
    paligemma.lm_head.weight = language.embed_tokens.weight
    if next(policy.parameters()).device != device:
        raise RuntimeError(f"Could not place the Pi05 input parameters on {device}")


def load_pi05_adapter(policy, path, *, preserve_precision=False):
    updates = load_file(str(path))
    parameters = dict(policy.named_parameters())
    if not updates or any(
        name not in parameters or parameter.shape != parameters[name].shape
        for name, parameter in updates.items()
    ):
        raise ValueError(f"Incompatible Pi05 parameter checkpoint: {path}")
    if preserve_precision or pickup_sampling_settings(path) is not None:
        # Preserve the precision used to validate the refined pickup policy.
        updates = {name: value.to(parameters[name].device) for name, value in updates.items()}
        policy.load_state_dict(updates, strict=False, assign=True)
    else:
        policy.load_state_dict(updates, strict=False)
    print(f"Loaded {len(updates)} fine-tuned Pi05 tensors from {path}", flush=True)


def pickup_sampling_settings(adapter):
    if adapter is None:
        return None
    with safe_open(adapter, framework="pt", device="cpu") as reader:
        metadata = reader.metadata() or {}
    if "pickup_sampler_steps" not in metadata:
        return None
    return (
        int(metadata["pickup_sampler_steps"]),
        int(metadata["pickup_noise_seed"]),
        int(metadata.get("pickup_image_size", IMAGE_SIZE)),
    )


def pickup_noise(config, seed, device):
    generator = torch.Generator().manual_seed(seed)
    shape = (1, config.chunk_size, config.max_action_dim)
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(device)


def load_pi05(checkpoint, device, *, adapter=None, preserve_adapter_precision=False, image_size=None, stats_path=None):
    config = PI05Config.from_pretrained(
        checkpoint, local_files_only=True, cli_overrides=[f"--device={device.type}"]
    )
    if not isinstance(config, PI05Config):
        raise ValueError("Expected a LeRobot Pi05 checkpoint")
    config.device = str(device)
    config.dtype = torch.bfloat16
    sampling = pickup_sampling_settings(adapter)
    if image_size is None:
        image_size = IMAGE_SIZE if sampling is None else sampling[2]
    config.input_features = {
        IMAGE_KEY: PolicyFeature(FeatureType.VISUAL, (3, image_size, image_size)),
        OBS_STATE: PolicyFeature(FeatureType.STATE, (len(JOINTS),)),
    }
    config.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (len(JOINTS),))}
    config.chunk_size = config.n_action_steps = len(STAGE_SECONDS)
    tokenizer = checkpoint / "tokenizer"
    if not (tokenizer / "tokenizer.json").is_file():
        raise FileNotFoundError(f"Pi05 PaliGemma tokenizer is missing: {tokenizer / 'tokenizer.json'}")
    config.text_tokenizer_name = str(tokenizer)
    if stats_path is None:
        stats_path = DATASET_ROOT / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    preprocessor, postprocessor = make_pi05_pre_post_processors(config, stats)
    policy = load_weights(checkpoint, config)
    if adapter is not None:
        load_pi05_adapter(policy, adapter, preserve_precision=preserve_adapter_precision)

    if device.type == "cuda":
        cuda_device = torch.device("cuda", torch.cuda.current_device()) if device.index is None else device
        place_pi05_on_cuda(policy, cuda_device)

    return policy, preprocessor, postprocessor


def prefill_pi05(policy, batch):
    """Encode observations for repeated action denoising."""
    model = policy.model
    images, image_masks = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)
    prefix, padding, attention = model.embed_prefix(
        images, image_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK], states, state_masks
    )
    attention = model._prepare_attention_masks_4d(
        make_att_2d_masks(padding, attention), dtype=prefix.dtype if model.use_typed_attention_masks else None
    )
    backbone = model.paligemma_with_expert
    backbone.paligemma.model.language_model.config._attn_implementation = "eager"
    _, cache = backbone.forward(
        attention_mask=attention, position_ids=padding.cumsum(dim=1) - 1,
        inputs_embeds=[prefix, None], use_cache=True,
    )
    return padding, cache


def candidate_costs(policy, batch, noise, noise_levels):
    """Score candidates with the same flow-matching loss as the Pi05 action head."""
    model = policy.model
    # The image, state and text are the same for each candidate.
    first = {key: value[:1] for key, value in batch.items() if isinstance(value, torch.Tensor)}
    padding, cache = prefill_pi05(policy, first)
    actions = policy.prepare_action(batch)
    costs = []
    noise = noise[:1]
    for action in actions.split(1):
        losses = []
        for level in noise_levels:
            time = torch.full((1,), level, device=action.device)
            for sample in (noise, -noise):
                value = model.denoise_step(padding, cache, level * sample + (1 - level) * action, time)
                error = (value - (sample - action))[..., :len(JOINTS)]
                losses.append(error.square().mean())
        costs.append(torch.stack(losses).mean())
    return torch.stack(costs).cpu().numpy()

