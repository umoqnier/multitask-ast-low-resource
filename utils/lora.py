"""Lightweight LoRA adapters for Canary EncDecMultiTaskModel.

Wraps matching ``nn.Linear`` layers using forward hooks so original parameter
names and state_dict structure stay intact, checkpoints only store trainable
LoRA weights + buffers, and ``.save_to()`` exports a merged plain ``.nemo``
model.
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager

DEFAULT_TARGETS = [
    r"^encoder\.layers\.\d+\.self_attn\.linear_(q|k|v|out)$",
    r"^encoder\.layers\.\d+\.feed_forward[12]\.linear[12]$",
    r"^transf_decoder\._decoder\.layers\.\d+\.(first|second)_sub_layer\.(query_net|key_net|value_net|out_projection)$",
    r"^transf_decoder\._decoder\.layers\.\d+\.third_sub_layer\.dense_(in|out)$",
]

ATTN_TARGETS = [
    r"^encoder\.layers\.\d+\.self_attn\.linear_(q|k|v|out)$",
    r"^transf_decoder\._decoder\.layers\.\d+\.(first|second)_sub_layer\.(query_net|key_net|value_net|out_projection)$",
]

DECODER_TARGETS = [
    r"^transf_decoder\._decoder\.layers\.\d+\.(first|second)_sub_layer\.(query_net|key_net|value_net|out_projection)$",
    r"^transf_decoder\._decoder\.layers\.\d+\.third_sub_layer\.dense_(in|out)$",
]

ENCODER_TARGETS = [
    r"^encoder\.layers\.\d+\.self_attn\.linear_(q|k|v|out)$",
    r"^encoder\.layers\.\d+\.feed_forward[12]\.linear[12]$",
]

LORA_PRESETS: dict[str, dict] = {
    "attn-r8": {
        "r": 8,
        "alpha": 16.0,
        "dropout": 0.05,
        "targets": ATTN_TARGETS,
        "lr": 1e-3,
    },
    "attn-ffn-r16": {
        "r": 16,
        "alpha": 32.0,
        "dropout": 0.05,
        "targets": DEFAULT_TARGETS,
        "lr": 1e-3,
    },
    "attn-ffn-r32": {
        "r": 32,
        "alpha": 64.0,
        "dropout": 0.05,
        "targets": DEFAULT_TARGETS,
        "lr": 1e-3,
    },
    "decoder-r16": {
        "r": 16,
        "alpha": 32.0,
        "dropout": 0.05,
        "targets": DECODER_TARGETS,
        "lr": 2e-3,
    },
    "encoder-r16": {
        "r": 16,
        "alpha": 32.0,
        "dropout": 0.05,
        "targets": ENCODER_TARGETS,
        "lr": 1e-3,
    },
}

_CHILDREN = ("lora_A", "lora_B", "lora_dropout")
SLIM_KEY = "multitask_lora_slim"


def lora_layers(model):
    return [m for m in model.modules() if "lora_A" in m._modules]


def _wrap_linear(mod, r: int, alpha: float, rslora: bool, dropout: float) -> int:
    import torch

    w = mod.weight
    a = torch.nn.Linear(mod.in_features, r, bias=False, device=w.device, dtype=w.dtype)
    b = torch.nn.Linear(r, mod.out_features, bias=False, device=w.device, dtype=w.dtype)
    torch.nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
    torch.nn.init.zeros_(b.weight)
    mod.add_module("lora_A", a)
    mod.add_module("lora_B", b)
    mod.add_module(
        "lora_dropout",
        torch.nn.Dropout(dropout) if dropout > 0 else torch.nn.Identity(),
    )
    mod.lora_scaling = alpha / (math.sqrt(r) if rslora else r)

    def _hook(_mod, inputs, output):
        return (
            output
            + _mod.lora_B(_mod.lora_A(_mod.lora_dropout(inputs[0]))) * _mod.lora_scaling
        )

    mod.register_forward_hook(_hook)
    return a.weight.numel() + b.weight.numel()


def apply_lora(
    model,
    preset: str = "attn-ffn-r16",
    r: int | None = None,
    alpha: float | None = None,
    dropout: float | None = None,
    rslora: bool = False,
) -> dict:
    """Freeze base parameters and attach LoRA adapters to matching Linear layers."""
    import torch

    if lora_layers(model):
        raise RuntimeError("Model already has LoRA layers attached")
    if preset not in LORA_PRESETS:
        raise ValueError(
            f"Unknown LoRA preset {preset!r}; choose from {sorted(LORA_PRESETS)}"
        )

    cfg = dict(LORA_PRESETS[preset])
    eff_r = int(r if r is not None else cfg["r"])
    eff_alpha = float(
        alpha if alpha is not None else (2 * eff_r if r is not None else cfg["alpha"])
    )
    eff_dropout = float(dropout if dropout is not None else cfg["dropout"])
    if eff_r < 1:
        raise ValueError(f"lora r must be >= 1, got {eff_r}")

    targets = [re.compile(t) for t in cfg["targets"]]
    total = sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad_(False)

    layers: list[str] = []
    lora_params = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, torch.nn.Linear):
            continue
        if any(t.search(name) for t in targets):
            lora_params += _wrap_linear(mod, eff_r, eff_alpha, rslora, eff_dropout)
            layers.append(name)

    if not layers:
        raise ValueError(f"LoRA preset {preset!r} matched no nn.Linear layers")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "preset": preset,
        "r": eff_r,
        "alpha": eff_alpha,
        "dropout": eff_dropout,
        "suggested_lr": cfg["lr"],
        "layers": len(layers),
        "lora_params": lora_params,
        "trainable_params": trainable,
        "base_params": total,
        "trainable_pct": 100.0 * trainable / max(1, total),
        "scaling": eff_alpha / (math.sqrt(eff_r) if rslora else eff_r),
    }


@contextmanager
def merged(model):
    """Temporarily merge LoRA deltas into base weights and detach LoRA modules."""
    import torch

    saved = []
    try:
        with torch.no_grad():
            for mod in lora_layers(model):
                w = mod.weight
                backup = w.detach().to("cpu", copy=True)
                delta = (
                    mod.lora_B.weight.float() @ mod.lora_A.weight.float()
                ) * mod.lora_scaling
                w.add_(delta.to(w.dtype))
                kids = {k: mod._modules.pop(k) for k in _CHILDREN}
                saved.append((mod, backup, kids))
        yield model
    finally:
        with torch.no_grad():
            for mod, backup, kids in saved:
                mod.weight.copy_(backup.to(mod.weight.device))
                mod._modules.update(kids)


def patch_save_to(model) -> None:
    """Export merged plain Canary weights whenever model.save_to() is called."""
    original = model.save_to

    def save_to(save_path, *args, **kwargs):
        with merged(model):
            return original(save_path, *args, **kwargs)

    model.save_to = save_to


def _kept_keys(model) -> set[str]:
    keep = {
        n for n, p in model.named_parameters(remove_duplicate=False) if p.requires_grad
    }
    keep |= {n for n, _ in model.named_buffers(remove_duplicate=False)}
    return keep


def base_fingerprint(model) -> float:
    import torch

    with torch.no_grad():
        return float(
            sum(
                p.detach().double().sum()
                for p in model.parameters()
                if not p.requires_grad
            )
        )


def patch_checkpoints(model, lora_config: dict | None = None) -> None:
    """Keep only trainable LoRA weights + buffers in Lightning .ckpt files."""
    orig_save, orig_load = model.on_save_checkpoint, model.on_load_checkpoint

    def on_save_checkpoint(checkpoint):
        orig_save(checkpoint)
        sd = checkpoint.get("state_dict")
        if sd is None or not lora_layers(model):
            return
        keep = _kept_keys(model)
        slim = {k: v for k, v in sd.items() if k in keep}
        checkpoint["state_dict"] = slim
        checkpoint[SLIM_KEY] = {
            "fingerprint": base_fingerprint(model),
            "kept": len(slim),
            "dropped": len(sd) - len(slim),
            "lora_config": (
                {key: lora_config[key] for key in ("preset", "r", "alpha")}
                if lora_config
                else {}
            ),
        }

    def on_load_checkpoint(checkpoint):
        info = checkpoint.get(SLIM_KEY)
        if info:
            want, have = float(info["fingerprint"]), base_fingerprint(model)
            if not math.isclose(want, have, rel_tol=1e-9, abs_tol=1e-6):
                raise RuntimeError(
                    f"LoRA checkpoint base fingerprint mismatch ({want!r} vs {have!r}): "
                    "must resume with the same --init-from-pretrained model."
                )
            full = model.state_dict()
            unknown = set(checkpoint["state_dict"]) - set(full)
            if unknown:
                raise RuntimeError(
                    f"LoRA checkpoint contains keys missing from this model: {sorted(unknown)[:5]}"
                )
            checkpoint["state_dict"] = {**full, **checkpoint["state_dict"]}
        orig_load(checkpoint)

    model.on_save_checkpoint = on_save_checkpoint
    model.on_load_checkpoint = on_load_checkpoint
