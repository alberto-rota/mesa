"""
Minimal LoRA (Hu et al., 2021) for the frozen image backbone -- no ``peft``
dependency (it is not installed in this environment, and a ~30-line adapter is
enough for the two projections we touch).

A LoRA adapter replaces a frozen ``Linear`` ``y = W x + b`` with
``y = W x + b + (alpha / r) * B(A(x))`` where ``A: d_in -> r`` and ``B: r ->
d_out`` are the only trainable tensors and ``B`` is zero-initialised, so the
adapted layer starts exactly equal to the pretrained one and only departs from
it as training proceeds. ``W`` and ``b`` stay frozen.

We inject adapters into the attention ``q_proj``/``v_proj`` of the *top* N
transformer layers only. On a 326-390 patient cohort, adapting every layer
overfits and doubles the backward cost; adapting the top layers is the standard
low-data recipe and, because the lower layers stay frozen with no trainable
tensor beneath them, autograd stops the backward pass at the first adapted layer.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Wrap a frozen ``nn.Linear`` with a trainable low-rank update."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Linear(base.in_features, r, bias=False)
        self.lora_b = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * self.lora_b(self.lora_a(self.drop(x)))


def inject_lora(backbone: nn.Module, r: int = 8, alpha: int = 16, dropout: float = 0.0,
                targets=("q_proj", "v_proj"), top_layers: int = 6) -> int:
    """
    Replace the target projections in the top ``top_layers`` transformer layers
    with :class:`LoRALinear`, freezing everything else in the backbone.

    Returns the number of adapters injected. Layer index is parsed from module
    names of the form ``model.layer.<i>.attention.<proj>`` (HF DINOv3 layout).
    """
    for p in backbone.parameters():
        p.requires_grad_(False)

    # Discover the number of layers to know which indices are "top".
    layer_ids = set()
    for name, _ in backbone.named_modules():
        parts = name.split(".")
        if "layer" in parts:
            i = parts.index("layer")
            if i + 1 < len(parts) and parts[i + 1].isdigit():
                layer_ids.add(int(parts[i + 1]))
    if not layer_ids:
        raise RuntimeError("could not locate transformer layers for LoRA injection")
    n_layers = max(layer_ids) + 1
    keep = set(range(max(0, n_layers - top_layers), n_layers))

    injected = 0
    for name, module in list(backbone.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        if leaf not in targets:
            continue
        parts = name.split(".")
        i = parts.index("layer")
        layer_idx = int(parts[i + 1])
        if layer_idx not in keep:
            continue
        parent = backbone.get_submodule(".".join(parts[:-1]))
        setattr(parent, leaf, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
        injected += 1
    return injected


def lora_parameters(model: nn.Module):
    """Trainable (LoRA + anything else with requires_grad) parameters."""
    return [p for p in model.parameters() if p.requires_grad]
