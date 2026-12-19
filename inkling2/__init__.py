"""Inkling 2 (Thinking Machines), vendored so OptiQ can convert and serve it.

Not in released mlx-lm: support is ml-explore/mlx-lm#2086 (stacked on #2061),
so a stock install answers ``ValueError: Model type inkling2_loop not
supported``. The package is that PR's ``mlx_lm/models/inkling2`` at 0c4c9919,
unchanged except for imports: main moved the layer helpers into
``mlx_lm.layers``, and the four it added after 0.32.2 live in ``_compat``.

Inkling-2-Mini is a looped MoE: layers 6-17 run three times per token, each
pass with its own cache, so ``make_cache`` returns one entry per layer VISIT
(48), not per layer (24). Its routed experts ship in NVFP4 (20 layers) and
MXFP8 (4 layers) rather than bf16; ``checkpoint.sanitize`` loads them as MLX
``nvfp4`` / ``mxfp8`` quantized layers with the checkpoint's own global scale,
which needs ``mx.gather_qmm(global_scale=)`` (mlx >= 0.32.4).
"""

# Copyright © 2026 Apple Inc.

from .config import ModelArgs
from .layers import differentiable
from .model import Model

__all__ = [
    "Model",
    "differentiable",
    "ModelArgs",
]


def install():
    """Register this package as ``mlx_lm.models.inkling2`` and map the
    checkpoint's ``inkling2_loop`` model_type to it. Idempotent."""
    import sys

    import mlx_lm.utils as _utils

    pkg = sys.modules[__name__]
    sys.modules.setdefault("mlx_lm.models.inkling2", pkg)
    for sub in ("config", "model", "layers", "kernels", "checkpoint", "vision"):
        sys.modules.setdefault(f"mlx_lm.models.inkling2.{sub}",
                               sys.modules[f"{__name__}.{sub}"])
    _utils.MODEL_REMAPPING.setdefault("inkling2_loop", "inkling2")
    # The routed experts ship NVFP4/MXFP8; OptiQ keeps them bit for bit and
    # allocates bits only over the bf16 layers (see mlx_backend).
    Model.optiq_keep_prequantized_experts = True
