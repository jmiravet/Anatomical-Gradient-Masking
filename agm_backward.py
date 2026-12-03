"""
Split-graph backward pass for anatomical gradient masking (AGM).

AGM needs one backward per ERSM mask group, because every group gates the
gradient with a different spatial mask. Running N FULL backward passes is
wasteful: the passes only differ from the masking point upwards. Below the
shallowest masked tensor no hook depends on the group any more, and the
backward there is the same linear operator applied to whatever gradient
arrives from above:

    Sum_g  Bwd_below( M_g * u_g )  ==  Bwd_below( Sum_g  M_g * u_g )

Accumulation into p.grad is linear as well, so the N passes can stop at that
point, add up their masked gradients there, and let a SINGLE backward carry
the sum through the rest of the network. The result is exact, not an
approximation: in float64 it reproduces the N-full-passes gradients to ~1e-12.
In float32 the two differ by ~1e-3 in relative L2 (cosine similarity
> 0.999999), which is pure re-association noise — adding the group gradients
before propagating them instead of after — concentrated in the earliest
layers, where the gradient is a nearly cancelling sum of many contributions.

The graph is split in place by a hook that returns a DETACHED copy of the
tensor: every layer above the cut then consumes a graph leaf, so a backward
started at the loss stops there instead of walking into the layers below.
Two cut points are available, and which one is correct depends on whether a
residual connection bypasses the masked tensor:

  cut_at_module_output  CNN blocks. A dense/residual block output has a single
                        consumer (the next block), so cutting there really
                        does separate the two halves.

  cut_at_module_input   Transformer blocks. The masked tensor is norm1(x),
                        but the block also adds x straight to its own output
                        (x = x + attn(norm1(x))). That residual path would
                        keep both halves connected, so the cut goes at the
                        block INPUT instead — which leaves norm1(x), and the
                        mask on it, above the cut where it belongs.

bench_backward.py measures the speed-up and checks the gradients against the
N-full-passes implementation.
"""

import contextlib
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from utils import PATHOLOGY_TO_MASK_GROUP, MASK_GROUP_IDX


# ------------------------------------------------------------------ #
#  Mask groups                                                         #
# ------------------------------------------------------------------ #
def build_mask_groups(label_cols: Sequence[str]) -> List[dict]:
    """
    Group the pathology indices by the ERSM mask they share, in first-seen
    order: [{"name", "ks", "mask_ch"}, ...].

    Pathologies sharing a mask (Atelectasis, Lung Opacity, Consolidation and
    Pneumothorax all produce the same full-lung mask) get their BCE losses
    summed before a single backward, which is equivalent to one backward each:
        d(Sum_k L_k)/dfeat = Sum_k dL_k/dfeat
    """
    info: Dict[str, dict] = {}
    order: List[str] = []
    for k, col in enumerate(label_cols):
        group = PATHOLOGY_TO_MASK_GROUP[col]
        if group not in info:
            info[group] = {"name": group, "ks": [], "mask_ch": MASK_GROUP_IDX[group]}
            order.append(group)
        info[group]["ks"].append(k)
    return [info[g] for g in order]


# ------------------------------------------------------------------ #
#  Block mask-weight schedule                                          #
# ------------------------------------------------------------------ #
def block_mask_weight(i: int, n_blocks: int, gm_weights: Sequence[float]) -> float:
    """Mask weight of block `i`: gm_weights is spread evenly over the blocks."""
    w_idx = min(int(i * len(gm_weights) / n_blocks), len(gm_weights) - 1)
    return float(gm_weights[w_idx])


def resolve_cut_index(n_blocks: int, gm_weights: Sequence[float]) -> Optional[int]:
    """
    Index of the SHALLOWEST block with a non-zero mask weight — the point
    where the per-group backwards stop and their gradients are added together.

    Returns None when no block is masked at all, in which case there is
    nothing to share and the caller should fall back to full backward passes.
    """
    masked = [
        i for i in range(n_blocks)
        if block_mask_weight(i, n_blocks, gm_weights) > 0.0
    ]
    return min(masked) if masked else None


def describe_cut(n_blocks: int, gm_weights: Sequence[float], i_cut: Optional[int]) -> str:
    """One-line summary of the split, for the training log."""
    sched = ", ".join(
        f"{i}:{block_mask_weight(i, n_blocks, gm_weights):.2f}" for i in range(n_blocks)
    )
    if i_cut is None:
        return f"gradient mask weights [{sched}] — no block masked, full backward passes"
    return (
        f"gradient mask weights [{sched}] — graph cut at block {i_cut}: "
        f"grouped backwards above it, one shared backward for blocks 0..{i_cut}"
    )


# ------------------------------------------------------------------ #
#  The cut                                                             #
# ------------------------------------------------------------------ #
class GraphCut:
    """
    The two halves of a split autograd graph.

    `below` is the original tensor, still attached to the layers before the
    cut. `above` is the detached leaf every later layer consumes: the grouped
    backwards stop there and accumulate their masked gradients into
    `above.grad` on their own. backward() then pushes that sum through the
    layers below in a single pass.

    A fresh GraphCut is created per batch; it holds live tensors and must not
    outlive the step.
    """

    def __init__(self) -> None:
        self.below: Optional[torch.Tensor] = None
        self.above: Optional[torch.Tensor] = None

    def split(self, tensor: torch.Tensor) -> torch.Tensor:
        self.below = tensor
        self.above = tensor.detach().requires_grad_(tensor.requires_grad)
        return self.above

    @property
    def is_active(self) -> bool:
        """False when the layers below the cut are frozen (nothing to send there)."""
        return self.below is not None and self.below.requires_grad

    def backward(self, ctx=None) -> None:
        """
        Single backward through everything below the cut, carrying the sum of
        the grouped gradients. No-op when the lower half is frozen or when no
        group produced a gradient there.
        """
        if not self.is_active or self.above.grad is None:
            return
        with (contextlib.nullcontext() if ctx is None else ctx):
            self.below.backward(self.above.grad)


def cut_at_module_output(module: torch.nn.Module, cut: GraphCut):
    """
    Split the graph at this module's OUTPUT.

    A forward hook that returns a value replaces the module output for every
    downstream consumer, so the rest of the network runs on the detached leaf.
    Only valid where the output has a single consumer — true for DenseNet
    blocks/transitions and ResNet layers, whose skip connections stay inside
    the block.

    Register it BEFORE any hook that captures the same module's output: hooks
    fire in registration order and each one sees the value returned by the
    previous, so the capture then yields the leaf, which is where the mask for
    this block belongs.
    """
    def _hook(mod, inp, out):
        return cut.split(out)
    return module.register_forward_hook(_hook)


def cut_at_module_input(module: torch.nn.Module, cut: GraphCut):
    """
    Split the graph at this module's INPUT, via a forward pre-hook that
    replaces the incoming tensor. Use it when a residual connection inside the
    module bypasses the masked tensor, which would otherwise leave the two
    halves connected.
    """
    def _hook(mod, args):
        return (cut.split(args[0]),) + tuple(args[1:])
    return module.register_forward_pre_hook(_hook)


# ------------------------------------------------------------------ #
#  Spatial gating hooks (CNN)                                          #
# ------------------------------------------------------------------ #
def register_block_mask_hooks(
    feat_maps:     Sequence[Optional[torch.Tensor]],
    spatial_masks: torch.Tensor,
    mask_ch:       int,
    gm_weights:    Sequence[float],
    first_block:   int = 0,
) -> List:
    """
    Attach the backward-only anatomical gate to the output of every masked
    block, from `first_block` upwards. The gradient leaving a block towards
    the earlier layers is scaled by

        (1 - w) + w * mask_group_at_this_scale

    Blocks with weight 0 are skipped — their hook would multiply by exactly
    1.0 — and so are feature maps that do not require grad (frozen backbone).
    Every block below the cut has weight 0 by construction, so `first_block`
    only skips iterations that would do nothing anyway.
    """
    hooks = []
    n_blocks = len(feat_maps)
    for i in range(first_block, n_blocks):
        fm = feat_maps[i]
        if fm is None or not fm.requires_grad:
            continue
        w = block_mask_weight(i, n_blocks, gm_weights)
        if w <= 0.0:
            continue
        mk = F.interpolate(
            spatial_masks[:, mask_ch : mask_ch + 1],
            size=fm.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        hooks.append(
            fm.register_hook(lambda g, m=mk, w=w: g * ((1.0 - w) + w * m))
        )
    return hooks


# ------------------------------------------------------------------ #
#  Grouped loss                                                        #
# ------------------------------------------------------------------ #
def group_bce(
    logits:     torch.Tensor,
    labels:     torch.Tensor,
    label_mask: torch.Tensor,
    ks:         Sequence[int],
    pos_weight: Optional[torch.Tensor],
    smoothing:  float,
) -> torch.Tensor:
    """Sum over the group's pathologies of the per-pathology masked-mean BCE."""
    total = None
    for k in ks:
        t_k = labels[:, k]
        if smoothing > 0.0:
            t_k = t_k * (1.0 - smoothing) + 0.5 * smoothing
        pw_k = pos_weight[k : k + 1] if pos_weight is not None else None
        raw_k = F.binary_cross_entropy_with_logits(
            logits[:, k], t_k, pos_weight=pw_k, reduction="none"
        )
        lmask_k = label_mask[:, k]
        loss_k = (raw_k * lmask_k).sum() / lmask_k.sum().clamp(min=1.0)
        total = loss_k if total is None else total + loss_k
    return total
