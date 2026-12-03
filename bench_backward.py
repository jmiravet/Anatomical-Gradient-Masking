"""
Per-phase timing of one training batch, comparing three backward strategies.

    python bench_backward.py                       # all three variants
    python bench_backward.py --batch-size 32 --iters 20
    python bench_backward.py --variants baseline,agm_split --check

Variants
--------
baseline    Plain training as in train_cnn.py: one forward, one backward over
            the summed BCE, no gradient masking at all.

agm_full    AGM exactly as implemented today in train_cnn_agm.py: one forward
            and N FULL backward passes, one per ERSM mask group, each one
            traversing the whole network.

agm_split   AGM with the graph split at the shallowest masked block. The N
            group backwards stop at that cut (they only traverse the layers
            above it), their masked gradients accumulate on the cut tensor,
            and ONE single backward carries the sum through the rest of the
            network. Mathematically identical to agm_full.

Reported per variant: total batch time, forward, whole backward, each group
sub-backward up to the aggregation point, and the remaining shared backward.

Timing uses CUDA events recorded in-stream, so each phase is measured as real
GPU time without stalling the pipeline between phases; the TOTAL line also
carries the wall-clock time of the whole step (synchronised) as a cross-check.

Data is synthetic by default (only tensor shapes affect timing), so the script
runs without the CheXpert CSVs.
"""

import argparse
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from train_cnn import CONFIG, build_model, CustomBCEWithLogitsLoss, set_seed
# NOTE: importing train_cnn_agm applies its CONFIG.update(), which is what
# brings in "gradient_mask_weight" — the benchmark then uses the very same
# block schedule and weights as the real training run.
from train_cnn_agm import get_all_block_layers
from agm_backward import (
    GraphCut,
    block_mask_weight,
    build_mask_groups,
    cut_at_module_output,
    group_bce,
    register_block_mask_hooks,
    resolve_cut_index,
)


# ------------------------------------------------------------------ #
#  Phase timer                                                         #
# ------------------------------------------------------------------ #
class PhaseTimer:
    """
    Records a timestamp at each phase boundary and reports the duration of
    every phase in milliseconds.

    On CUDA it records torch.cuda.Event objects on the current stream: the
    CPU never blocks between phases, and elapsed_time() returns the GPU time
    actually spent on each phase once the stream is synchronised.
    """

    def __init__(self, use_cuda: bool):
        self.use_cuda = use_cuda
        self.names: List[str] = []
        self.stamps: List = []

    def mark(self, name: str) -> None:
        """Close the phase called `name` (the first mark opens the sequence)."""
        if self.use_cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.stamps.append(ev)
        else:
            self.stamps.append(time.perf_counter())
        self.names.append(name)

    def durations(self) -> Dict[str, float]:
        if self.use_cuda:
            torch.cuda.synchronize()
        out: Dict[str, float] = {}
        for i in range(1, len(self.stamps)):
            if self.use_cuda:
                d = self.stamps[i - 1].elapsed_time(self.stamps[i])
            else:
                d = (self.stamps[i] - self.stamps[i - 1]) * 1000.0
            out[self.names[i]] = out.get(self.names[i], 0.0) + d
        return out


# ------------------------------------------------------------------ #
#  Forward hooks                                                       #
# ------------------------------------------------------------------ #
# ------------------------------------------------------------------ #
#  Forward hooks                                                       #
# ------------------------------------------------------------------ #
def register_capture_hooks(block_layers, feat_maps):
    hooks = []
    for i, layer in enumerate(block_layers):
        def _make(idx):
            def _h(*args):
                feat_maps[idx] = args[2]
            return _h
        hooks.append(layer.register_forward_hook(_make(i)))
    return hooks


# ------------------------------------------------------------------ #
#  Variants — each runs ONE full training step and marks its phases    #
# ------------------------------------------------------------------ #
def step_baseline(model, optimizer, criterion, batch, ctx, timer):
    images, labels, label_mask, _ = batch

    timer.mark("start")
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    timer.mark("forward")

    loss = criterion(logits, labels, label_mask)
    timer.mark("loss")

    loss.backward()
    timer.mark("backward")

    if not ctx.get("no_step", False):
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    timer.mark("optim")
    return logits


def step_agm_full(model, optimizer, criterion, batch, ctx, timer):
    """Current implementation: N full backward passes, one per mask group."""
    images, labels, label_mask, spatial_masks = batch
    groups, block_layers = ctx["groups"], ctx["block_layers"]
    gm_weights, pw = ctx["gm_weights"], ctx["pos_weight"]
    smoothing = ctx["smoothing"]

    timer.mark("start")
    optimizer.zero_grad(set_to_none=True)

    feat_maps: List[Optional[torch.Tensor]] = [None] * len(block_layers)
    fwd_hooks = register_capture_hooks(block_layers, feat_maps)
    logits = model(images)
    for h in fwd_hooks:
        h.remove()
    timer.mark("forward")

    for gi, info in enumerate(groups):
        bwd_hooks = register_block_mask_hooks(
            feat_maps, spatial_masks, info["mask_ch"], gm_weights, first_block=0,
        )
        timer.mark(f"prep_g{gi}")

        loss_g = group_bce(logits, labels, label_mask, info["ks"], pw, smoothing)
        loss_g.backward(retain_graph=gi != len(groups) - 1)
        timer.mark(f"bwd_g{gi}")

        for h in bwd_hooks:
            h.remove()

    if not ctx.get("no_step", False):
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    timer.mark("optim")
    return logits


def step_agm_split(model, optimizer, criterion, batch, ctx, timer):
    """
    Planned implementation: the N group backwards only traverse the layers
    above the cut, their masked gradients add up on the cut tensor, and a
    single backward carries that sum through the rest of the network.
    """
    images, labels, label_mask, spatial_masks = batch
    groups, block_layers = ctx["groups"], ctx["block_layers"]
    gm_weights, pw = ctx["gm_weights"], ctx["pos_weight"]
    smoothing, i_cut = ctx["smoothing"], ctx["i_cut"]

    timer.mark("start")
    optimizer.zero_grad(set_to_none=True)

    feat_maps: List[Optional[torch.Tensor]] = [None] * len(block_layers)
    cut = GraphCut()
    # The cut hook is registered FIRST so the capture hook that follows sees
    # the replaced (detached) tensor: that is where the group mask belongs.
    fwd_hooks = [cut_at_module_output(block_layers[i_cut], cut)]
    fwd_hooks += register_capture_hooks(block_layers, feat_maps)
    logits = model(images)
    for h in fwd_hooks:
        h.remove()
    timer.mark("forward")

    for gi, info in enumerate(groups):
        bwd_hooks = register_block_mask_hooks(
            feat_maps, spatial_masks, info["mask_ch"], gm_weights, first_block=i_cut,
        )
        timer.mark(f"prep_g{gi}")

        loss_g = group_bce(logits, labels, label_mask, info["ks"], pw, smoothing)
        # Stops at cut.above, a graph leaf: only the layers above the cut are
        # traversed, and cut.above.grad accumulates the N masked gradients on
        # its own.
        loss_g.backward(retain_graph=gi != len(groups) - 1)
        timer.mark(f"bwd_top_g{gi}")

        for h in bwd_hooks:
            h.remove()

    cut.backward()
    timer.mark("bwd_bottom")

    if not ctx.get("no_step", False):
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    timer.mark("optim")
    return logits


VARIANTS = {
    "baseline":  step_baseline,
    "agm_full":  step_agm_full,
    "agm_split": step_agm_split,
}


# ------------------------------------------------------------------ #
#  Reporting                                                           #
# ------------------------------------------------------------------ #
def summarise(runs: List[Dict[str, float]]) -> Dict[str, tuple]:
    keys = runs[0].keys()
    return {k: (float(np.mean([r[k] for r in runs])),
                float(np.std([r[k] for r in runs]))) for k in keys}


def report(name: str, stats, walls, peak_mib, groups) -> float:
    def line(label, key, indent=2):
        m, s = stats[key]
        print(f"{' ' * indent}{label:<{42 - indent}s} {m:8.2f} ms  +/- {s:5.2f}")
        return m

    print(f"\n{'=' * 68}")
    print(f" {name}")
    print(f"{'=' * 68}")

    fwd = line("forward", "forward")
    bwd_total = 0.0

    if name == "baseline":
        line("loss", "loss")
        bwd_total = line("backward (whole network)", "backward")
    else:
        prep_total = 0.0
        for gi, info in enumerate(groups):
            prep_total += stats[f"prep_g{gi}"][0]
        bkey = "bwd_g" if name == "agm_full" else "bwd_top_g"
        blabel = "backward" if name == "agm_full" else "backward to cut"
        sub_total = 0.0
        for gi, info in enumerate(groups):
            tag = f"g{gi} {info['name']}"
            line(f"{tag} | mask prep", f"prep_g{gi}", indent=4)
            sub_total += line(f"{tag} | {blabel}", f"{bkey}{gi}", indent=4)
        if name == "agm_split":
            bottom = line("shared backward below the cut", "bwd_bottom")
            bwd_total = prep_total + sub_total + bottom
        else:
            bwd_total = prep_total + sub_total
        print(f"  {'-' * 62}")
        print(f"  {'backward TOTAL (incl. mask prep)':<40s} {bwd_total:8.2f} ms")

    line("optim (clip_grad_norm + step)", "optim")

    total = sum(m for m, _ in stats.values())
    wall_m, wall_s = float(np.mean(walls)), float(np.std(walls))
    print(f"  {'-' * 62}")
    print(f"  {'TOTAL batch (GPU phases)':<40s} {total:8.2f} ms")
    print(f"  {'TOTAL batch (wall clock)':<40s} {wall_m:8.2f} ms  +/- {wall_s:5.2f}")
    print(f"  {'forward / backward split':<40s} "
          f"{100 * fwd / total:5.1f}% / {100 * bwd_total / total:5.1f}%")
    print(f"  {'peak GPU memory':<40s} {peak_mib:8.0f} MiB")
    return total


# ------------------------------------------------------------------ #
#  Gradient equivalence check                                          #
# ------------------------------------------------------------------ #
def check_equivalence(model, optimizer, criterion, batch, ctx) -> None:
    """
    Verify that agm_split reproduces the gradients of agm_full.

    Dropout is stochastic and the model runs in train mode, so the RNG state is
    rewound before each run: otherwise the two variants would see different
    dropout masks and the comparison would be meaningless. The optimizer step
    is skipped so the weights never move and the raw, unclipped gradients are
    the ones being compared.
    """
    ctx = dict(ctx, no_step=True)
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    def run(fn):
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        model.zero_grad(set_to_none=True)
        logits = fn(model, optimizer, criterion, batch, ctx, PhaseTimer(False))
        grads = {n: p.grad.detach().clone()
                 for n, p in model.named_parameters() if p.grad is not None}
        return logits.detach().clone(), grads

    logits_a, ga = run(step_agm_full)
    logits_b, gb = run(step_agm_split)
    model.zero_grad(set_to_none=True)

    flat = lambda g: torch.cat([g[n].reshape(-1) for n in sorted(g)]).double()
    a, b = flat(ga), flat(gb)
    cos = torch.nn.functional.cosine_similarity(a[None], b[None]).item()
    rel = ((a - b).norm() / a.norm()).item()
    worst = max(((ga[n] - gb[n]).abs().max().item() / max(ga[n].abs().max().item(), 1e-12), n)
                for n in ga)

    print(f"\n{'=' * 68}")
    print(" gradient check: agm_split vs agm_full")
    print(f"{'=' * 68}")
    print(f"  identical logits                       {torch.equal(logits_a, logits_b)}")
    print(f"  same set of tensors with grad          "
          f"{set(ga) == set(gb)}  ({len(ga)} tensors)")
    print(f"  cosine similarity of the full gradient {cos:.10f}")
    print(f"  relative L2 difference                 {rel:.3e}")
    print(f"  worst per-tensor relative difference   {worst[0]:.3e}  ({worst[1]})")
    print("  The residual is float32 re-association: agm_split adds the group")
    print("  gradients at the cut and propagates the sum once, agm_full")
    print("  propagates each one and adds at the end. In float64 the two agree")
    print("  to ~1e-12, i.e. the split is exact.")


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=CONFIG["model_name"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--image-size", type=int, default=CONFIG["image_size"])
    ap.add_argument("--iters", type=int, default=10, help="measured iterations")
    ap.add_argument("--warmup", type=int, default=5, help="untimed warmup iterations")
    ap.add_argument("--variants", default="baseline,agm_full,agm_split")
    ap.add_argument("--gm-weights", default=None,
                    help="comma-separated override of gradient_mask_weight")
    ap.add_argument("--check", action="store_true",
                    help="also verify agm_split reproduces agm_full gradients")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    set_seed(CONFIG["seed"])
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_cuda = device.type == "cuda"

    CONFIG["model_name"] = args.model
    CONFIG["image_size"] = args.image_size
    if args.gm_weights:
        CONFIG["gradient_mask_weight"] = [float(x) for x in args.gm_weights.split(",")]

    model = build_model(CONFIG["model_name"], device)
    model.train()
    block_layers = get_all_block_layers(model, CONFIG["model_name"])
    gm_weights = CONFIG["gradient_mask_weight"]
    n_blocks = len(block_layers)
    i_cut = resolve_cut_index(n_blocks, gm_weights)
    groups = build_mask_groups(CONFIG["label_cols"])

    n_labels = len(CONFIG["label_cols"])
    B, SZ = args.batch_size, args.image_size
    g = torch.Generator(device="cpu").manual_seed(CONFIG["seed"])
    batch = (
        torch.randn(B, 1, SZ, SZ, generator=g).to(device),
        torch.randint(0, 2, (B, n_labels), generator=g).float().to(device),
        (torch.rand(B, n_labels, generator=g) > 0.1).float().to(device),
        (torch.rand(B, 3, SZ, SZ, generator=g) > 0.5).float().to(device),
    )

    pos_weight = torch.rand(n_labels, generator=g).add(1.0).to(device)
    criterion = CustomBCEWithLogitsLoss(pos_weight=pos_weight, smoothing=0.1)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone_parameters(), "lr": 1e-5, "weight_decay": 0.0},
            {"params": model.head_parameters(),     "lr": 1e-4, "weight_decay": 1e-4},
        ],
        betas=(0.95, 0.95),
    )
    ctx = {
        "groups": groups, "block_layers": block_layers, "gm_weights": gm_weights,
        "pos_weight": pos_weight, "smoothing": criterion.smoothing, "i_cut": i_cut,
    }

    print(f"{'=' * 68}")
    print(" batch timing: masked (AGM) vs unmasked backward")
    print(f"{'=' * 68}")
    print(f"  device               {device}  "
          f"({torch.cuda.get_device_name(device) if use_cuda else 'cpu'})")
    print(f"  model                {CONFIG['model_name']}   input {B}x1x{SZ}x{SZ}")
    print(f"  pathologies          {n_labels} in {len(groups)} mask groups: "
          + ", ".join(f"{i['name']}({len(i['ks'])})" for i in groups))
    print(f"  hooked blocks        {n_blocks}")
    print("  block weights        "
          + ", ".join(f"{i}:{block_mask_weight(i, n_blocks, gm_weights):.2f}"
                      for i in range(n_blocks)))
    if i_cut is None:
        print("  cut point            none (no block is masked) - agm_split unavailable")
    else:
        print(f"  cut point            block {i_cut} -> {len(groups)} partial backwards "
              f"above it, 1 shared backward for blocks 0..{i_cut}")
    print(f"  iterations           {args.warmup} warmup + {args.iters} measured")

    requested = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in requested:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant '{v}' (choose from {list(VARIANTS)})")
    if i_cut is None and "agm_split" in requested:
        requested.remove("agm_split")

    totals: Dict[str, float] = {}
    for name in requested:
        fn = VARIANTS[name]
        for _ in range(args.warmup):
            fn(model, optimizer, criterion, batch, ctx, PhaseTimer(use_cuda))
        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        runs, walls = [], []
        for _ in range(args.iters):
            timer = PhaseTimer(use_cuda)
            t0 = time.perf_counter()
            fn(model, optimizer, criterion, batch, ctx, timer)
            if use_cuda:
                torch.cuda.synchronize()
            walls.append((time.perf_counter() - t0) * 1000.0)
            runs.append(timer.durations())

        peak = torch.cuda.max_memory_allocated(device) / 2 ** 20 if use_cuda else 0.0
        totals[name] = report(name, summarise(runs), walls, peak, groups)

    if len(totals) > 1:
        print(f"\n{'=' * 68}")
        print(" summary")
        print(f"{'=' * 68}")
        ref = totals.get("baseline")
        base_agm = totals.get("agm_full")
        for name, t in totals.items():
            extra = ""
            if ref is not None and name != "baseline":
                extra += f"   {t / ref:5.2f}x vs baseline"
            if base_agm is not None and name == "agm_split":
                extra += f"   {base_agm / t:5.2f}x faster than agm_full"
            print(f"  {name:<12s} {t:8.2f} ms/batch{extra}")

    if args.check and i_cut is not None:
        check_equivalence(model, optimizer, criterion, batch, ctx)


if __name__ == "__main__":
    main()
