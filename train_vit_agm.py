"""
srun -p P2 -w C03 --cpus-per-task=8 --gpus=1 --mem=256G python train_vit_agm.py

Self-contained training script: dataset, loaders, and evaluation are defined
here directly, mirroring train_cnn_agm.py but for a ViT backbone
(see train_vit.py — DeiT-Tiny/16 by default).

Two key features vs. the plain ViT baseline (train_vit.py), analogous to the
CNN anatomical-gradient-masking (AGM) variant:

1. Per-mask-group backward pass, split at the gated block's input.
   Instead of a single loss.backward(), N grouped backward calls are made —
   one per ERSM mask group (Cardiomegaly | Pleural Effusion | Lung).
   Pathologies that share a mask (Atelectasis, Lung Opacity, Consolidation,
   Pneumothorax all produce the same full-lung mask) have their BCE losses
   summed before the single backward, which is mathematically equivalent to
   separate backward passes:
       ∂(Σ L_k)/∂feat = Σ ∂L_k/∂feat
   Each ∂L_k/∂feat already flows through the classifier weights for neuron k
   before reaching the shared feature map, so the sum is always correct.

   Those N passes do NOT each traverse the whole network. The only
   group-dependent operation is the mask on blocks[idx].norm1's output, so
   everything below the gated block is one shared linear operator. The graph
   is cut at the INPUT of that block: the N passes stop there and add their
   gradients together on the cut tensor, and ONE backward carries the sum
   through the encoder blocks below and the patch embedding.

   The cut must be at the block INPUT, not at norm1's output, because a ViT
   block adds its input straight to its own output:
       x = x + drop_path(ls(attn(norm1(x))))
   Detaching norm1(x) would leave that residual path still connecting the two
   halves, and the split would not be a split at all. Cutting at the block
   input leaves norm1(x) — and the anatomical gate on it — above the cut,
   where it belongs, while the residual contribution reaches the cut tensor
   ungated, exactly as it does today.

   The split is exact, not an approximation; see agm_backward.py for the
   argument and bench_backward.py for the timings and the gradient check.
   With gated_block_index = -1 the shared pass covers all but the last block,
   so the saving grows with encoder depth.

2. Single-scale anatomical gradient masking on the ViT token sequence.
   Unlike the CNN version (one conv feature map per spatial scale), a ViT has
   no natural multi-scale hierarchy: every encoder block operates on the same
   (B, N, C) token sequence. So the mask is applied at a single point: a
   tensor.register_hook on the OUTPUT of blocks[-1].norm1 — the pre-attention
   LayerNorm at the input of the LAST transformer block.

   This is the same target layer the pytorch-grad-cam library (Gildenblat)
   uses for Grad-CAM on standard ViT/DeiT models — `target_layers =
   [model.blocks[-1].norm1]` with a reshape_transform that drops the CLS
   token and reshapes the rest to (H_p, W_p, C). We reuse that convention
   here for gradient masking instead of visualization.

   Why blocks[-1].norm1 and not blocks[-1]'s own output: build_model()
   (train_vit.py) uses timm's default global_pool="token" — the
   classification head reads only the CLS row (norm(x)[:, 0]) of the final
   block's OUTPUT. LayerNorm is per-token, so the gradient of the loss
   w.r.t. the *patch*-token rows of blocks[-1]'s own output is exactly zero
   — they are simply never read. Hooking there is a silent no-op: masking a
   zero gradient is still zero. Patch tokens only reach the loss THROUGH the
   self-attention computed INSIDE blocks[-1] (the CLS query attends to every
   input token of that block), so the first point upstream with a nonzero
   patch-token gradient is blocks[-1]'s attention input, i.e. norm1(x) where
   x is blocks[-2]'s output. Hooking the post-norm tensor rather than
   blocks[-2]'s raw output also sidesteps the large-norm "outlier token"
   activations known to appear in deep ViT residual streams (see e.g. the
   "Vision Transformers Need Registers" literature), which would otherwise
   dominate the raw, un-normalised gradient.
   During backward the gradient of the patch tokens (CLS token excluded) is
   multiplied by
       (1 − w) + w × mask_group_at_patch_grid_resolution
   before it continues upstream into the transformer.

   Mask reshaping: the spatial ERSM masks are stored at image resolution
   (CONFIG["image_size"] x CONFIG["image_size"], e.g. 224x224). The ViT
   turns the image into a grid of H_p x W_p patch tokens (14x14 for
   patch16 @ 224). Each group mask is therefore bilinearly downsampled from
   image resolution to (H_p, W_p), then flattened row-major — the same
   order timm's PatchEmbed flattens patches in — to align one mask value per
   patch token before broadcasting it over the embedding dimension.

Dataset: reads the CSV produced by roi_dataset_chexpert_all.py which stores
one spatial mask per ERSM group (3 masks per image, not 6).
"""

import contextlib
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torchvision.transforms import v2 as transforms
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from train_vit import (
    CONFIG,
    build_model,
    compute_pos_weight,
    compute_multilabel_metrics,
    CustomBCEWithLogitsLoss,
    set_seed,
    get_scheduler,
)
from agm_backward import (
    GraphCut,
    build_mask_groups,
    cut_at_module_input,
    group_bce,
)
from utils import MASK_GROUPS


# ------------------------------------------------------------------ #
#  CONFIG                                                              #
# ------------------------------------------------------------------ #
CONFIG.update({
    # CSV produced by roi_dataset_chexpert_all.py (3 mask groups per image)
    "train_csv_path":       "/scratch/CheXpert-v1.0/rois_all/train.csv",
    "val_csv_path":         "/scratch/CheXpert-v1.0/rois_all/val.csv",
    "model_name":           "deit_tiny",
    "run_name":             "deit_tiny_enhanced_fullbackward_v1",
    # Single scalar: only one hook location (see gated_block_index below and
    # get_gated_transformer_block), unlike the CNN version's per-scale list.
    "gradient_mask_weight":  0.9,
    # Which encoder block's pre-attention norm1 to hook, as an index into
    # model.backbone.blocks (negative = from the end, -1 = last block).
    # Trade-off, not a solved question: mean attention distance grows with
    # depth (Dosovitskiy et al. 2021), so late blocks mix information from
    # across the whole image and a patch token there no longer corresponds
    # tightly to its original image patch. But ViT keeps the token grid at
    # constant resolution throughout (no pooling) and has strong residual
    # connections that carry positional information forward largely intact
    # (Raghu et al. 2021, NeurIPS — "Do Vision Transformers See Like CNNs?"),
    # which is why -1 (pytorch-grad-cam's ViT/DeiT Grad-CAM target layer)
    # still yields spatially coherent maps in practice. Move this earlier
    # (e.g. towards the middle of the block list) to trade some semantic
    # depth for tighter spatial correspondence — worth comparing empirically
    # on validation AUC rather than assuming either extreme is better.
    "gated_block_index":     -1,
    # resume_path: full checkpoint resume (weights + optimizer + scheduler + epoch)
    "resume_path":          None, #"models/best_deit_tiny_enhanced_fullbackward.pt",
    # pretrain_path: warm-start from a plain ViT checkpoint (weights only, epoch resets to 1)
    "pretrain_path":        None, #"models/best_deit_tiny.pt"
    "mixup":                True,
    "dropout_rate":         0.3,
})


# ------------------------------------------------------------------ #
#  Distributed helpers                                                 #
# ------------------------------------------------------------------ #
def setup_distributed() -> Tuple[int, int, torch.device]:
    """Init DDP when launched with torchrun; no-op for single-GPU runs."""
    if "RANK" not in os.environ:
        return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Set OMP_NUM_THREADS before PyTorch initialises OpenMP.
    # LOCAL_WORLD_SIZE == --nproc_per_node; sched_getaffinity gives the CPUs
    # actually assigned by SLURM (more accurate than os.cpu_count() with cgroups).
    if "OMP_NUM_THREADS" not in os.environ:
        try:
            n_cpus = len(os.sched_getaffinity(0))
        except AttributeError:
            n_cpus = os.cpu_count() or 1
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
        os.environ["OMP_NUM_THREADS"] = str(max(1, n_cpus // local_world_size))
    dist.init_process_group(backend="nccl")
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return rank, world_size, torch.device(f"cuda:{local_rank}")


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main() -> bool:
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0


# ------------------------------------------------------------------ #
#  Dataset                                                             #
# ------------------------------------------------------------------ #
class EnhancedCheXpertDataset(Dataset):
    """
    Loads (image, labels, label_mask, spatial_masks) from the ROI mask CSV.

    spatial_masks shape: (3, H, W) — one channel per ERSM mask group
    (Cardiomegaly, Pleural Effusion, Lung), loaded from the CSV produced
    by roi_dataset_chexpert_all.py.

    Three-stage transform pipeline:
      pre_transform  – PIL-level, image only (RandomEqualize requires PIL/uint8)
      geo_transform  – applied jointly to the concatenated (image | masks) tensor
      img_transform  – image only, intensity augmentation + normalise
    """

    def __init__(
        self,
        df:            pd.DataFrame,
        label_cols:    List[str],
        image_col:     str,
        pre_transform,
        geo_transform,
        img_transform,
        color_mode:    str = "grayscale",
    ):
        self.df            = df.reset_index(drop=True)
        self.label_cols    = label_cols
        self.image_col     = image_col
        self.pre_transform = pre_transform
        self.geo_transform = geo_transform
        self.img_transform = img_transform
        self.pil_mode      = "L" if color_mode == "grayscale" else "RGB"
        # Per-pathology label-certainty masks (one per pathology label)
        self.lmask_cols    = [f"__mask_{c}" for c in label_cols]
        # Spatial ERSM masks: 3 groups, not 6 per-pathology columns
        self.mask_cols     = [f"mask_{g.replace(' ', '_')}" for g in MASK_GROUPS]

    def __len__(self) -> int:
        return len(self.df)

    def _load_masks(self, row, fallback_h: int, fallback_w: int) -> torch.Tensor:
        """Load 3 group spatial masks → (3, H_m, W_m) float32 in [0, 1]."""
        masks = []
        for mc in self.mask_cols:
            try:
                arr = np.load(row[mc]).astype(np.float32)
                m = torch.from_numpy(arr)
                if m.dim() != 2:
                    raise ValueError
            except Exception:
                m = torch.ones(fallback_h, fallback_w)
            masks.append(m)
        return torch.stack(masks, dim=0)   # (3, H_m, W_m)

    def __getitem__(self, idx: int):
        row   = self.df.iloc[idx]
        image = Image.open(row[self.image_col]).convert(self.pil_mode)

        labels     = torch.from_numpy(row[self.label_cols].values.astype(np.float32))
        label_mask = torch.from_numpy(row[self.lmask_cols].values.astype(np.float32))

        w_img, h_img  = image.size
        spatial_masks = self._load_masks(row, h_img, w_img)   # (3, H_m, W_m)

        if self.pre_transform is not None:
            image = self.pre_transform(image)

        image_t = torch.from_numpy(
            np.array(image, dtype=np.float32)
        ).unsqueeze(0).div(255.0)                              # (1, H, W)

        if spatial_masks.shape[1:] != torch.Size([h_img, w_img]):
            spatial_masks = F.interpolate(
                spatial_masks.unsqueeze(0),
                size=(h_img, w_img),
                mode="bilinear", align_corners=False,
            ).squeeze(0)

        # Joint geometric transform over (image || 3 masks)
        combined      = torch.cat([image_t, spatial_masks], dim=0)  # (4, H, W)
        combined      = self.geo_transform(combined)
        image_t       = combined[:1]               # (1, sz, sz)
        spatial_masks = combined[1:].clamp(0, 1)   # (3, sz, sz)

        if self.img_transform is not None:
            image_t = self.img_transform(image_t)

        return image_t, labels, label_mask, spatial_masks


# ------------------------------------------------------------------ #
#  Data loaders                                                        #
# ------------------------------------------------------------------ #
def build_enhanced_loaders(
    rank: int = 0, world_size: int = 1
) -> Tuple[DataLoader, DataLoader, Optional[DistributedSampler]]:
    label_cols = CONFIG["label_cols"]
    image_col  = "img_path"

    train_df = pd.read_csv(CONFIG["train_csv_path"]).copy()
    missing  = [c for c in label_cols if c not in train_df.columns]
    if missing:
        raise ValueError(f"Missing label columns in train CSV: {missing}")

    if "No Finding" in train_df.columns:
        no_find = train_df["No Finding"] == 1.0
        train_df.loc[no_find, label_cols] = 0.0

    U_ONES = set(CONFIG.get("u_ones_labels", []))
    for col in label_cols:
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
        train_df[f"__mask_{col}"] = (
            (train_df[col] != -1) & train_df[col].notna()
        ).astype(np.float32)
        train_df[col] = train_df[col].replace(-1, 1 if col in U_ONES else 0)
        train_df[col] = train_df[col].fillna(0).astype(np.float32)

    valid_df = pd.read_csv(CONFIG["val_csv_path"]).copy()
    missing  = [c for c in label_cols if c not in valid_df.columns]
    if missing:
        raise ValueError(f"Missing label columns in val CSV: {missing}")

    for col in label_cols:
        valid_df[col] = pd.to_numeric(valid_df[col], errors="coerce")
        valid_df[f"__mask_{col}"] = 1.0
        valid_df[col] = valid_df[col].replace(-1, 0).fillna(0).astype(np.float32)

    sz = CONFIG["image_size"]

    pre_train = transforms.RandomEqualize(p=0.1)

    geo_train = transforms.Compose([
        transforms.Resize((int(sz * 1.1), int(sz * 1.1))),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05), fill=0,
        ),
        transforms.CenterCrop(sz),
    ])

    img_train = transforms.Compose([
        transforms.RandomAutocontrast(p=0.3),
        transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
        transforms.GaussianNoise(mean=0.0, sigma=0.02, clip=True),
        transforms.Normalize(mean=[0.449], std=[0.226]),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0),
    ])

    geo_val = transforms.Resize((sz, sz))
    img_val = transforms.Normalize(mean=[0.449], std=[0.226])

    train_ds = EnhancedCheXpertDataset(
        train_df, label_cols, image_col,
        pre_transform=pre_train, geo_transform=geo_train,
        img_transform=img_train, color_mode="grayscale",
    )
    valid_ds = EnhancedCheXpertDataset(
        valid_df, label_cols, image_col,
        pre_transform=None, geo_transform=geo_val,
        img_transform=img_val, color_mode="grayscale",
    )

    pin = torch.cuda.is_available()
    if world_size > 1:
        train_sampler = DistributedSampler(
            train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True,
        )
        train_loader = DataLoader(
            train_ds, batch_size=CONFIG["batch_size"], sampler=train_sampler,
            num_workers=CONFIG["num_workers"], pin_memory=pin,
        )
    else:
        train_sampler = None
        train_loader = DataLoader(
            train_ds, batch_size=CONFIG["batch_size"], shuffle=True,
            num_workers=CONFIG["num_workers"], pin_memory=pin,
        )
    valid_loader = DataLoader(
        valid_ds, batch_size=CONFIG["batch_size"], shuffle=False,
        num_workers=CONFIG["num_workers"], pin_memory=pin,
    )
    return train_loader, valid_loader, train_sampler


# ------------------------------------------------------------------ #
#  Evaluation                                                          #
# ------------------------------------------------------------------ #
def evaluate(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    device:    torch.device,
) -> Tuple[float, Dict]:
    model.eval()
    total_loss = 0.0
    all_logits: list = []
    all_labels: list = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation", disable=not is_main()):
            images, labels, label_mask, _ = batch
            images     = images.to(device, non_blocking=True)
            labels     = labels.to(device, non_blocking=True).float()
            label_mask = label_mask.to(device, non_blocking=True)

            logits = model(images)
            loss   = criterion(logits, labels, label_mask)

            total_loss += loss.item()
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

    avg_loss = total_loss / max(1, len(loader))
    metrics  = compute_multilabel_metrics(
        torch.cat(all_labels),
        torch.cat(all_logits),
        CONFIG["label_cols"],
        threshold=CONFIG["threshold"],
    )
    return avg_loss, metrics


# ------------------------------------------------------------------ #
#  ViT token-grid helpers                                              #
# ------------------------------------------------------------------ #
def get_gated_transformer_block(model: nn.Module) -> nn.Module:
    """
    Returns the encoder block singled out by CONFIG["gated_block_index"]
    (default -1 = last block). Two things hang off it:

      * its .norm1 output is where the anatomical gate is applied,
      * its INPUT is where the autograd graph is cut so the grouped backwards
        can share everything below (see cut_at_module_input in agm_backward).

    Index -1 makes blocks[-1].norm1 the same target layer pytorch-grad-cam
    uses for ViT/DeiT Grad-CAM (`target_layers = [model.blocks[-1].norm1]`);
    see the CONFIG comment on gated_block_index for the
    spatial-fidelity-vs-depth trade-off involved in choosing a different one.

    Whichever block is chosen, the gate goes on norm1's output rather than on
    the block's own output: with timm's default global_pool="token", the
    classifier reads only the CLS row of the FINAL block's own output, so
    the patch-token gradient at blocks[-1]'s own output is always exactly
    zero (never read downstream) — hooking it directly would silently do
    nothing for idx=-1. norm1(x) is what that block's self-attention
    actually consumes, and the CLS query DOES attend to every row of it, so
    this is the deepest point with a nonzero patch-token gradient. Using the
    post-norm tensor also avoids the large-norm outlier activations known to
    appear in deep ViT residual streams.
    """
    idx = CONFIG.get("gated_block_index", -1)
    blocks = model.backbone.blocks
    try:
        target_block = blocks[idx]
    except IndexError:
        raise ValueError(
            f"gated_block_index={idx} out of range for {len(blocks)} blocks"
        )
    if not hasattr(target_block, "norm1"):
        raise ValueError(
            f"Block at index {idx} ({type(target_block).__name__}) has no "
            "'norm1' submodule; gradient masking needs a pre-attention norm "
            "to hook."
        )
    return target_block


def get_patch_grid(model: nn.Module) -> Tuple[int, int]:
    """(H_p, W_p) patch-token grid, e.g. (14, 14) for patch16 @ 224."""
    return model.backbone.patch_embed.grid_size


def get_num_prefix_tokens(model: nn.Module) -> int:
    """Number of non-patch tokens (CLS [+ distillation]) prepended to the
    patch sequence; these carry no fixed spatial location and are left
    ungated by the anatomical mask."""
    return getattr(model.backbone, "num_prefix_tokens", 1)


def mask_to_patch_grid(spatial_mask: torch.Tensor, grid_size: Tuple[int, int]) -> torch.Tensor:
    """
    (B, 1, H, W) image-resolution mask -> (B, N_patches, 1) gate aligned with
    the row-major token order timm's PatchEmbed flattens patches in.
    """
    gh, gw = grid_size
    mk = F.interpolate(spatial_mask, size=(gh, gw), mode="bilinear", align_corners=False)
    b = mk.shape[0]
    return mk.reshape(b, gh * gw, 1)


# ------------------------------------------------------------------ #
#  Training loop                                                       #
# ------------------------------------------------------------------ #
def train(
    model:         nn.Module,
    train_loader:  DataLoader,
    valid_loader:  DataLoader,
    criterion:     nn.Module,
    optimizer:     optim.Optimizer,
    scheduler,
    gated_block:   nn.Module,
    grid_size:     Tuple[int, int],
    num_prefix:    int,
    epochs:        int,
    device:        torch.device,
    train_sampler = None,   # DistributedSampler | None
) -> None:
    gm_weight    = CONFIG["gradient_mask_weight"]
    smoothing    = getattr(criterion, "smoothing", 0.0)
    best_val_auc = -np.inf
    best_epoch   = -1
    start_epoch  = 1
    best_path = os.path.join(CONFIG["models_dir"], f"best_{CONFIG['run_name']}.pt")

    # Keep a reference to the unwrapped model for state_dict / backbone access
    _raw_model = model.module if isinstance(model, DDP) else model

    _groups     = build_mask_groups(CONFIG["label_cols"])
    _num_groups = len(_groups)

    # The gate lives on norm1's output; the graph is cut one step earlier, at
    # the block's input, so the residual path around norm1 does not keep the
    # two halves of the graph connected.
    gated_norm = gated_block.norm1
    if is_main():
        idx   = CONFIG.get("gated_block_index", -1) % len(_raw_model.backbone.blocks)
        below = f"blocks 0..{idx - 1} and the patch embedding" if idx > 0 else "the patch embedding"
        print(
            f"gradient mask weight {gm_weight} on blocks[{idx}].norm1 — graph cut "
            f"at that block's input: grouped backwards above it, one shared "
            f"backward for {below}"
        )

    resume_path   = CONFIG.get("resume_path")
    pretrain_path = CONFIG.get("pretrain_path")
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        _raw_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch  = ckpt["epoch"] + 1
        best_val_auc = ckpt["best_val_auc"]
        if is_main():
            print(f"Resuming from epoch {start_epoch} | best AUC so far: {best_val_auc:.4f}")
    elif pretrain_path and os.path.exists(pretrain_path):
        ckpt = torch.load(pretrain_path, map_location=device)
        _raw_model.load_state_dict(ckpt["model_state_dict"])
        if is_main():
            print(f"Warm-started from {pretrain_path} (weights only — optimizer/scheduler reset)")

    freeze_epochs = CONFIG.get("freeze_backbone_epochs", 0)
    if freeze_epochs > 0 and start_epoch <= freeze_epochs:
        for p in _raw_model.backbone.parameters():
            p.requires_grad = False

    for epoch in range(start_epoch, epochs + 1):
        if is_main():
            print(f"\n{'=' * 60}")
            print(f"{CONFIG.get('run_name', CONFIG['model_name'])} | Epoch {epoch}/{epochs}")
            print(f"{'=' * 60}")

        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        if epoch == freeze_epochs + 1:
            for p in _raw_model.backbone.parameters():
                p.requires_grad = True

        model.train()
        train_loss = 0.0

        for batch in tqdm(train_loader, desc="Training", disable=not is_main()):
            images, labels, label_mask, spatial_masks = batch
            images        = images.to(device, non_blocking=True)
            labels        = labels.to(device, non_blocking=True).float()
            label_mask    = label_mask.to(device, non_blocking=True)
            spatial_masks = spatial_masks.to(device, non_blocking=True)

            if CONFIG.get("mixup", False):
                lam  = np.random.beta(0.4, 0.4)
                perm = torch.randperm(images.size(0), device=device)
                images        = lam * images        + (1 - lam) * images[perm]
                labels        = lam * labels        + (1 - lam) * labels[perm]
                label_mask    = label_mask * label_mask[perm]
                spatial_masks = torch.maximum(spatial_masks, spatial_masks[perm])

            optimizer.zero_grad(set_to_none=True)

            # The ENTIRE step — forward included — runs inside no_sync().
            # DDP arms its reducer in forward(), not in backward(): with the
            # forward outside the context the reducer stays live and fires on
            # the first backward, which wrapping only the backwards does not
            # prevent (PyTorch's own no_sync() docstring: "The forward pass
            # should be included inside the context manager, or else gradients
            # will still be synchronized").
            #
            # Leaving it armed is actively wrong here, on two counts. DDP's
            # forward-time search for unused parameters walks the graph from
            # the logits and stops at the cut, so it marks the whole lower half
            # of the network unused — even though the shared backward does
            # produce gradients there. And every autograd hook writes DDP's
            # local_used_map, which is only reset when the reducer finalises:
            # the hooks fired by the later backwards leave that map dirty, and
            # the NEXT step then fails with "Encountered gradient which is
            # undefined, but still allreduced by DDP reducer".
            #
            # With the whole step inside no_sync() the reducer is never armed;
            # gradients are averaged manually after the loop with a single flat
            # all_reduce. The one thing this gives up is DDP's per-forward
            # buffer broadcast, so each rank keeps its own BatchNorm running
            # stats — but that broadcast copies rank 0's stats to the others,
            # and rank 0 is the only rank that validates and saves, so the
            # checkpoint and the reported metrics are unchanged.
            step_ctx = model.no_sync() if isinstance(model, DDP) else contextlib.nullcontext()
            with step_ctx:
                tokens_holder: Dict[str, Optional[torch.Tensor]] = {"tokens": None}

                def _fwd_hook(module, inp, out):
                    tokens_holder["tokens"] = out

                cut   = GraphCut()
                h_cut = cut_at_module_input(gated_block, cut)
                h_fwd = gated_norm.register_forward_hook(_fwd_hook)
                logits = model(images)
                h_fwd.remove()
                h_cut.remove()

                tokens  = tokens_holder["tokens"]          # (B, N, C)
                can_gate = tokens is not None and tokens.requires_grad
                pw = getattr(criterion, "pos_weight", None)

                for gi, info in enumerate(_groups):
                    mask_ch = info["mask_ch"]
                    is_last = gi == _num_groups - 1

                    bwd_hooks = []
                    if can_gate:
                        mk_flat = mask_to_patch_grid(
                            spatial_masks[:, mask_ch : mask_ch + 1], grid_size,
                        )  # (B, N_patches, 1)

                        def _bwd_hook(grad, m=mk_flat, w=gm_weight, npre=num_prefix):
                            g = grad.clone()
                            g[:, npre:, :] = g[:, npre:, :] * ((1.0 - w) + w * m)
                            return g

                        bwd_hooks.append(tokens.register_hook(_bwd_hook))

                    group_loss = group_bce(
                        logits, labels, label_mask, info["ks"], pw, smoothing,
                    )

                    # Stops at the cut, a graph leaf: only the gated block and the
                    # head are traversed. retain_graph applies to that upper half
                    # only — the encoder blocks below are never visited here, so
                    # their buffers survive for the shared backward.
                    group_loss.backward(retain_graph=not is_last)

                    for h in bwd_hooks:
                        h.remove()

                # One backward for every block below the cut plus the patch
                # embedding, carrying the sum of the gradients each group left on
                # the cut tensor: the gated contribution that came through
                # norm1/attn, and the ungated one that came through the residual.
                cut.backward()

            # Manual gradient averaging across ranks (replaces DDP's automatic
            # all_reduce, which cannot handle multiple backward passes per batch).
            if isinstance(model, DDP):
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                if grads:
                    flat = torch.cat([g.reshape(-1) for g in grads])
                    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
                    offset = 0
                    for g in grads:
                        n = g.numel()
                        g.copy_(flat[offset : offset + n].reshape(g.shape))
                        offset += n

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                train_loss += criterion(logits.detach(), labels, label_mask).item()

        train_loss /= max(1, len(train_loader))
        val_loss, val_metrics = evaluate(model, valid_loader, criterion, device)

        if is_main():
            print(f"Training loss:   {train_loss:.4f}")
            print(f"Validation loss: {val_loss:.4f}")
            print(
                "Validation — "
                f"ROC-AUC: {val_metrics['macro_roc_auc']:.4f}, "
                f"PR-AUC: {val_metrics['macro_pr_auc']:.4f}, "
                f"micro ROC-AUC: {val_metrics['micro_roc_auc']:.4f}, "
                f"micro PR-AUC: {val_metrics['micro_pr_auc']:.4f}"
            )
            print("Validation per-label metrics:")
            for row in val_metrics["per_label"]:
                roc = row["roc_auc"]
                pr  = row["pr_auc"]
                print(
                    f"  {row['label']}: "
                    f"ROC-AUC={'nan' if np.isnan(roc) else f'{roc:.4f}'}, "
                    f"PR-AUC={'nan' if np.isnan(pr) else f'{pr:.4f}'}, "
                    f"pos={row['positives']}, neg={row['negatives']}"
                )

        scheduler.step()

        current_auc = val_metrics["macro_roc_auc"]
        if is_main() and not np.isnan(current_auc) and current_auc > best_val_auc:
            best_val_auc = current_auc
            best_epoch   = epoch
            torch.save(
                {
                    "model_state_dict":     _raw_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "model_name":           CONFIG["model_name"],
                    "label_cols":           CONFIG["label_cols"],
                    "config":               CONFIG,
                    "val_metrics":          val_metrics,
                    "epoch":                epoch,
                    "best_val_auc":         best_val_auc,
                },
                best_path,
            )
            print(f"Saved best model → {best_path}")

    if is_main():
        print(f"\nBest validation ROC-AUC: {best_val_auc:.4f} at epoch {best_epoch}")


# ------------------------------------------------------------------ #
#  pos_weight cache                                                    #
# ------------------------------------------------------------------ #
def _get_pos_weight(device: torch.device) -> torch.Tensor:
    """
    Return pos_weight tensor, computing it from the training set only on the
    first call.  Subsequent calls load the cached .pt file instantly.

    Cache is invalidated automatically when the training CSV path or the set
    of label columns changes (both are stored inside the file).
    """
    cache_path = os.path.join(
        CONFIG["models_dir"],
        "pos_weight_cache_vit_enhanced_fullbackward.pt",
    )
    csv_path   = CONFIG["train_csv_path"]
    label_cols = CONFIG["label_cols"]

    if os.path.exists(cache_path):
        try:
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            if cached.get("csv_path") == csv_path and cached.get("label_cols") == label_cols:
                print(f"pos_weight loaded from cache → {cache_path}")
                return cached["pos_weight"].to(device)
            print("pos_weight cache mismatch (CSV or label_cols changed) — recomputing.")
        except Exception as e:
            print(f"pos_weight cache unreadable ({e}) — recomputing.")

    print("Computing pos_weight (first run, this takes a while)…")
    _tmp_loader, _, _ = build_enhanced_loaders(rank=0, world_size=1)
    pw = compute_pos_weight(_tmp_loader, device)
    del _tmp_loader

    os.makedirs(CONFIG["models_dir"], exist_ok=True)
    torch.save({"pos_weight": pw.cpu(), "csv_path": csv_path, "label_cols": label_cols}, cache_path)
    print(f"pos_weight cached → {cache_path}")
    return pw


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #
def main() -> None:
    # Compute (or load cached) pos_weight BEFORE dist.init_process_group so no
    # rank blocks another in a collective while iterating the training set.
    # Each rank runs this independently; the result is identical across ranks.
    # We use LOCAL_RANK (set by torchrun) to pick the right GPU early.
    if "LOCAL_RANK" in os.environ:
        _pre_dev = torch.device(f"cuda:{os.environ['LOCAL_RANK']}")
        torch.cuda.set_device(_pre_dev)
    else:
        _pre_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pw = _get_pos_weight(_pre_dev)

    rank, world_size, device = setup_distributed()
    set_seed(CONFIG["seed"] + rank)

    train_loader, valid_loader, train_sampler = build_enhanced_loaders(rank, world_size)

    model     = build_model(CONFIG["model_name"], device)
    raw_model = model   # reference before DDP wrapping for backbone/head access

    if world_size > 1:
        # find_unused_parameters is off: the reducer is never armed (the whole
        # step runs inside no_sync()), so its per-forward graph search would
        # only cost time. Gradients are all-reduced manually in train().
        model = DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])],
                    find_unused_parameters=False)

    gated_block = get_gated_transformer_block(raw_model)
    grid_size   = get_patch_grid(raw_model)
    num_prefix  = get_num_prefix_tokens(raw_model)

    # Linear LR scaling rule: effective batch = batch_size × world_size
    # backbone keeps a 10× lower LR than the head (differential fine-tuning)
    scaled_lr = CONFIG["learning_rate"] * world_size

    criterion = CustomBCEWithLogitsLoss(pos_weight=pw, smoothing=0.1)
    optimizer = optim.AdamW(
        [
            {"params": raw_model.backbone_parameters(), "lr": scaled_lr * 0.1, "weight_decay": CONFIG["weight_decay"]},
            {"params": raw_model.head_parameters(),     "lr": scaled_lr,        "weight_decay": CONFIG["weight_decay"]},
        ],
        betas=(0.9, 0.999),
    )
    scheduler = get_scheduler(optimizer)

    if is_main():
        os.makedirs(CONFIG["models_dir"], exist_ok=True)
    if world_size > 1:
        dist.barrier()   # ensure models_dir exists before all ranks proceed

    train(
        model, train_loader, valid_loader,
        criterion, optimizer, scheduler,
        gated_block, grid_size, num_prefix,
        CONFIG["epochs"], device,
        train_sampler=train_sampler,
    )

    cleanup_distributed()


if __name__ == "__main__":
    main()
