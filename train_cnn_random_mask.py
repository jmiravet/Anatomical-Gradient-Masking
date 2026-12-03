"""
1 GPU:
    srun -p P2 -w C03 --cpus-per-task=8 --gpus=1 --mem=256G \
         python train_cnn_random_mask.py

Whole node, all its GPUs (DDP; srun launches ONE task and torchrun forks the
ranks, one per visible GPU):
    srun -p P2 -w C03 --exclusive --ntasks=1 --gpus=<N> --cpus-per-task=<cores> --mem=0 \
         torchrun --standalone --nproc_per_node=gpu \
         train_cnn_random_mask.py --keep-prob match_ersm --num-workers <cores/N - 1>

batch_size is per rank (effective batch = batch_size x world_size) and the LR
is scaled by world_size accordingly, so run the ablation on the SAME number of
GPUs as the AGM run it is compared against. Prime the pos_weight cache with a
1-GPU run first, otherwise every rank recomputes it over the whole training set.

Ablation of the anatomical gradient masking (AGM) method of train_cnn_agm.py.

Everything is kept identical to the AGM run (same CSV, same augmentations, same
backbone, same LR schedule, same loss, same multi-scale gradient hooks, same
gradient_mask_weight schedule) EXCEPT the source of the mask:

    AGM          gradient is gated by the precomputed ERSM anatomical mask of
                 the pathology group (Cardiomegaly | Pleural Effusion | Lung),
                 loaded from the .npy files of the ROI dataset.

    this script  gradient is gated by a RANDOM binary mask of zeros and ones,
                 sampled fresh at every iteration and carrying no anatomical
                 information at all.

It is dropout-like, but it only exists in the backward pass: the forward pass is
untouched, so the logits (and therefore the loss value) are exactly those of a
plain CNN; only the gradient that flows upstream through each convolutional
block is spatially zeroed.

Because the same mask is shared by all pathologies, there are no mask groups and
a SINGLE backward pass suffices. The loss that is backwarded is the sum of the
per-pathology masked-mean BCE terms, which is exactly what AGM backwards in
total across its grouped passes:

    Sum_groups grad(Sum_{k in group} L_k) = grad(Sum_k L_k)

so the only difference against AGM is *which* mask multiplies the gradient.

Mask construction (config knobs, all under "random_mask_*"):
  - One binary mask per image in the batch (random_mask_per_sample=False shares
    a single mask across the whole batch).
  - Sampled on a coarse grid of random_mask_grid x random_mask_grid cells,
    Bernoulli(random_mask_keep_prob), then nearest-upsampled to the resolution
    of every hooked block. Nearest keeps the mask strictly binary and mimics
    AGM, where ONE spatial mask is resampled to all scales rather than an
    independent mask per scale. The default grid (10) matches the resolution of
    the deepest DenseNet-121 block at 320x320 input, i.e. the only scale that is
    active with gradient_mask_weight = [0, 0, 0, 0.9].
  - random_mask_keep_prob accepts a float, or the string "match_ersm" to read
    the cov_<group> columns of the ROI CSV and use the mean ERSM coverage
    (weighted by how many pathologies use each group), so the ablated model
    retains, in expectation, the same fraction of gradient as the AGM model.

Both the best-by-val-macro-ROC-AUC checkpoint and the end-of-training
checkpoint are written, in the same format as train_cnn.py, so gradcam.py
(load_cxr_model), finetune_vindr*.py and generate_paper_outputs.py can consume
them without changes.

Typical ablation sweep:
    python train_cnn_random_mask.py --keep-prob match_ersm
    python train_cnn_random_mask.py --keep-prob 0.5
    python train_cnn_random_mask.py --keep-prob 0.25 --grid 20
"""

import argparse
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

from train_cnn import (
    CONFIG,
    build_model,
    compute_pos_weight,
    compute_multilabel_metrics,
    CustomBCEWithLogitsLoss,
    set_seed,
    get_scheduler,
)
# train_cnn_agm mutates the shared CONFIG at import time; every key it touches
# is re-set in the CONFIG.update() below, so the AGM values never leak in here.
from train_cnn_agm import (
    get_all_block_layers,
    setup_distributed,
    cleanup_distributed,
    is_main,
)
from utils import PATHOLOGY_TO_MASK_GROUP


# ------------------------------------------------------------------ #
#  CONFIG                                                              #
# ------------------------------------------------------------------ #
CONFIG.update({
    # Same CSV as the AGM run so the sample set is identical; the mask columns
    # are simply never read. A plain CheXpert train.csv/valid.csv also works.
    "train_csv_path":        "/scratch/CheXpert-v1.0/rois_all/train.csv",
    "val_csv_path":          "/scratch/CheXpert-v1.0/rois_all/val.csv",
    "model_name":            "densenet",
    "run_name":              "densenet_random_mask_v4",
    "gradient_mask_weight":  [0.0, 0.0, 0.0, 1.0],
    "resume_path":           None,
    "pretrain_path":         None,
    "mixup":                 False,
    "dropout_rate":          0.3,

    # ---- ablation-specific ---------------------------------------- #
    "random_mask_keep_prob":  "match_ersm",    # float in (0, 1] or "match_ersm"
    "random_mask_grid":       10,     # cells per side of the sampled mask
    "random_mask_per_sample": False,   # one mask per image (False: one per batch)

    # pos_weight cache written by train_cnn_agm.py; reused when the CSV and the
    # label columns match, so the ablation starts from the very same weights.
    "pos_weight_cache": "models/pos_weight_cache_densenet_enhanced_fullbackward.pt",
})


# ------------------------------------------------------------------ #
#  Dataset (image + labels + label-certainty mask; no spatial masks)   #
# ------------------------------------------------------------------ #
class RandomMaskCheXpertDataset(Dataset):
    """
    Same three-stage pipeline as EnhancedCheXpertDataset, minus the ERSM masks:

      pre_transform  - PIL level, image only (RandomEqualize needs PIL/uint8)
      geo_transform  - geometric augmentation on the image tensor
      img_transform  - intensity augmentation + normalisation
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
        self.lmask_cols    = [f"__mask_{c}" for c in label_cols]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row   = self.df.iloc[idx]
        image = Image.open(row[self.image_col]).convert(self.pil_mode)

        labels     = torch.from_numpy(row[self.label_cols].values.astype(np.float32))
        label_mask = torch.from_numpy(row[self.lmask_cols].values.astype(np.float32))

        if self.pre_transform is not None:
            image = self.pre_transform(image)

        image_t = torch.from_numpy(
            np.array(image, dtype=np.float32)
        ).unsqueeze(0).div(255.0)                      # (1, H, W)

        image_t = self.geo_transform(image_t)
        if self.img_transform is not None:
            image_t = self.img_transform(image_t)

        return image_t, labels, label_mask


# ------------------------------------------------------------------ #
#  Data loaders                                                        #
# ------------------------------------------------------------------ #
def _prepare_df(csv_path: str, is_train: bool) -> Tuple[pd.DataFrame, str]:
    """Load a CSV (ROI-style or raw CheXpert) and build the label/mask columns."""
    label_cols = CONFIG["label_cols"]
    df = pd.read_csv(csv_path).copy()

    if "img_path" in df.columns:
        # CSV produced by roi_dataset_chexpert_all.py: absolute paths, already
        # filtered to frontal views. Rows are kept as-is so the sample set is
        # bit-for-bit the one seen by train_cnn_agm.py.
        image_col = "img_path"
    else:
        image_col = CONFIG["image_col"]
        df[image_col] = df[image_col].apply(lambda p: os.path.join(CONFIG["base_dir"], p))
        if "Frontal/Lateral" in df.columns:
            df = df[df["Frontal/Lateral"] == "Frontal"].copy()
        df = df.dropna(subset=label_cols, how="all").copy()

    missing = [c for c in label_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing label columns in {csv_path}: {missing}")

    if is_train:
        if "No Finding" in df.columns:
            df.loc[df["No Finding"] == 1.0, label_cols] = 0.0
        u_ones = set(CONFIG.get("u_ones_labels", []))
        for col in label_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[f"__mask_{col}"] = (
                (df[col] != -1) & df[col].notna()
            ).astype(np.float32)
            df[col] = df[col].replace(-1, 1 if col in u_ones else 0)
            df[col] = df[col].fillna(0).astype(np.float32)
    else:
        for col in label_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[f"__mask_{col}"] = 1.0
            df[col] = df[col].replace(-1, 0).fillna(0).astype(np.float32)

    return df.reset_index(drop=True), image_col


def build_loaders(
    rank: int = 0, world_size: int = 1
) -> Tuple[DataLoader, DataLoader, Optional[DistributedSampler]]:
    label_cols = CONFIG["label_cols"]

    train_df, train_img_col = _prepare_df(CONFIG["train_csv_path"], is_train=True)
    valid_df, valid_img_col = _prepare_df(CONFIG["val_csv_path"],   is_train=False)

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
    ])

    geo_val = transforms.Resize((sz, sz))
    img_val = transforms.Normalize(mean=[0.449], std=[0.226])

    train_ds = RandomMaskCheXpertDataset(
        train_df, label_cols, train_img_col,
        pre_transform=pre_train, geo_transform=geo_train,
        img_transform=img_train, color_mode="grayscale",
    )
    valid_ds = RandomMaskCheXpertDataset(
        valid_df, label_cols, valid_img_col,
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
#  Random backward-only mask                                           #
# ------------------------------------------------------------------ #
def resolve_keep_prob() -> float:
    """
    Turn CONFIG["random_mask_keep_prob"] into a float.

    "match_ersm" reads the cov_<group> columns of the ROI CSV and returns the
    mean binarised ERSM coverage, weighted by the number of pathologies that
    use each mask group, so that the expected fraction of gradient that survives
    the random mask equals the one that survives the anatomical mask in AGM.
    """
    kp = CONFIG["random_mask_keep_prob"]
    if not isinstance(kp, str):
        return float(kp)
    if kp != "match_ersm":
        raise ValueError(f"Unknown random_mask_keep_prob: {kp!r}")

    # One entry per pathology -> groups shared by several pathologies weigh more
    cov_cols = [
        f"cov_{PATHOLOGY_TO_MASK_GROUP[c].replace(' ', '_')}"
        for c in CONFIG["label_cols"]
    ]
    try:
        df = pd.read_csv(CONFIG["train_csv_path"], usecols=sorted(set(cov_cols)))
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"'match_ersm' unavailable ({e}) - falling back to keep_prob = 0.5")
        return 0.5

    value = float(np.mean([df[c].mean() for c in cov_cols]))
    return float(np.clip(value, 0.01, 1.0))


def sample_random_masks(
    batch_size: int,
    keep_prob:  float,
    device:     torch.device,
    generator:  Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Bernoulli(keep_prob) binary mask of shape (B or 1, 1, grid, grid).

    A per-sample all-zero mask would kill the whole gradient of that image, so
    one random cell is forced to 1 in that (very unlikely) case.
    """
    grid = int(CONFIG["random_mask_grid"])
    n    = batch_size if CONFIG["random_mask_per_sample"] else 1

    mask = (
        torch.rand((n, 1, grid, grid), device=device, generator=generator) < keep_prob
    ).float()

    flat = mask.view(n, -1)
    dead = torch.nonzero(flat.sum(dim=1) == 0.0, as_tuple=True)[0]
    if dead.numel() > 0:
        cells = torch.randint(
            0, grid * grid, (dead.numel(),), device=device, generator=generator
        )
        flat[dead, cells] = 1.0
    return mask


def register_gradient_mask_hooks(
    feat_maps:  List[Optional[torch.Tensor]],
    base_mask:  torch.Tensor,
    gm_weights: List[float],
) -> List:
    """
    Attach the backward-only mask to the output tensor of every hooked block.

    The gradient that leaves a block towards the earlier layers is scaled by
        (1 - w) + w * mask
    exactly as in train_cnn_agm.py; only the mask differs. The mask is
    nearest-resampled to each block resolution, which keeps it binary and
    applies the SAME random region at every spatial scale.

    Blocks whose weight is 0 are skipped: their hook would be the identity.
    Feature maps that do not require grad (frozen backbone) are skipped too.
    """
    hooks = []
    n_blocks = len(feat_maps)
    for i, fm in enumerate(feat_maps):
        if fm is None or not fm.requires_grad:
            continue
        w_idx = min(int(i * len(gm_weights) / n_blocks), len(gm_weights) - 1)
        block_weight = float(gm_weights[w_idx])
        if block_weight <= 0.0:
            continue
        mk = F.interpolate(base_mask, size=fm.shape[-2:], mode="nearest")
        hooks.append(
            fm.register_hook(lambda g, m=mk, w=block_weight: g * ((1.0 - w) + w * m))
        )
    return hooks


def sum_masked_bce(
    logits:     torch.Tensor,
    labels:     torch.Tensor,
    label_mask: torch.Tensor,
    pos_weight: Optional[torch.Tensor],
    smoothing:  float,
) -> torch.Tensor:
    """
    Sum over pathologies of the per-pathology masked-mean BCE.

    Identical to the quantity AGM backwards in total over its grouped passes,
    so gradient magnitudes stay comparable between the two runs.
    """
    total = None
    for k in range(labels.shape[1]):
        t_k = labels[:, k]
        if smoothing > 0.0:
            t_k = t_k * (1.0 - smoothing) + 0.5 * smoothing
        pw_k  = pos_weight[k : k + 1] if pos_weight is not None else None
        raw_k = F.binary_cross_entropy_with_logits(
            logits[:, k], t_k, pos_weight=pw_k, reduction="none"
        )
        lmask_k = label_mask[:, k]
        loss_k  = (raw_k * lmask_k).sum() / lmask_k.sum().clamp(min=1.0)
        total   = loss_k if total is None else total + loss_k
    return total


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
    all_lmasks: list = []

    with torch.no_grad():
        for images, labels, label_mask in tqdm(loader, desc="Validation", disable=not is_main()):
            images     = images.to(device, non_blocking=True)
            labels     = labels.to(device, non_blocking=True).float()
            label_mask = label_mask.to(device, non_blocking=True)

            logits = model(images)
            loss   = criterion(logits, labels, label_mask)

            total_loss += loss.item()
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
            all_lmasks.append(label_mask.cpu())

    avg_loss = total_loss / max(1, len(loader))
    metrics  = compute_multilabel_metrics(
        torch.cat(all_labels),
        torch.cat(all_logits),
        CONFIG["label_cols"],
        threshold=CONFIG["threshold"],
        masks=torch.cat(all_lmasks).numpy(),
    )
    return avg_loss, metrics


# ------------------------------------------------------------------ #
#  Training loop                                                       #
# ------------------------------------------------------------------ #
def train(
    model:        nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    criterion:    nn.Module,
    optimizer:    optim.Optimizer,
    scheduler,
    block_layers: List[nn.Module],
    epochs:       int,
    device:       torch.device,
    keep_prob:    float,
    train_sampler=None,
) -> None:
    gm_weights   = CONFIG["gradient_mask_weight"]
    smoothing    = getattr(criterion, "smoothing", 0.0)
    pos_weight   = getattr(criterion, "pos_weight", None)
    best_val_auc = -np.inf
    best_epoch   = -1
    start_epoch  = 1

    os.makedirs(CONFIG["models_dir"], exist_ok=True)
    best_path = os.path.join(CONFIG["models_dir"], f"best_{CONFIG['run_name']}.pt")
    last_path = os.path.join(CONFIG["models_dir"], f"last_{CONFIG['run_name']}.pt")

    _raw_model = model.module if isinstance(model, DDP) else model

    # Dedicated RNG for the masks: reproducible and independent of the RNG
    # consumed by dropout and by the data augmentation.
    rank      = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    mask_gen  = torch.Generator(device=device)
    mask_gen.manual_seed(int(CONFIG["seed"]) * 1000 + 7919 * (rank + 1))

    resume_path   = CONFIG.get("resume_path")
    pretrain_path = CONFIG.get("pretrain_path")
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        _raw_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch  = ckpt["epoch"] + 1
        best_val_auc = ckpt["best_val_auc"]
        if is_main():
            print(f"Resuming from epoch {start_epoch} | best AUC so far: {best_val_auc:.4f}")
    elif pretrain_path and os.path.exists(pretrain_path):
        ckpt = torch.load(pretrain_path, map_location=device, weights_only=False)
        _raw_model.load_state_dict(ckpt["model_state_dict"])
        if is_main():
            print(f"Warm-started from {pretrain_path} (weights only - optimizer/scheduler reset)")

    freeze_epochs = CONFIG.get("freeze_backbone_epochs", 0)
    if freeze_epochs > 0 and start_epoch <= freeze_epochs:
        for p in _raw_model.backbone.parameters():
            p.requires_grad = False

    n_blocks = len(block_layers)

    for epoch in range(start_epoch, epochs + 1):
        if is_main():
            print(f"\n{'=' * 60}")
            print(f"{CONFIG['run_name']} | Epoch {epoch}/{epochs}")
            print(f"{'=' * 60}")

        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        if epoch == freeze_epochs + 1:
            for p in _raw_model.backbone.parameters():
                p.requires_grad = True

        model.train()
        train_loss = 0.0
        mask_cov   = 0.0

        for images, labels, label_mask in tqdm(train_loader, desc="Training", disable=not is_main()):
            images     = images.to(device, non_blocking=True)
            labels     = labels.to(device, non_blocking=True).float()
            label_mask = label_mask.to(device, non_blocking=True)

            if CONFIG.get("mixup", False):
                lam  = np.random.beta(0.4, 0.4)
                perm = torch.randperm(images.size(0), device=device)
                images     = lam * images + (1 - lam) * images[perm]
                labels     = lam * labels + (1 - lam) * labels[perm]
                label_mask = label_mask * label_mask[perm]

            optimizer.zero_grad(set_to_none=True)

            # ---- forward, capturing every block output ---------------- #
            feat_maps: List[Optional[torch.Tensor]] = [None] * n_blocks
            fwd_hooks = []
            for i, layer in enumerate(block_layers):
                def _make_fwd(idx_: int):
                    def _h(*args) -> None:
                        feat_maps[idx_] = args[2]
                    return _h
                fwd_hooks.append(layer.register_forward_hook(_make_fwd(i)))

            logits = model(images)

            for h in fwd_hooks:
                h.remove()

            # ---- one random mask, shared by every pathology ----------- #
            base_mask = sample_random_masks(images.size(0), keep_prob, device, mask_gen)
            mask_cov += base_mask.mean().item()

            bwd_hooks = register_gradient_mask_hooks(feat_maps, base_mask, gm_weights)

            # ---- single backward pass -------------------------------- #
            loss = sum_masked_bce(logits, labels, label_mask, pos_weight, smoothing)
            loss.backward()

            for h in bwd_hooks:
                h.remove()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                train_loss += criterion(logits.detach(), labels, label_mask).item()

        n_batches   = max(1, len(train_loader))
        train_loss /= n_batches
        mask_cov   /= n_batches

        val_loss, val_metrics = evaluate(model, valid_loader, criterion, device)

        if is_main():
            print(f"Training loss:   {train_loss:.4f}")
            print(f"Validation loss: {val_loss:.4f}")
            print(f"Mean random-mask coverage: {mask_cov:.4f} (target {keep_prob:.4f})")
            print(
                "Validation - "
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
        if is_main():
            is_best = not np.isnan(current_auc) and current_auc > best_val_auc
            if is_best:
                best_val_auc = current_auc
                best_epoch   = epoch

            ckpt = {
                "model_state_dict":     _raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "model_name":           CONFIG["model_name"],
                "run_name":             CONFIG["run_name"],
                "label_cols":           CONFIG["label_cols"],
                "config":               CONFIG,
                "val_metrics":          val_metrics,
                "epoch":                epoch,
                "best_val_auc":         best_val_auc,
                "ablation":             "random_backward_mask",
                "random_mask_keep_prob": keep_prob,
                "random_mask_grid":      CONFIG["random_mask_grid"],
            }
            # Written every epoch, so it is also the end-of-training model.
            torch.save(ckpt, last_path)
            if is_best:
                torch.save(ckpt, best_path)
                print(f"Saved best model -> {best_path}")

    if is_main():
        print(f"\nBest validation ROC-AUC: {best_val_auc:.4f} at epoch {best_epoch}")
        print(f"Best model  -> {best_path}")
        print(f"Final model -> {last_path}")


# ------------------------------------------------------------------ #
#  pos_weight cache                                                    #
# ------------------------------------------------------------------ #
def _get_pos_weight(device: torch.device) -> torch.Tensor:
    """
    Return the pos_weight tensor, reusing the AGM cache when it was built from
    the same CSV and label columns (identical class balance, no recomputation).
    """
    own_cache = os.path.join(
        CONFIG["models_dir"], f"pos_weight_cache_{CONFIG['run_name']}.pt"
    )
    csv_path   = CONFIG["train_csv_path"]
    label_cols = CONFIG["label_cols"]

    for cache_path in [CONFIG.get("pos_weight_cache"), own_cache]:
        if not cache_path or not os.path.exists(cache_path):
            continue
        try:
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
            if cached.get("csv_path") == csv_path and cached.get("label_cols") == label_cols:
                print(f"pos_weight loaded from cache -> {cache_path}")
                return cached["pos_weight"].to(device)
            print(f"pos_weight cache mismatch in {cache_path} (CSV or label_cols changed).")
        except Exception as e:
            print(f"pos_weight cache unreadable ({e}).")

    print("Computing pos_weight (first run, this takes a while)...")
    _tmp_loader, _, _ = build_loaders(rank=0, world_size=1)
    pw = compute_pos_weight(_tmp_loader, device)
    del _tmp_loader

    os.makedirs(CONFIG["models_dir"], exist_ok=True)
    torch.save(
        {"pos_weight": pw.cpu(), "csv_path": csv_path, "label_cols": label_cols},
        own_cache,
    )
    print(f"pos_weight cached -> {own_cache}")
    return pw


# ------------------------------------------------------------------ #
#  CLI overrides                                                       #
# ------------------------------------------------------------------ #
def _apply_cli_overrides() -> None:
    ap = argparse.ArgumentParser(description="Random backward-mask ablation of AGM.")
    ap.add_argument("--keep-prob", default=None,
                    help="Fraction of ones in the random mask: float in (0, 1] or 'match_ersm'.")
    ap.add_argument("--grid", type=int, default=None,
                    help="Cells per side of the sampled binary mask (default 10).")
    ap.add_argument("--per-batch-mask", action="store_true",
                    help="Share one mask across the batch instead of one per image.")
    ap.add_argument("--model", default=None, help="densenet | resnet | 121 | 169 | 50 | 152")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None,
                    help="DataLoader workers PER RANK (cores_per_node / nproc_per_node - 1).")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="Batch size PER RANK; effective batch = batch_size x world_size.")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    args, _ = ap.parse_known_args()   # ignore extra args injected by torchrun

    if args.keep_prob is not None:
        CONFIG["random_mask_keep_prob"] = (
            args.keep_prob if args.keep_prob == "match_ersm" else float(args.keep_prob)
        )
    if args.grid is not None:
        CONFIG["random_mask_grid"] = args.grid
    if args.per_batch_mask:
        CONFIG["random_mask_per_sample"] = False
    if args.model is not None:
        CONFIG["model_name"] = args.model
    if args.epochs is not None:
        CONFIG["epochs"] = args.epochs
    if args.num_workers is not None:
        CONFIG["num_workers"] = args.num_workers
    if args.batch_size is not None:
        CONFIG["batch_size"] = args.batch_size
    if args.seed is not None:
        CONFIG["seed"] = args.seed

    if args.run_name is not None:
        CONFIG["run_name"] = args.run_name
    elif args.keep_prob is not None or args.grid is not None or args.seed is not None:
        # Keep sweep runs from overwriting each other's checkpoints.
        kp = CONFIG["random_mask_keep_prob"]
        kp_tag = "match" if isinstance(kp, str) else f"{int(round(float(kp) * 100)):02d}"
        CONFIG["run_name"] = (
            f"{CONFIG['run_name']}_p{kp_tag}_g{CONFIG['random_mask_grid']}"
            f"_s{CONFIG['seed']}"
        )


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #
def main() -> None:
    _apply_cli_overrides()

    # Fail early with a readable message instead of a cryptic CUDA init error
    # when the job was launched without a GPU request (srun --gpus/--gres).
    if "LOCAL_RANK" in os.environ and not torch.cuda.is_available():
        raise RuntimeError(
            "torchrun launched this run but no CUDA device is visible "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')!r}). "
            "Under SLURM, --exclusive alone does not grant GPUs: add --gpus=N "
            "(or --gres=gpu:N) to the srun command."
        )

    # pos_weight before dist.init_process_group, so no rank blocks another in a
    # collective while iterating the training set (same pattern as the AGM run).
    if "LOCAL_RANK" in os.environ:
        _pre_dev = torch.device(f"cuda:{os.environ['LOCAL_RANK']}")
        torch.cuda.set_device(_pre_dev)
    else:
        _pre_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pw = _get_pos_weight(_pre_dev)

    keep_prob = resolve_keep_prob()
    CONFIG["random_mask_keep_prob_effective"] = keep_prob

    rank, world_size, device = setup_distributed()
    set_seed(CONFIG["seed"] + rank)

    if is_main():
        print(f"\n{'=' * 60}")
        print("ABLATION: random binary backward mask (no anatomical prior)")
        print(f"  run_name        : {CONFIG['run_name']}")
        print(f"  model           : {CONFIG['model_name']}")
        print(f"  keep_prob       : {keep_prob:.4f} "
              f"(config: {CONFIG['random_mask_keep_prob']})")
        print(f"  mask grid       : {CONFIG['random_mask_grid']}"
              f" x {CONFIG['random_mask_grid']}")
        print(f"  mask per sample : {CONFIG['random_mask_per_sample']}")
        print(f"  block weights   : {CONFIG['gradient_mask_weight']}")
        print(f"  backward passes : 1 (one shared mask for all pathologies)")
        print(f"{'=' * 60}")

    train_loader, valid_loader, train_sampler = build_loaders(rank, world_size)

    model     = build_model(CONFIG["model_name"], device)
    raw_model = model   # reference before DDP wrapping for backbone/head access

    if world_size > 1:
        model = DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])], find_unused_parameters=True)

    block_layers = get_all_block_layers(raw_model, CONFIG["model_name"])

    # Linear LR scaling rule: effective batch = batch_size x world_size
    scaled_lr = CONFIG["learning_rate"] * world_size

    criterion = CustomBCEWithLogitsLoss(pos_weight=pw, smoothing=0.1)
    optimizer = optim.AdamW(
        [
            {"params": raw_model.backbone_parameters(), "lr": scaled_lr * 0.1, "weight_decay": 0.0},
            {"params": raw_model.head_parameters(),     "lr": scaled_lr,        "weight_decay": CONFIG["weight_decay"]},
        ],
        betas=(0.95, 0.95),
    )
    scheduler = get_scheduler(optimizer)

    if is_main():
        os.makedirs(CONFIG["models_dir"], exist_ok=True)
    if world_size > 1:
        dist.barrier()

    train(
        model, train_loader, valid_loader,
        criterion, optimizer, scheduler,
        block_layers,
        CONFIG["epochs"], device, keep_prob,
        train_sampler=train_sampler,
    )

    cleanup_distributed()


if __name__ == "__main__":
    main()
