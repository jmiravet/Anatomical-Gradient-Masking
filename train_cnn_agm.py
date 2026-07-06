"""
srun -p P2 -w C03 --cpus-per-task=8 --gpus=1 --mem=256G python train_cnn_enhanced_fullbackward.py

Self-contained training script: dataset, loaders, and evaluation are defined
here directly (no import from train_cnn_enhanced, which is deprecated).

Two key features vs. the plain CNN baseline:

1. Full per-pathology backward pass.
   Instead of a single loss.backward(), N grouped backward calls are made —
   one per ERSM mask group (Cardiomegaly | Pleural Effusion | Lung).
   Pathologies that share a mask (Atelectasis, Lung Opacity, Consolidation,
   Pneumothorax all produce the same full-lung mask) have their BCE losses
   summed before the single backward, which is mathematically equivalent to
   separate backward passes:
       ∂(Σ L_k)/∂feat = Σ ∂L_k/∂feat
   Each ∂L_k/∂feat already flows through the classifier weights for neuron k
   before reaching the shared feature map, so the sum is always correct.

2. Multi-scale anatomical gradient masking.
   A tensor.register_hook is placed on the output tensor of every convolutional
   block.  During backward the gradient is multiplied by
       (1 − w) + w × mask_group_at_this_scale
   before it continues upstream, suppressing out-of-region gradient information
   at every spatial scale, not only at the GradCAM target layer.

   Block schedule:
     DenseNet — denseblock1, transition1, denseblock2, transition2,
                denseblock3, transition3, denseblock4
     ResNet   — layer1, layer2, layer3, layer4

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

from train_cnn import (
    CONFIG,
    build_model,
    compute_pos_weight,
    compute_multilabel_metrics,
    CustomBCEWithLogitsLoss,
    set_seed,
    get_scheduler,
)
from utils import PATHOLOGY_TO_MASK_GROUP, MASK_GROUPS, MASK_GROUP_IDX


# ------------------------------------------------------------------ #
#  CONFIG                                                              #
# ------------------------------------------------------------------ #
CONFIG.update({
    # CSV produced by roi_dataset_chexpert_all.py (3 mask groups per image)
    "train_csv_path":       "/scratch/CheXpert-v1.0/rois_all/train.csv",
    "val_csv_path":         "/scratch/CheXpert-v1.0/rois_all/val.csv",
    "model_name":           "densenet",
    "run_name":             "densenet_enhanced_fullbackward_v4",
    "gradient_mask_weight":  [0.0, 0.0, 0.0, 0.9],
    # resume_path: full checkpoint resume (weights + optimizer + scheduler + epoch)
    "resume_path":          None, #"models/best_densenet_enhanced_fullbackward.pt",
    # pretrain_path: warm-start from a plain CNN checkpoint (weights only, epoch resets to 1)
    "pretrain_path":        None, #"models/best_densenet.pt"
    "mixup":                False,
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
#  Architecture-aware block list                                       #
# ------------------------------------------------------------------ #
def get_all_block_layers(model: nn.Module, model_name: str) -> List[nn.Module]:
    """
    Returns one nn.Module per spatial scale at which the gradient mask is applied.

    We choose module boundaries where the spatial resolution OR the channel
    count changes: dense/residual blocks and the transitions/downsampling
    layers between them.  Hooks are registered on the OUTPUT tensors of these
    modules, so each mask application gates the gradient flowing FURTHER
    UPSTREAM (into earlier layers), not the gradient consumed within the block
    itself.
    """
    key = model_name.lower()
    if "densenet" in key or key in {"121", "169"}:
        f = model.backbone.features
        return [
            f.denseblock1, f.transition1,
            f.denseblock2, f.transition2,
            f.denseblock3, f.transition3,
            f.denseblock4,
        ]
    elif "resnet" in key or key in {"50", "152"}:
        b = model.backbone
        return [b.layer1, b.layer2, b.layer3, b.layer4]
    raise ValueError(f"Unknown architecture for block-layer extraction: {model_name}")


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
    train_sampler = None,   # DistributedSampler | None
) -> None:
    gm_weights   = CONFIG["gradient_mask_weight"]
    smoothing    = getattr(criterion, "smoothing", 0.0)
    best_val_auc = -np.inf
    best_epoch   = -1
    start_epoch  = 1
    best_path = os.path.join(CONFIG["models_dir"], f"best_{CONFIG['run_name']}.pt")

    # Keep a reference to the unwrapped model for state_dict / backbone access
    _raw_model = model.module if isinstance(model, DDP) else model

    _label_cols = CONFIG["label_cols"]
    _group_info: Dict[str, dict] = {}
    _group_order: List[str] = []
    for _k, _col in enumerate(_label_cols):
        _group = PATHOLOGY_TO_MASK_GROUP[_col]
        if _group not in _group_info:
            _group_info[_group] = {"ks": [], "mask_ch": MASK_GROUP_IDX[_group]}
            _group_order.append(_group)
        _group_info[_group]["ks"].append(_k)
    _groups     = [_group_info[g] for g in _group_order]
    _num_groups = len(_groups)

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

            n_blocks  = len(block_layers)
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

            pw       = getattr(criterion, "pos_weight", None)
            n_blocks = len(feat_maps)

            for gi, info in enumerate(_groups):
                ks      = info["ks"]
                mask_ch = info["mask_ch"]
                is_last = gi == _num_groups - 1

                bwd_hooks = []
                for i, fm in enumerate(feat_maps):
                    if fm is None or not fm.requires_grad:
                        continue
                    w_idx = min(
                        int(i * len(gm_weights) / n_blocks),
                        len(gm_weights) - 1,
                    )
                    block_weight = gm_weights[w_idx]
                    mk = F.interpolate(
                        spatial_masks[:, mask_ch : mask_ch + 1],
                        size=fm.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                    bwd_hooks.append(
                        fm.register_hook(
                            lambda g, m=mk, w=block_weight: g * ((1.0 - w) + w * m)
                        )
                    )

                group_loss = None
                for k in ks:
                    t_k = labels[:, k]
                    if smoothing > 0.0:
                        t_k = t_k * (1.0 - smoothing) + 0.5 * smoothing
                    pw_k  = pw[k : k + 1] if pw is not None else None
                    raw_k = F.binary_cross_entropy_with_logits(
                        logits[:, k], t_k, pos_weight=pw_k, reduction="none"
                    )
                    lmask_k = label_mask[:, k]
                    loss_k  = (raw_k * lmask_k).sum() / lmask_k.sum().clamp(min=1.0)
                    group_loss = loss_k if group_loss is None else group_loss + loss_k

                # All backward passes run inside no_sync() to prevent DDP's
                # reducer from firing mid-loop. prepare_for_backward() is called
                # during forward() (outside no_sync) which arms the C++ reducer;
                # keeping every backward in no_sync() stops it from marking
                # parameters "ready" multiple times. Gradients are averaged
                # manually after the loop with a single flat all_reduce.
                bwd_ctx = model.no_sync() if isinstance(model, DDP) else contextlib.nullcontext()
                with bwd_ctx:
                    group_loss.backward(retain_graph=not is_last)

                for h in bwd_hooks:
                    h.remove()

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
        f"pos_weight_cache_densenet_enhanced_fullbackward.pt",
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
        model = DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])], find_unused_parameters=True)

    block_layers = get_all_block_layers(raw_model, CONFIG["model_name"])

    # Linear LR scaling rule: effective batch = batch_size × world_size
    # backbone keeps a 10× lower LR than the head (differential fine-tuning)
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
        dist.barrier()   # ensure models_dir exists before all ranks proceed

    train(
        model, train_loader, valid_loader,
        criterion, optimizer, scheduler,
        block_layers,
        CONFIG["epochs"], model_path, device,
        train_sampler=train_sampler,
    )

    cleanup_distributed()


if __name__ == "__main__":
    main()
