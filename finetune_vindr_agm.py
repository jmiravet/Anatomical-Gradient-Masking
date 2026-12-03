"""
Fine-tune a CheXpert-trained model on VinDr-CXR with multi-scale anatomical
gradient masking in the backward pass.

srun -p P2 -w C03 --cpus-per-task=8 --gpus=1 --mem=64G python finetune_vindr_enhanced.py

Combines two techniques:
  1. Domain adaptation via fine-tuning on VinDr (from finetune_vindr.py).
  2. Per-pathology anatomical gradient masking (from train_cnn_enhanced_fullbackward_v2.py).

Dataset: reads the CSV produced by roi_dataset_vindr.py.
GT labels and loss-certainty masks are pre-resolved in that CSV:
    n_rads == 0  → GT=0, __mask=1  (confirmed absent)
    n_rads == 1  → GT=0, __mask=0  (ambiguous — no gradient)
    n_rads >= 2  → GT=1, __mask=1  (confirmed present)

Training strategy:
  - Differential LR: backbone 5e-6, head 2e-5 (×10 ratio preserved from pre-training).
  - BN running stats frozen so the CheXpert feature statistics are not corrupted
    by the different VinDr pixel distribution.
  - One backward pass per mask group (3 total), each masked by the ERSM spatial
    prior at every convolutional block. The passes are split at the shallowest
    masked block: they stop there, add their masked gradients together on the
    cut tensor, and a SINGLE backward carries the sum through the rest of the
    network — the lower half is identical for every group, so traversing it
    three times was pure waste. Exact, not an approximation; see
    agm_backward.py and bench_backward.py.
  - gradient_mask_weight = [0, 0, 0, 0.9]: only the last DenseNet block is
    spatially constrained; earlier blocks receive unmasked gradients, which is
    also what makes the shared backward cover almost the whole network.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as transforms
from tqdm import tqdm

from sklearn.metrics import average_precision_score, roc_auc_score

from train_cnn import (
    CONFIG,
    build_model,
    CustomBCEWithLogitsLoss,
    set_seed,
)
from agm_backward import (
    GraphCut,
    build_mask_groups,
    cut_at_module_output,
    describe_cut,
    group_bce,
    register_block_mask_hooks,
    resolve_cut_index,
)
from utils import MASK_GROUPS


# ------------------------------------------------------------------ #
#  Configuration                                                       #
# ------------------------------------------------------------------ #
FT_CONFIG = {
    "pretrain_path":   "models/best_densenet_enhanced_fullbackward_v4.pt",
    "best_path":       "models/best_densenet_enhanced_fullbackward_v4_vindr_enhanced.pt",
    "last_path":       "models/last_densenet_enhanced_fullbackward_v4_vindr_enhanced.pt",

    # CSVs produced by roi_dataset_vindr.py
    "train_csv":       "/scratch/VinDr/rois_all/train.csv",
    "val_csv":         "/scratch/VinDr/rois_all/val.csv",

    # VinDr normalization (matched to CheXpert input distribution; see
    # analyze_dataset_shift.py §7 for the derivation)
    "vindr_mean":      0.4987,
    "vindr_std":       0.1970,

    "image_size":      320,
    "batch_size":      64,
    "epochs":          1,
    "num_workers":     4,
    "seed":            0,

    "lr_backbone":     5e-6,   # ×0.05 of CheXpert LR — preserves representations
    "lr_head":         2e-5,   # ×0.20 — faster head adaptation

    "weight_decay":    1e-4,
    "label_smoothing": 0.05,

    # Gradient mask weight schedule across block levels.
    # [0, 0, 0, 0.9] → full gradients in early blocks, 90 % spatial masking
    # in the final DenseNet block only (conservative for domain adaptation).
    "gradient_mask_weight": [0.0, 0.0, 0.0, 0.9],

    "freeze_bn":       True,
    "mixup":           False,
    "dropout_rate":    0.0,
}

LABEL_COLS = CONFIG["label_cols"]   # ["Cardiomegaly", "Lung Opacity", ...]


# ------------------------------------------------------------------ #
#  Dataset                                                             #
# ------------------------------------------------------------------ #
class VinDrEnhancedDataset(Dataset):
    """
    Loads (image, labels, label_mask, spatial_masks) from the ROI mask CSV
    produced by roi_dataset_vindr.py.

    Three-stage transform pipeline mirrors EnhancedCheXpertDataset:
      pre_transform  – PIL-level image augmentation (RandomEqualize)
      geo_transform  – joint geometric transform over (image | 3 masks) tensor
      img_transform  – intensity augmentation + normalise (image only)

    spatial_masks: (3, sz, sz) float32 in [0, 1], one channel per ERSM group.
    """

    def __init__(
        self,
        df:            pd.DataFrame,
        pre_transform,
        geo_transform,
        img_transform,
    ):
        self.df            = df.reset_index(drop=True)
        self.label_cols    = LABEL_COLS
        self.lmask_cols    = [f"__mask_{c}" for c in LABEL_COLS]
        self.mask_cols     = [f"mask_{g.replace(' ', '_')}" for g in MASK_GROUPS]
        self.pre_transform = pre_transform
        self.geo_transform = geo_transform
        self.img_transform = img_transform

    def __len__(self) -> int:
        return len(self.df)

    def _load_masks(self, row, fallback_h: int, fallback_w: int) -> torch.Tensor:
        masks = []
        for mc in self.mask_cols:
            try:
                arr = np.load(row[mc]).astype(np.float32)
                if arr.ndim != 2 or arr.sum() == 0.0:
                    raise ValueError
                m = torch.from_numpy(arr)
            except Exception:
                m = torch.ones(fallback_h, fallback_w)
            masks.append(m)
        return torch.stack(masks, dim=0)   # (3, H, W)

    def __getitem__(self, idx: int):
        row   = self.df.iloc[idx]
        image = Image.open(row["img_path"]).convert("L")

        labels     = torch.from_numpy(row[self.label_cols].values.astype(np.float32))
        label_mask = torch.from_numpy(row[self.lmask_cols].values.astype(np.float32))

        w_img, h_img  = image.size
        spatial_masks = self._load_masks(row, h_img, w_img)   # (3, H, W)

        if self.pre_transform is not None:
            image = self.pre_transform(image)

        image_t = torch.from_numpy(
            np.array(image, dtype=np.float32)
        ).unsqueeze(0).div(255.0)   # (1, H, W)

        if spatial_masks.shape[1:] != torch.Size([h_img, w_img]):
            spatial_masks = F.interpolate(
                spatial_masks.unsqueeze(0),
                size=(h_img, w_img),
                mode="bilinear", align_corners=False,
            ).squeeze(0)

        combined      = torch.cat([image_t, spatial_masks], dim=0)   # (4, H, W)
        combined      = self.geo_transform(combined)
        image_t       = combined[:1]               # (1, sz, sz)
        spatial_masks = combined[1:].clamp(0, 1)   # (3, sz, sz)

        if self.img_transform is not None:
            image_t = self.img_transform(image_t)

        return image_t, labels, label_mask, spatial_masks


# ------------------------------------------------------------------ #
#  Data loaders                                                        #
# ------------------------------------------------------------------ #
def build_loaders() -> Tuple[DataLoader, DataLoader]:
    sz   = FT_CONFIG["image_size"]
    mean = FT_CONFIG["vindr_mean"]
    std  = FT_CONFIG["vindr_std"]

    train_df = pd.read_csv(FT_CONFIG["train_csv"])
    val_df   = pd.read_csv(FT_CONFIG["val_csv"])

    for df in (train_df, val_df):
        for col in LABEL_COLS:
            df[col]             = df[col].astype(np.float32)
            df[f"__mask_{col}"] = df[f"__mask_{col}"].astype(np.float32)

    pre_train = None  # no PIL-level augmentation (matches baseline)

    geo_train = transforms.Compose([
        transforms.Resize((int(sz * 1.05), int(sz * 1.05))),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=5, translate=(0.03, 0.03), fill=0),
        transforms.CenterCrop(sz),
    ])

    img_train = transforms.Normalize(mean=[mean], std=[std])

    geo_val = transforms.Resize((sz, sz))
    img_val = transforms.Normalize(mean=[mean], std=[std])

    train_ds = VinDrEnhancedDataset(train_df, pre_train, geo_train, img_train)
    val_ds   = VinDrEnhancedDataset(val_df,   None,      geo_val,   img_val)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size  = FT_CONFIG["batch_size"],
        shuffle     = True,
        num_workers = FT_CONFIG["num_workers"],
        pin_memory  = pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = FT_CONFIG["batch_size"],
        shuffle     = False,
        num_workers = FT_CONFIG["num_workers"],
        pin_memory  = pin,
    )
    return train_loader, val_loader


# ------------------------------------------------------------------ #
#  Architecture-aware block list                                       #
# ------------------------------------------------------------------ #
def get_all_block_layers(model: nn.Module, model_name: str) -> List[nn.Module]:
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
#  Freeze BN running stats                                             #
# ------------------------------------------------------------------ #
def freeze_bn(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()


# ------------------------------------------------------------------ #
#  Evaluation                                                          #
# ------------------------------------------------------------------ #
@torch.no_grad()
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
    all_masks:  list = []

    for images, labels, label_mask, _ in tqdm(loader, desc="  Val", leave=False):
        images     = images.to(device, non_blocking=True)
        labels     = labels.to(device, non_blocking=True).float()
        label_mask = label_mask.to(device, non_blocking=True)

        logits = model(images)
        loss   = criterion(logits, labels, label_mask)
        total_loss += loss.item()
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
        all_masks.append(label_mask.cpu())

    avg_loss = total_loss / max(1, len(loader))

    y_true  = torch.cat(all_labels).numpy()
    y_score = torch.sigmoid(torch.cat(all_logits)).numpy()
    y_mask  = torch.cat(all_masks).numpy()

    per_label = []
    roc_values: list = []
    pr_values:  list = []
    for i, col in enumerate(LABEL_COLS):
        keep    = y_mask[:, i] == 1.0
        yt      = y_true[keep, i]
        ys      = y_score[keep, i]
        pos     = int(yt.sum())
        neg     = int(len(yt) - pos)
        if len(np.unique(yt)) < 2:
            roc_auc = np.nan
            pr_auc  = np.nan
        else:
            roc_auc = float(roc_auc_score(yt, ys))
            pr_auc  = float(average_precision_score(yt, ys))
            roc_values.append(roc_auc)
            pr_values.append(pr_auc)
        per_label.append({
            "label": col, "positives": pos, "negatives": neg,
            "roc_auc": roc_auc, "pr_auc": pr_auc,
        })

    metrics = {
        "macro_roc_auc": float(np.nanmean(roc_values)) if roc_values else np.nan,
        "macro_pr_auc":  float(np.nanmean(pr_values))  if pr_values  else np.nan,
        "per_label":     per_label,
    }
    return avg_loss, metrics


# ------------------------------------------------------------------ #
#  Training loop with anatomical gradient masking                      #
# ------------------------------------------------------------------ #
def train(
    model:        nn.Module,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    criterion:    nn.Module,
    optimizer:    optim.Optimizer,
    block_layers: List[nn.Module],
    device:       torch.device,
) -> None:
    epochs     = FT_CONFIG["epochs"]
    best_path  = FT_CONFIG["best_path"]
    last_path  = FT_CONFIG["last_path"]
    do_freeze  = FT_CONFIG["freeze_bn"]
    gm_weights = FT_CONFIG["gradient_mask_weight"]
    smoothing  = getattr(criterion, "smoothing", 0.0)
    best_auc   = -float("inf")

    # Group → pathology-index mapping (done once, reused every batch)
    _groups     = build_mask_groups(LABEL_COLS)
    _num_groups = len(_groups)

    # Where the grouped backwards stop and their gradients are added together.
    # None means no block is masked, so there is nothing to share and each
    # group falls back to a full backward pass.
    n_blocks = len(block_layers)
    i_cut    = resolve_cut_index(n_blocks, gm_weights)
    print(describe_cut(n_blocks, gm_weights, i_cut))

    for epoch in range(1, epochs + 1):
        print(f"\n{'=' * 60}")
        print(f"VinDr enhanced fine-tune | Epoch {epoch}/{epochs}")
        print(f"{'=' * 60}")

        model.train()
        if do_freeze:
            freeze_bn(model)   # keep CheXpert BN statistics

        epoch_loss = 0.0

        for images, labels, label_mask, spatial_masks in tqdm(train_loader, desc="Training"):
            images        = images.to(device, non_blocking=True)
            labels        = labels.to(device, non_blocking=True).float()
            label_mask    = label_mask.to(device, non_blocking=True)
            spatial_masks = spatial_masks.to(device, non_blocking=True)

            if FT_CONFIG.get("mixup", False):
                lam  = np.random.beta(0.4, 0.4)
                perm = torch.randperm(images.size(0), device=device)
                images        = lam * images        + (1 - lam) * images[perm]
                labels        = lam * labels        + (1 - lam) * labels[perm]
                label_mask    = label_mask * label_mask[perm]
                spatial_masks = torch.maximum(spatial_masks, spatial_masks[perm])

            optimizer.zero_grad(set_to_none=True)

            # Capture intermediate feature maps for gradient masking, and cut
            # the graph at the shallowest masked block. The cut hook goes
            # FIRST so the capture hook on the same block sees the replaced
            # (detached) tensor: that leaf is where the gate for the cut block
            # belongs, and it is what the grouped backwards accumulate on.
            feat_maps: List[Optional[torch.Tensor]] = [None] * n_blocks
            cut       = GraphCut()
            fwd_hooks = []
            if i_cut is not None:
                fwd_hooks.append(cut_at_module_output(block_layers[i_cut], cut))
            for i, layer in enumerate(block_layers):
                def _make_fwd(idx_: int):
                    def _h(module, inp, output) -> None:
                        feat_maps[idx_] = output
                    return _h
                fwd_hooks.append(layer.register_forward_hook(_make_fwd(i)))

            logits = model(images)

            for h in fwd_hooks:
                h.remove()

            pw = getattr(criterion, "pos_weight", None)

            # One backward pass per mask group with spatially-masked gradients,
            # each stopping at the cut instead of traversing the whole network.
            for gi, info in enumerate(_groups):
                is_last = gi == _num_groups - 1

                bwd_hooks = register_block_mask_hooks(
                    feat_maps, spatial_masks, info["mask_ch"], gm_weights,
                    first_block=0 if i_cut is None else i_cut,
                )

                group_loss = group_bce(
                    logits, labels, label_mask, info["ks"], pw, smoothing,
                )

                # retain_graph applies to the upper half only: the lower half
                # is never visited here, so its buffers survive for the shared
                # backward below.
                group_loss.backward(retain_graph=not is_last)

                for h in bwd_hooks:
                    h.remove()

            # One backward for the whole lower half, carrying the sum of the
            # masked gradients every group left on the cut tensor.
            cut.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                epoch_loss += criterion(logits.detach(), labels, label_mask).item()

        epoch_loss /= max(1, len(train_loader))
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device)

        print(f"Train loss: {epoch_loss:.4f}  |  Val loss: {val_loss:.4f}")
        print(
            f"Val ROC-AUC: {val_metrics['macro_roc_auc']:.4f}  "
            f"PR-AUC:  {val_metrics['macro_pr_auc']:.4f}"
        )
        print("Val per-label:")
        for row in val_metrics["per_label"]:
            roc = row["roc_auc"]
            pr  = row["pr_auc"]
            print(
                f"  {row['label']}: "
                f"ROC={'nan' if np.isnan(roc) else f'{roc:.4f}'}  "
                f"PR={'nan' if np.isnan(pr) else f'{pr:.4f}'}  "
                f"pos={row['positives']} neg={row['negatives']}"
            )

        macro = val_metrics["macro_roc_auc"]
        
        
        is_best = not np.isnan(macro) and macro > best_auc
        if is_best:
            best_auc = macro
        ckpt = {
            "model_state_dict": model.state_dict(),
            "epoch":            epoch,
            "last_val_auc":     macro,
            "best_val_auc":     best_auc,
            "label_cols":       LABEL_COLS,
            "config":           FT_CONFIG,
            "val_metrics":      val_metrics,
        }
        torch.save(ckpt, last_path)
        if is_best:
            torch.save(ckpt, best_path)
            print(f"  -> Saved best model (macro AUC {best_auc:.4f}) -> {best_path}")
           
    print(f"\nBest val macro ROC-AUC: {best_auc:.4f}")


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #
def main() -> None:
    set_seed(FT_CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader = build_loaders()
    if len(train_loader.dataset) == 0:
        raise RuntimeError("No training images found. Run roi_dataset_vindr.py first.")
    if len(val_loader.dataset) == 0:
        raise RuntimeError("No validation images found. Run roi_dataset_vindr.py first.")

    print(
        f"Train: {len(train_loader.dataset)} images   "
        f"Val: {len(val_loader.dataset)} images"
    )

    # Load pre-trained CheXpert model
    model = build_model(CONFIG["model_name"], device)
    pretrain_path = FT_CONFIG["pretrain_path"]
    if not os.path.exists(pretrain_path):
        raise FileNotFoundError(f"Pretrained model not found: {pretrain_path}")
    ckpt = torch.load(pretrain_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded pre-trained weights from {pretrain_path}")

    block_layers = get_all_block_layers(model, CONFIG["model_name"])

    # Compute pos_weight from definitive VinDr training labels
    train_df = pd.read_csv(FT_CONFIG["train_csv"])
    pos = np.zeros(len(LABEL_COLS), dtype=np.float64)
    neg = np.zeros(len(LABEL_COLS), dtype=np.float64)
    for i, col in enumerate(LABEL_COLS):
        mk      = train_df[f"__mask_{col}"] == 1.0
        pos[i]  = train_df.loc[mk, col].sum()
        neg[i]  = (train_df.loc[mk, col] == 0.0).sum()
    pw = torch.tensor(
        np.where(pos > 0, neg / np.maximum(pos, 1), 1.0),
        dtype=torch.float32,
    ).to(device)
    print("pos_weight (VinDr):", [f"{v:.2f}" for v in pw.cpu().tolist()])

    criterion = CustomBCEWithLogitsLoss(
        pos_weight=pw, smoothing=FT_CONFIG["label_smoothing"]
    )

    optimizer = optim.AdamW(
        [
            {
                "params":       model.backbone_parameters(),
                "lr":           FT_CONFIG["lr_backbone"],
                "weight_decay": 0.0,
            },
            {
                "params":       model.head_parameters(),
                "lr":           FT_CONFIG["lr_head"],
                "weight_decay": FT_CONFIG["weight_decay"],
            },
        ],
        betas=(0.9, 0.999),
    )

    os.makedirs(os.path.dirname(FT_CONFIG["best_path"]) or ".", exist_ok=True)

    train(model, train_loader, val_loader, criterion, optimizer, block_layers, device)


if __name__ == "__main__":
    main()
