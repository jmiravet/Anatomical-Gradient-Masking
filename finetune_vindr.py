"""
Fine-tune a CheXpert-trained model on VinDr-CXR for domain adaptation.

srun -p P2 -w C03 --cpus-per-task=8 --gpus=1 --mem=64G python finetune_vindr.py

Strategy
--------
- Load the v3 model (densenet_enhanced_fullbackward_v3) pre-trained on CheXpert.
- Fine-tune with a very low LR so the model adapts to the VinDr pixel distribution
  without catastrophic forgetting of CheXpert representations.
- VinDr normalization: mean=0.4987, std=0.1970  (shifts VinDr to the same position
  in the model's input space that CheXpert occupied during training; see
  analyze_dataset_shift.py Section 7 for the derivation).
- VinDr GT rules (same as generate_paper_outputs.py):
    n_rads == 0  → GT=0, mask=1  (confirmed absent)
    n_rads == 1  → GT=0, mask=0  (ambiguous — no gradient)
    n_rads >= 2  → GT=1, mask=1  (confirmed present)
- No separate validation set.  Each epoch reports ROC-AUC on a fixed random
  AUC_SUBSET_FRAC fraction of the training images (computed after the epoch so
  the subset has been trained on — this is intentional, used for monitoring only).
"""

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as transforms
from tqdm import tqdm

from train_cnn import (
    CONFIG,
    build_model,
    set_seed,
    get_scheduler,
    CustomBCEWithLogitsLoss,
    compute_multilabel_metrics,
)


# ------------------------------------------------------------------ #
#  Configuration                                                       #
# ------------------------------------------------------------------ #
FT_CONFIG = {
    "pretrain_path":   "models/last_densenet_baseline_v4.pt",
    "best_path":       "models/best_densenet_baseline_vindr_v4.pt",
    "last_path":       "models/last_densenet_baseline_vindr_v4.pt",

    # CSVs produced by split_vindr.py
    "train_csv":       "/scratch/VinDr/train_split.csv",
    "val_csv":         "/scratch/VinDr/val_split.csv",
    "vindr_img_dir":   "/scratch/VinDr/train",

    # VinDr normalization (ImageNet-space-matched; see analyze_dataset_shift.py §7)
    "vindr_mean":      0.4987,
    "vindr_std":       0.1970,

    "image_size":      320,
    "batch_size":      64,
    "epochs":          1,
    "num_workers":     4,
    "seed":            0,

    # LR ratios relative to CheXpert training (1e-4)
    "lr_backbone":     5e-6,   # ×0.05 — preserves CheXpert representations
    "lr_head":         2e-5,   # ×0.20 — slightly faster adaptation of the classifier

    "weight_decay":    1e-4,

    # Freeze batch-norm running stats during fine-tuning (usually beneficial for
    # domain adaptation when the fine-tuning set is small relative to the pre-
    # training set).
    "freeze_bn":       True,
    "mixup":           False,
    "dropout_rate":    0.0,
}

LABEL_COLS = CONFIG["label_cols"]   # ["Cardiomegaly", "Lung Opacity", ...]

VINDR_MAP = {
    "atelectasis":    "Atelectasis",
    "cardiomegaly":   "Cardiomegaly",
    "consolidation":  "Consolidation",
    "lung opacity":   "Lung Opacity",
    "pleural effusion": "Pleural Effusion",
    "pneumothorax":   "Pneumothorax",
}


# ------------------------------------------------------------------ #
#  VinDr CSV → per-image DataFrame                                    #
# ------------------------------------------------------------------ #
def build_vindr_df(csv_path: str, img_dir: str) -> pd.DataFrame:
    """
    Convert the per-annotation VinDr CSV into a per-image DataFrame with:
      - `img_path`        — full path to the image file
      - one binary column per label in LABEL_COLS
      - one `__mask_{col}` column per label (1 = include in loss, 0 = uncertain)

    All image_ids present in the CSV are included; images annotated only as
    "No Finding" appear as all-negative confirmed examples (same behaviour as
    roi_dataset_vindr.py, enabling a fair comparison between baseline and enhanced).

    GT rules (mirror generate_paper_outputs.py):
      n_rads == 0  → GT=0, mask=1
      n_rads == 1  → GT=0, mask=0   (ambiguous, excluded from loss)
      n_rads >= 2  → GT=1, mask=1
    """
    raw = pd.read_csv(csv_path)
    raw["_cls"] = raw["class_name"].str.lower().str.strip()
    ann = raw[raw["_cls"].isin(VINDR_MAP)].copy()
    ann["label"] = ann["_cls"].map(VINDR_MAP)

    # Count unique radiologists per (image_id, label)
    rad_counts = (
        ann.groupby(["image_id", "label"])["rad_id"]
        .nunique()
        .reset_index(name="n_rads")
    )

    # Pivot to per-image table with n_rads per label
    pivot = (
        rad_counts
        .pivot(index="image_id", columns="label", values="n_rads")
        .fillna(0)
        .reindex(columns=LABEL_COLS, fill_value=0)
    )
    # Include every image_id in the CSV, even "No Finding" images (all-negative)
    all_iids = raw["image_id"].unique()
    pivot = pivot.reindex(all_iids, fill_value=0)

    records = []
    for iid, row in pivot.iterrows():
        # Find the image file
        img_path = None
        for ext in (".jpg", ".jpeg", ".png"):
            p = os.path.join(img_dir, iid + ext)
            if os.path.exists(p):
                img_path = p
                break
        if img_path is None:
            continue

        rec = {"image_id": iid, "img_path": img_path}
        for col in LABEL_COLS:
            n = int(row.get(col, 0))
            if n >= 2:
                rec[col] = 1.0
                rec[f"__mask_{col}"] = 1.0
            elif n == 1:
                rec[col] = 0.0
                rec[f"__mask_{col}"] = 0.0  # uncertain — excluded
            else:
                rec[col] = 0.0
                rec[f"__mask_{col}"] = 1.0
        records.append(rec)

    df = pd.DataFrame(records).reset_index(drop=True)
    print(f"VinDr: {len(df)} images (including 'No Finding' as all-negative)")
    for col in LABEL_COLS:
        pos = int(df[col].sum())
        unc = int((df[f"__mask_{col}"] == 0).sum())
        print(f"  {col}: {pos} pos, {len(df) - pos - unc} neg, {unc} uncertain")
    return df


# ------------------------------------------------------------------ #
#  Dataset                                                             #
# ------------------------------------------------------------------ #
class VinDrDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform, color_mode: str = "grayscale"):
        self.df          = df.reset_index(drop=True)
        self.transform   = transform
        self.pil_mode    = "L" if color_mode == "grayscale" else "RGB"
        self.label_cols  = LABEL_COLS
        self.mask_cols   = [f"__mask_{c}" for c in LABEL_COLS]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row    = self.df.iloc[idx]
        image  = Image.open(row["img_path"]).convert(self.pil_mode)
        image  = self.transform(image)
        labels = torch.from_numpy(row[self.label_cols].values.astype(np.float32))
        lmask  = torch.from_numpy(row[self.mask_cols].values.astype(np.float32))
        return image, labels, lmask


# ------------------------------------------------------------------ #
#  Transforms                                                          #
# ------------------------------------------------------------------ #
def _make_transforms(sz: int, mean: float, std: float, augment: bool):
    if augment:
        return transforms.Compose([
            transforms.Resize((int(sz * 1.05), int(sz * 1.05))),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=5, translate=(0.03, 0.03), fill=0),
            transforms.CenterCrop(sz),
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(mean=[mean], std=[std]),
        ])
    return transforms.Compose([
        transforms.Resize((sz, sz)),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[mean], std=[std]),
    ])


# ------------------------------------------------------------------ #
#  AUC evaluation                                                      #
# ------------------------------------------------------------------ #
@torch.no_grad()
def eval_auc(
    model:  nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """
    Returns per-label and macro ROC-AUC and PR-AUC, masking out uncertain samples.
    Keys: col, f"{col}_pr", "macro", "macro_pr".
    """
    model.eval()
    all_logits, all_labels, all_masks = [], [], []
    for images, labels, lmask in tqdm(loader, desc="  AUC subset", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        all_logits.append(logits.cpu())
        all_labels.append(labels)
        all_masks.append(lmask)

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    masks  = torch.cat(all_masks)

    probs  = logits.sigmoid().numpy()
    labels = labels.numpy()
    masks  = masks.numpy()

    results = {}
    roc_vals, pr_vals = [], []
    for i, col in enumerate(LABEL_COLS):
        keep    = masks[:, i] == 1.0
        y_true  = labels[keep, i]
        y_score = probs[keep, i]
        if len(np.unique(y_true)) < 2:
            results[col]          = float("nan")
            results[f"{col}_pr"]  = float("nan")
            continue
        try:
            roc = roc_auc_score(y_true, y_score)
            pr  = average_precision_score(y_true, y_score)
            results[col]         = float(roc)
            results[f"{col}_pr"] = float(pr)
            roc_vals.append(roc)
            pr_vals.append(pr)
        except Exception:
            results[col]         = float("nan")
            results[f"{col}_pr"] = float("nan")
    results["macro"]    = float(np.nanmean(roc_vals)) if roc_vals else float("nan")
    results["macro_pr"] = float(np.nanmean(pr_vals))  if pr_vals  else float("nan")
    return results


# ------------------------------------------------------------------ #
#  Freeze batch-norm running stats                                     #
# ------------------------------------------------------------------ #
def freeze_bn(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()


# ------------------------------------------------------------------ #
#  Training loop                                                       #
# ------------------------------------------------------------------ #
def train(
    model:        nn.Module,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    criterion:    nn.Module,
    optimizer:    optim.Optimizer,
    device:       torch.device,
) -> None:
    epochs    = FT_CONFIG["epochs"]
    best_path = FT_CONFIG["best_path"]
    last_path = FT_CONFIG["last_path"]
    do_freeze = FT_CONFIG["freeze_bn"]
    best_auc  = -float("inf")

    for epoch in range(1, epochs + 1):
        print(f"\n{'=' * 60}")
        print(f"Fine-tune VinDr | Epoch {epoch}/{epochs}")
        print(f"{'=' * 60}")

        model.train()
        if do_freeze:
            freeze_bn(model)   # keep BN running stats from CheXpert

        epoch_loss = 0.0
        for images, labels, lmask in tqdm(train_loader, desc="Training"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()
            lmask  = lmask.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss   = criterion(logits, labels, lmask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= max(1, len(train_loader))
        print(f"Train loss: {epoch_loss:.4f}")

        val_scores = eval_auc(model, val_loader, device)
        print("Val ROC-AUC:")
        for col in LABEL_COLS:
            v = val_scores[col]
            print(f"  {col}: {'nan' if np.isnan(v) else f'{v:.4f}'}")
        macro = val_scores["macro"]
        print(f"  Macro: {'nan' if np.isnan(macro) else f'{macro:.4f}'}")

        is_best = not np.isnan(macro) and macro > best_auc
        if is_best:
            best_auc = macro
        raw_model = model.module if hasattr(model, "module") else model
        ckpt = {
            "model_state_dict": raw_model.state_dict(),
            "epoch":            epoch,
            "best_val_auc":     best_auc,
            "label_cols":       LABEL_COLS,
            "config":           FT_CONFIG,
        }
        torch.save(ckpt, last_path)
        if is_best:
            torch.save(ckpt, best_path)
            print(f"  -> Saved best model (val macro {best_auc:.4f}) -> {best_path}")


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #
def main() -> None:
    set_seed(FT_CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build per-image DataFrames from the pre-split CSVs
    img_dir = FT_CONFIG["vindr_img_dir"]
    train_df = build_vindr_df(FT_CONFIG["train_csv"], img_dir)
    val_df   = build_vindr_df(FT_CONFIG["val_csv"],   img_dir)
    if len(train_df) == 0:
        raise RuntimeError("No usable training images found. Run split_vindr.py first.")
    if len(val_df) == 0:
        raise RuntimeError("No usable validation images found. Run split_vindr.py first.")

    print(f"\nTrain: {len(train_df)} images   Val: {len(val_df)} images")

    sz   = FT_CONFIG["image_size"]
    mean = FT_CONFIG["vindr_mean"]
    std  = FT_CONFIG["vindr_std"]

    train_ds = VinDrDataset(train_df, _make_transforms(sz, mean, std, augment=True))
    val_ds   = VinDrDataset(val_df,   _make_transforms(sz, mean, std, augment=False))

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=FT_CONFIG["batch_size"],
        shuffle=True,
        num_workers=FT_CONFIG["num_workers"],
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=FT_CONFIG["batch_size"],
        shuffle=False,
        num_workers=FT_CONFIG["num_workers"],
        pin_memory=pin,
    )

    # Load pre-trained model
    model = build_model(CONFIG["model_name"], device)
    pretrain_path = FT_CONFIG["pretrain_path"]
    if not os.path.exists(pretrain_path):
        raise FileNotFoundError(f"Pretrained model not found: {pretrain_path}")
    ckpt = torch.load(pretrain_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded pre-trained weights from {pretrain_path}")

    # Compute pos_weight from VinDr training labels
    pos  = np.zeros(len(LABEL_COLS), dtype=np.float64)
    neg  = np.zeros(len(LABEL_COLS), dtype=np.float64)
    mask_cols = [f"__mask_{c}" for c in LABEL_COLS]
    for i, col in enumerate(LABEL_COLS):
        mk = train_df[f"__mask_{col}"] == 1.0
        pos[i] = train_df.loc[mk, col].sum()
        neg[i] = (train_df.loc[mk, col] == 0).sum()
    pw = torch.tensor(
        np.where(pos > 0, neg / np.maximum(pos, 1), 1.0),
        dtype=torch.float32,
    ).to(device)
    print("pos_weight (VinDr):", [f"{v:.2f}" for v in pw.cpu().tolist()])

    criterion = CustomBCEWithLogitsLoss(pos_weight=pw, smoothing=0.05)

    raw_model = model.module if hasattr(model, "module") else model
    optimizer = optim.AdamW(
        [
            {
                "params":       raw_model.backbone_parameters(),
                "lr":           FT_CONFIG["lr_backbone"],
                "weight_decay": 0.0,
            },
            {
                "params":       raw_model.head_parameters(),
                "lr":           FT_CONFIG["lr_head"],
                "weight_decay": FT_CONFIG["weight_decay"],
            },
        ],
        betas=(0.9, 0.999),
    )

    os.makedirs(os.path.dirname(FT_CONFIG["best_path"]) or ".", exist_ok=True)

    train(model, train_loader, val_loader, criterion, optimizer, device)


if __name__ == "__main__":
    main()
