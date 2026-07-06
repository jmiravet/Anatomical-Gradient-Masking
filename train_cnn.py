"""
srun -p P2 -w C03 --cpus-per-task=8 --gpus=1 --mem=256G python train_cnn.py
Training pipeline for multi-label CXR classification using ROC-AUC / PR-AUC.

Methodology implemented:
- ImageNet-pretrained CNNs fine-tuned on CheXpert-style CXR data.
- DenseNet-121 and/or ResNet-152 can be trained, matching the cited setup.
- Input size: 320 x 320.
- Batch size: 16.
- Epochs: 3.
- Learning rate: 1e-4.
- Validation model selection by macro ROC-AUC.
- Reports per-pathology and macro ROC-AUC and PR-AUC.
- Optional independent test evaluation, e.g. on a VinDr-CXR subset.

Expected CSV format:
- One column with image paths, configured by CONFIG["image_col"].
- One binary column per pathology, configured by CONFIG["label_cols"].
  Values should be 0/1. CheXpert uncertainty labels (-1) can be mapped using
  CONFIG["uncertain_policy"].
"""

import os
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torchvision.transforms import v2 as transforms
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from PIL import Image

'''
    ORIGINAL LABELS
    "label_cols": [
        "No Finding",
        "Enlarged Cardiomediastinum",
        "Cardiomegaly",
        "Lung Opacity",
        "Lung Lesion",
        "Edema",
        "Consolidation",
        "Pneumonia",
        "Atelectasis",
        "Pneumothorax",
        "Pleural Effusion",
        "Pleural Other",
        "Fracture",
        "Support Devices",
    ],
    "u_ones_labels": ["Edema", "Atelectasis"],
    
    "label_cols": [
        "Cardiomegaly",
        "Lung Opacity",
        "Consolidation",
        "Atelectasis",
        "Pneumothorax",
        "Pleural Effusion",
    ],
    "u_ones_labels": ["Atelectasis",],
'''

def setup_distributed() -> None:
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

def cleanup_distributed() -> None:
    dist.destroy_process_group()

def is_main() -> bool:
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


CONFIG = {
    "train_csv_path": "/scratch/CheXpert-v1.0/train.csv",
    "val_csv_path":   "/scratch/CheXpert-v1.0/valid.csv",
    "base_dir":       "/scratch",

    "run_name":      "densenet_baseline_v4",
    "pretrain_path": None,
    "model_name":    "densenet",
    "dropout_rate":  0.3,
    "mixup":         False,
    "resume_path":   None,

    "image_size":    320,
    "batch_size":    128,
    "epochs":        100,
    "warmup_epochs": 5,
    "learning_rate": 1e-4,
    "weight_decay":  1e-4,
    "num_workers":   4,
    "seed":          0,
    "freeze_backbone_epochs": 3,

    "image_col": "Path",
    "label_cols": [
        "Cardiomegaly",
        "Lung Opacity",
        "Consolidation",
        "Atelectasis",
        "Pneumothorax",
        "Pleural Effusion",
    ],
    "u_ones_labels": ["Atelectasis",],

    "threshold":  0.5,
    "models_dir": "models",
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def build_train_val_loaders(rank: int = 0, world_size: int = 1) -> Tuple[DataLoader, DataLoader, Optional[DistributedSampler]]:
    class MedicalImageDataset(Dataset):
        def __init__(self, df: pd.DataFrame, image_col: str, label_cols: List[str],
                    transform, color_mode: str = "grayscale", use_mask: bool = False):
            self.df = df
            self.image_col = image_col
            self.label_cols = label_cols
            self.transform = transform
            self.pil_mode = "L" if color_mode == "grayscale" else "RGB"
            self.use_mask = use_mask
            # Columnas de máscara: 1 = label conocida, 0 = incierta
            self.mask_cols = [f"__mask_{c}" for c in label_cols]

        def __len__(self) -> int:
            return len(self.df)

        def __getitem__(self, idx: int):
            img_path = self.df.iloc[idx][self.image_col]
            image = Image.open(img_path).convert(self.pil_mode)
            image = self.transform(image)
            labels = torch.from_numpy(
                self.df.iloc[idx][self.label_cols].values.astype(np.float32)
            )
            if self.use_mask:
                mask = torch.from_numpy(
                    self.df.iloc[idx][self.mask_cols].values.astype(np.float32)
                )
                return image, labels, mask
            return image, labels

    # ------------------------------------------------------------------ #
    #  Train                                                               #
    # ------------------------------------------------------------------ #
    train_df = pd.read_csv(CONFIG["train_csv_path"]).copy()

    missing = [c for c in CONFIG["label_cols"] if c not in train_df.columns]
    if missing:
        raise ValueError(f"Columnas de label ausentes en train CSV: {missing}")
    if CONFIG["image_col"] not in train_df.columns:
        raise ValueError(f"Columna '{CONFIG['image_col']}' ausente en train CSV")

    train_df[CONFIG["image_col"]] = train_df[CONFIG["image_col"]].apply(
        lambda p: os.path.join(CONFIG["base_dir"], p)
    )

    if "Frontal/Lateral" in train_df.columns:
        train_df = train_df[train_df["Frontal/Lateral"] == "Frontal"].copy()

    train_df = train_df.dropna(subset=CONFIG["label_cols"], how="all").copy()
    
    if "No Finding" in train_df.columns:
        no_finding_mask = train_df["No Finding"] == 1.0
        train_df.loc[no_finding_mask, CONFIG["label_cols"]] = 0.0

    U_ONES = set(CONFIG.get("u_ones_labels", []))
    for col in CONFIG["label_cols"]:
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
        mask_col = f"__mask_{col}"
        train_df[mask_col] = ((train_df[col] != -1) & train_df[col].notna()).astype(np.float32)
        train_df[col] = train_df[col].replace(-1, 1 if col in U_ONES else 0)
        train_df[col] = train_df[col].fillna(0).astype(np.float32)
    train_df = train_df.reset_index(drop=True)

    # ------------------------------------------------------------------ #
    #  Validation                                                          #
    # ------------------------------------------------------------------ #
    valid_df = pd.read_csv(CONFIG["val_csv_path"]).copy()

    missing = [c for c in CONFIG["label_cols"] if c not in valid_df.columns]
    if missing:
        raise ValueError(f"Columnas de label ausentes en valid CSV: {missing}")
    if CONFIG["image_col"] not in valid_df.columns:
        raise ValueError(f"Columna '{CONFIG['image_col']}' ausente en valid CSV")

    valid_df[CONFIG["image_col"]] = valid_df[CONFIG["image_col"]].apply(
        lambda p: os.path.join(CONFIG["base_dir"], p)
    )

    if "Frontal/Lateral" in valid_df.columns:
        valid_df = valid_df[valid_df["Frontal/Lateral"] == "Frontal"].copy()

    valid_df = valid_df.dropna(subset=CONFIG["label_cols"], how="all").copy()

    for col in CONFIG["label_cols"]:
        valid_df[col] = pd.to_numeric(valid_df[col], errors="coerce")
        valid_df[f"__mask_{col}"] = 1.0
        valid_df[col] = valid_df[col].replace(-1, 0).fillna(0).astype(np.float32)

    valid_df = valid_df.reset_index(drop=True)

    # ------------------------------------------------------------------ #
    #  Transforms                                                          #
    # ------------------------------------------------------------------ #
    train_transforms = transforms.Compose([
        transforms.Resize((int(CONFIG["image_size"] * 1.1), int(CONFIG["image_size"] * 1.1))),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomEqualize(p=0.1),
        transforms.RandomAffine(
            degrees=10,
            translate=(0.05, 0.05),
            scale=(0.95, 1.05),
            fill=0,
        ),
        transforms.CenterCrop(CONFIG["image_size"]),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.RandomAutocontrast(p=0.3),
        transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
        transforms.GaussianNoise(mean=0.0, sigma=0.02, clip=True),
        transforms.Normalize(mean=[0.449], std=[0.226]),
    ])

    valid_transforms = transforms.Compose([
        transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.449], std=[0.226]),
    ])

    # ------------------------------------------------------------------ #
    #  Datasets y loaders                                                  #
    # ------------------------------------------------------------------ #
    train_dataset = MedicalImageDataset(
        train_df, CONFIG["image_col"], CONFIG["label_cols"],
        transform=train_transforms, color_mode="grayscale",
        use_mask=True,
    )
    valid_dataset = MedicalImageDataset(
        valid_df, CONFIG["image_col"], CONFIG["label_cols"],
        transform=valid_transforms, color_mode="grayscale",
        use_mask=True,
    )

    use_ddp = world_size > 1
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True) if use_ddp else None

    train_loader = DataLoader(
        train_dataset, batch_size=CONFIG["batch_size"],
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=CONFIG["num_workers"], pin_memory=torch.cuda.is_available(),
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=CONFIG["batch_size"], shuffle=False,
        num_workers=CONFIG["num_workers"], pin_memory=torch.cuda.is_available(),
    )

    return train_loader, valid_loader, train_sampler

def compute_pos_weight(train_loader: DataLoader, device: torch.device) -> torch.Tensor:
    num_classes = len(CONFIG["label_cols"])
    positives = np.zeros(num_classes, dtype=np.float64)
    total = 0
    for _, labels, *_ in train_loader:
        labels_np = labels.cpu().numpy()
        positives += labels_np.sum(axis=0)
        total += labels_np.shape[0]
    pos_weight = total / (np.clip(positives, 1.0, None) * num_classes)
    return torch.tensor(pos_weight, dtype=torch.float32, device=device)

_pos_weight_cache: Optional[torch.Tensor] = None

def _get_pos_weight(train_loader: DataLoader, device: torch.device) -> torch.Tensor:
    global _pos_weight_cache
    if _pos_weight_cache is None:
        _pos_weight_cache = compute_pos_weight(train_loader, device)
    return _pos_weight_cache

def build_model(net_type: Union[int, str], device: torch.device) -> nn.Module:
    class CXRModel(nn.Module):
        def __init__(self, backbone: nn.Module, num_features: int, num_classes: int):
            super().__init__()
            self.backbone = backbone
            self.dropout = nn.Dropout(CONFIG["dropout_rate"])
            self.head = nn.Linear(num_features, num_classes)

        def forward(self, x):
            x = x.repeat(1, 3, 1, 1)
            x = self.backbone(x)
            x = self.dropout(x)
            return self.head(x)

        def backbone_parameters(self):
            return self.backbone.parameters()

        def head_parameters(self):
            return self.head.parameters()

    net_key = str(net_type).lower().strip()

    if net_key in {"121", "densenet", "densenet121", "dense121"}:
        try:
            base_model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        except (AttributeError, TypeError):
            base_model = models.densenet121(pretrained=True)
        num_features = base_model.classifier.in_features
        base_model.classifier = nn.Identity()

    elif net_key in {"152", "resnet", "resnet152", "res152"}:
        try:
            base_model = models.resnet152(weights=models.ResNet152_Weights.DEFAULT)
        except (AttributeError, TypeError):
            base_model = models.resnet152(pretrained=True)
        num_features = base_model.fc.in_features
        base_model.fc = nn.Identity()

    elif net_key in {"50", "resnet50", "res50"}:
        try:
            base_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        except (AttributeError, TypeError):
            base_model = models.resnet50(pretrained=True)
        num_features = base_model.fc.in_features
        base_model.fc = nn.Identity()

    elif net_key in {"169", "densenet169", "dense169"}:
        try:
            base_model = models.densenet169(weights=models.DenseNet169_Weights.DEFAULT)
        except (AttributeError, TypeError):
            base_model = models.densenet169(pretrained=True)
        num_features = base_model.classifier.in_features
        base_model.classifier = nn.Identity()

    else:
        raise ValueError(
            "Unknown network type. Use 'densenet', 'resnet', 121, 152, 50, or 169. "
            f"Received: {net_type}"
        )

    return CXRModel(base_model, num_features, len(CONFIG["label_cols"])).to(device)

def compute_multilabel_metrics(
    labels: torch.Tensor,
    logits: torch.Tensor,
    label_cols: List[str],
    threshold: float = 0.5,
    masks: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Compute per-label and aggregate ROC-AUC / PR-AUC from raw logits.

    masks: optional (N, C) float array where 1 = label is known, 0 = uncertain.
           When provided, uncertain samples are excluded per-label from AUC.
    """
    y_true = labels.detach().cpu().numpy().astype(np.float32)
    y_score = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)
    y_pred = (y_score >= threshold).astype(np.float32)

    per_label = []
    roc_values = []
    pr_values = []

    for idx, label_name in enumerate(label_cols):
        if masks is not None:
            keep = masks[:, idx] == 1.0
            yt = y_true[keep, idx]
            ys = y_score[keep, idx]
        else:
            yt = y_true[:, idx]
            ys = y_score[:, idx]

        positives = int(yt.sum())
        negatives = int(len(yt) - positives)

        if len(np.unique(yt)) < 2:
            roc_auc = np.nan
            pr_auc = np.nan
        else:
            roc_auc = float(roc_auc_score(yt, ys))
            pr_auc = float(average_precision_score(yt, ys))
            roc_values.append(roc_auc)
            pr_values.append(pr_auc)

        per_label.append(
            {
                "label": label_name,
                "positives": positives,
                "negatives": negatives,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            }
        )

    if len(np.unique(y_true.ravel())) < 2:
        micro_roc_auc = np.nan
        micro_pr_auc = np.nan
    else:
        micro_roc_auc = float(roc_auc_score(y_true.ravel(), y_score.ravel()))
        micro_pr_auc = float(average_precision_score(y_true.ravel(), y_score.ravel()))

    return {
        "macro_roc_auc": float(np.nanmean(roc_values)) if roc_values else np.nan,
        "macro_pr_auc": float(np.nanmean(pr_values)) if pr_values else np.nan,
        "micro_roc_auc": micro_roc_auc,
        "micro_pr_auc": micro_pr_auc,
        "binary_accuracy": float((y_pred == y_true).mean()),
        "per_label": per_label,
    }

def train(model, train_loader, valid_loader, criterion, optimizer, scheduler, epochs, device, train_sampler=None):

    best_epoch = -1
    start_epoch = 1
    best_val_auc = -np.inf

    pretrain_path = CONFIG.get("pretrain_path")
    resume_path   = CONFIG.get("resume_path")
    best_path = os.path.join(CONFIG["models_dir"], f"best_{CONFIG['run_name']}.pt")
    last_path = os.path.join(CONFIG["models_dir"], f"last_{CONFIG['run_name']}.pt")

    if pretrain_path and not resume_path:
        if not os.path.exists(pretrain_path):
            raise FileNotFoundError(f"pretrain_path no existe: {pretrain_path}")
        ckpt = torch.load(pretrain_path, map_location=device)
        state = ckpt.get("model_state_dict", ckpt)
        _m = model.module if hasattr(model, "module") else model
        _m.load_state_dict(state, strict=False)
        if is_main():
            print(f"Loaded pretrained weights from {pretrain_path}")

    if resume_path:
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"resume_path no existe: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        _m = model.module if hasattr(model, "module") else model
        _m.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch  = checkpoint["epoch"] + 1
        best_val_auc = checkpoint["best_val_auc"]
        if is_main():
            print(f"Retomando desde época {start_epoch} | mejor AUC hasta ahora: {best_val_auc:.4f}")

    freeze_epochs = CONFIG.get("freeze_backbone_epochs", 0)
    if freeze_epochs > 0 and start_epoch <= freeze_epochs:
        _m = model.module if hasattr(model, "module") else model
        for param in _m.backbone.parameters():
            param.requires_grad = False

    for epoch in range(start_epoch, epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        if is_main():
            print(f"\n{'=' * 60}")
            print(f"{CONFIG['run_name']} | Epoch {epoch}/{epochs}")
            print(f"{'=' * 60}")

        if epoch == freeze_epochs + 1:
            _m = model.module if hasattr(model, "module") else model
            for param in _m.backbone.parameters():
                param.requires_grad = True

        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, desc="Training", disable=not is_main()):
            if len(batch) == 3:
                images, labels, mask = batch
                mask = mask.to(device, non_blocking=True)
            else:
                images, labels = batch
                mask = None
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()

            if CONFIG.get("mixup", False):
                lam = np.random.beta(0.4, 0.4)
                idx = torch.randperm(images.size(0))
                images = lam * images + (1 - lam) * images[idx]
                labels = lam * labels + (1 - lam) * labels[idx]
                if mask is not None:
                    mask = mask * mask[idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()

        train_loss /= max(1, len(train_loader))
        val_loss, val_metrics = evaluate(model, valid_loader, criterion, device)

        if is_main():
            print(f"Training loss:   {train_loss:.4f}")
            print(f"Validation loss: {val_loss:.4f}")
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
                roc_str = "nan" if np.isnan(roc) else f"{roc:.4f}"
                pr_str  = "nan" if np.isnan(pr)  else f"{pr:.4f}"
                print(
                    f"  {row['label']}: "
                    f"ROC-AUC={roc_str}, PR-AUC={pr_str}, "
                    f"pos={row['positives']}, neg={row['negatives']}"
                )

        scheduler.step()

        current_auc = val_metrics["macro_roc_auc"]
        if is_main():
            is_best = not np.isnan(current_auc) and current_auc > best_val_auc
            if is_best:
                best_val_auc = current_auc
                best_epoch   = epoch

            _m = model.module if hasattr(model, "module") else model
            ckpt = {
                "model_state_dict":     _m.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "run_name":             CONFIG["run_name"],
                "label_cols":           CONFIG["label_cols"],
                "config":               CONFIG,
                "val_metrics":          val_metrics,
                "epoch":                epoch,
                "best_val_auc":         best_val_auc,
            }
            torch.save(ckpt, last_path)

            if is_best:
                torch.save(ckpt, best_path)
                print(f"Saved best model to {best_path}")

    if is_main():
        print(f"\nBest validation ROC-AUC: {best_val_auc:.4f} at epoch {best_epoch}")

def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, Dict[str, object]]:
    model.eval()
    total_loss = 0.0
    collected_logits = []
    collected_labels = []
    collected_masks  = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="validation"):
            if len(batch) == 3:
                images, labels, mask = batch
                mask = mask.to(device, non_blocking=True)
            else:
                images, labels = batch
                mask = None
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()

            logits = model(images)
            loss = criterion(logits, labels, mask)

            total_loss += loss.item()
            collected_logits.append(logits.cpu())
            collected_labels.append(labels.cpu())
            if mask is not None:
                collected_masks.append(mask.cpu())

    avg_loss = total_loss / max(1, len(loader))
    all_logits = torch.cat(collected_logits, dim=0)
    all_labels = torch.cat(collected_labels, dim=0)
    all_masks  = torch.cat(collected_masks, dim=0).numpy() if collected_masks else None
    metrics = compute_multilabel_metrics(
        all_labels,
        all_logits,
        CONFIG["label_cols"],
        threshold=CONFIG["threshold"],
        masks=all_masks,
    )

    return avg_loss, metrics

def get_scheduler(optimizer):
    freeze_epochs = CONFIG.get("freeze_backbone_epochs", 0)
    warmup_epochs = CONFIG.get("warmup_epochs", 0)
    total_epochs = CONFIG["epochs"]

    if freeze_epochs + warmup_epochs >= total_epochs:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs,
            eta_min=CONFIG["learning_rate"] * 1e-3,
        )

    elif freeze_epochs > 0 and warmup_epochs > 0:
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                # 1) While backbone is frozen: keep LR at max LR.
                optim.lr_scheduler.ConstantLR(
                    optimizer,
                    factor=1.0,
                    total_iters=freeze_epochs,
                ),

                # 2) Right after unfreezing: warm up again.
                optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=0.1,
                    end_factor=1.0,
                    total_iters=warmup_epochs,
                ),

                # 3) Fine-tuning decay.
                optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, total_epochs - freeze_epochs - warmup_epochs),
                    eta_min=CONFIG["learning_rate"] * 1e-3,
                ),
            ],
            milestones=[
                freeze_epochs,
                freeze_epochs + warmup_epochs,
            ],
        )

    elif freeze_epochs > 0:
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                optim.lr_scheduler.ConstantLR(
                    optimizer,
                    factor=1.0,
                    total_iters=freeze_epochs,
                ),
                optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, total_epochs - freeze_epochs),
                    eta_min=CONFIG["learning_rate"] * 1e-3,
                ),
            ],
            milestones=[freeze_epochs],
        )

    elif warmup_epochs > 0:
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=0.1,
                    end_factor=1.0,
                    total_iters=warmup_epochs,
                ),
                optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, total_epochs - warmup_epochs),
                    eta_min=CONFIG["learning_rate"] * 1e-3,
                ),
            ],
            milestones=[warmup_epochs],
        )

    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs,
            eta_min=CONFIG["learning_rate"] * 1e-3,
        )
    return scheduler

class CustomBCEWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight=None, smoothing=0.1):
        super().__init__()
        self.pos_weight = pos_weight
        self.smoothing = smoothing

    def forward(self, logits, targets, mask=None):
        if self.smoothing > 0:
            targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none"
        )
        if mask is not None:
            return (loss * mask).sum() / mask.sum().clamp(min=1)
        return loss.mean()
    
def main():
    set_seed(CONFIG["seed"])

    use_ddp = "LOCAL_RANK" in os.environ
    if use_ddp:
        setup_distributed()
        rank       = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        device     = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, valid_loader, train_sampler = build_train_val_loaders(rank, world_size)

    model = build_model(CONFIG["model_name"], device)

    criterion = CustomBCEWithLogitsLoss(pos_weight=_get_pos_weight(train_loader, device))
    optimizer = optim.AdamW([
        {"params": model.backbone_parameters(), "lr": CONFIG["learning_rate"] * 0.1, "weight_decay": 0.0},
        {"params": model.head_parameters(),     "lr": CONFIG["learning_rate"], "weight_decay": CONFIG["weight_decay"]},
    ], betas=(0.95, 0.95))

    if use_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    scheduler = get_scheduler(optimizer)

    os.makedirs(CONFIG["models_dir"], exist_ok=True)
    train(model, train_loader, valid_loader, criterion, optimizer, scheduler,
          CONFIG["epochs"], device=device, train_sampler=train_sampler)

    if use_ddp:
        cleanup_distributed()


if __name__ == "__main__":
    main()