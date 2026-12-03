#!/usr/bin/env python3
"""
Generate the evaluation tables of borrador.tex (figure generators removed).
Each function is fully self-contained (imports + config inside).

Usage:
    python generate_paper_outputs.py [--out_dir paper_outputs] [--only name1 name2 ...]

Generators:
    table_mask_stats         – Group mask coverage statistics (CheXpert frontal set)
    table_cls_all            – Per-pathology ROC-AUC and PR-AUC on CheXpert Train/Val + VinDr-CXR
    table_cls_vit            – Per-pathology PR-AUC on CheXpert Val + VinDr-CXR, DeiT-Tiny BL vs. BL+AGM
    table_localization_all   – Localization at conf ≥0.8 and ≥0.9 (RMA, RRA, IoU@.10/.25/.50)
    table_localization_all_vit – Same, DeiT-Tiny BL vs. BL+AGM only (no ERSM rows)
    table_localization_all_vit_tex – LaTeX render of table_localization_all_vit
    table_ablation           – Ablation study (macro ROC-AUC + RMA + IoU@.25 at conf ≥0.8)
    table_compute            – Computational overhead
"""

from __future__ import annotations
import os
import traceback

from utils import *

# ═══════════════════════════════════════════════════════════════════
#  TABLE — Unified classification: CheXpert Train/Val + VinDr-CXR
#  Columns match table:cls_all in borrador.tex:
#    Pathology | CheXpert Train (ROC BL/Ours, PR BL/Ours)
#             | CheXpert Val   (ROC BL/Ours, PR BL/Ours)
#             | VinDr-CXR      (ROC BL/Ours, PR BL/Ours)
# ═══════════════════════════════════════════════════════════════════

def table_cls_all(out_dir: str) -> None:
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import v2 as transforms
    from gradcam import load_cxr_model
    from train_cnn import (
        evaluate, CustomBCEWithLogitsLoss, CONFIG,
    )
    from finetune_vindr import (
        build_vindr_df as build_df, VinDrDataset, _make_transforms, eval_auc, FT_CONFIG,
    )

    BASELINE_PT       = "models/best_densenet_baseline_v4.pt"
    ENHANCED_PT       = "models/best_densenet_enhanced_fullbackward_v4.pt"
    BASELINE_PT = "models/best_densenet_baseline_v4.pt"
    ENHANCED_PT = "models/best_densenet_enhanced_fullbackward_v4.pt"
    LABEL_COLS        = CONFIG["label_cols"]

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = CustomBCEWithLogitsLoss()

    bl        = load_cxr_model(BASELINE_PT,       device, "train_cnn")
    our       = load_cxr_model(ENHANCED_PT,       device, "train_cnn")
    bl  = load_cxr_model(BASELINE_PT, device, "train_cnn")
    our = load_cxr_model(ENHANCED_PT, device, "train_cnn")

    # ------------------------------------------------------------------ #
    #  CheXpert — build eval loaders without augmentation                 #
    # ------------------------------------------------------------------ #
    class _CheXpertDataset(Dataset):
        def __init__(self, df, transform):
            self.df         = df.reset_index(drop=True)
            self.transform  = transform
            self.label_cols = CONFIG["label_cols"]
            self.mask_cols  = [f"__mask_{c}" for c in self.label_cols]

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row    = self.df.iloc[idx]
            image  = Image.open(row[CONFIG["image_col"]]).convert("L")
            image  = self.transform(image)
            labels = torch.from_numpy(row[self.label_cols].values.astype(np.float32))
            mask   = torch.from_numpy(row[self.mask_cols].values.astype(np.float32))
            return image, labels, mask

    eval_transforms = transforms.Compose([
        transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.449], std=[0.226]),
    ])

    # --- Train split ---
    train_df = pd.read_csv(CONFIG["train_csv_path"]).copy()
    train_df[CONFIG["image_col"]] = train_df[CONFIG["image_col"]].apply(
        lambda p: os.path.join(CONFIG["base_dir"], p)
    )
    if "Frontal/Lateral" in train_df.columns:
        train_df = train_df[train_df["Frontal/Lateral"] == "Frontal"].copy()
    train_df = train_df.dropna(subset=LABEL_COLS, how="all").copy()
    if "No Finding" in train_df.columns:
        no_finding_mask = train_df["No Finding"] == 1.0
        train_df.loc[no_finding_mask, LABEL_COLS] = 0.0
    U_ONES = set(CONFIG.get("u_ones_labels", []))
    for col in LABEL_COLS:
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
        train_df[f"__mask_{col}"] = ((train_df[col] != -1) & train_df[col].notna()).astype(np.float32)
        train_df[col] = train_df[col].replace(-1, 1 if col in U_ONES else 0).fillna(0).astype(np.float32)
    train_df = train_df.reset_index(drop=True)

    # --- Val split ---
    valid_df = pd.read_csv(CONFIG["val_csv_path"]).copy()
    valid_df[CONFIG["image_col"]] = valid_df[CONFIG["image_col"]].apply(
        lambda p: os.path.join(CONFIG["base_dir"], p)
    )
    if "Frontal/Lateral" in valid_df.columns:
        valid_df = valid_df[valid_df["Frontal/Lateral"] == "Frontal"].copy()
    valid_df = valid_df.dropna(subset=LABEL_COLS, how="all").copy()
    for col in LABEL_COLS:
        valid_df[col] = pd.to_numeric(valid_df[col], errors="coerce")
        valid_df[f"__mask_{col}"] = 1.0
        valid_df[col] = valid_df[col].replace(-1, 0).fillna(0).astype(np.float32)
    valid_df = valid_df.reset_index(drop=True)

    _cx_kwargs = dict(
        batch_size=CONFIG["batch_size"], num_workers=CONFIG["num_workers"],
        pin_memory=torch.cuda.is_available(), shuffle=False,
    )
    train_loader = DataLoader(_CheXpertDataset(train_df, eval_transforms), **_cx_kwargs)
    val_loader   = DataLoader(_CheXpertDataset(valid_df, eval_transforms), **_cx_kwargs)

    print("[CheXpert_Train] baseline...")
    _, tr_bl  = evaluate(bl,  train_loader, criterion, device)
    print("[CheXpert_Train] ours...")
    _, tr_our = evaluate(our, train_loader, criterion, device)

    print("[CheXpert_Val] baseline...")
    _, vl_bl  = evaluate(bl,  val_loader, criterion, device)
    print("[CheXpert_Val] ours...")
    _, vl_our = evaluate(our, val_loader, criterion, device)

    # ------------------------------------------------------------------ #
    #  VinDr — separate train / val splits, no augmentation               #
    # ------------------------------------------------------------------ #
    sz      = FT_CONFIG["image_size"]
    mean    = FT_CONFIG["vindr_mean"]
    std     = FT_CONFIG["vindr_std"]
    eval_tf = _make_transforms(sz, mean, std, augment=False)

    vd_train_df = build_df(FT_CONFIG["train_csv"], FT_CONFIG["vindr_img_dir"])
    vd_val_df   = build_df(FT_CONFIG["val_csv"],   FT_CONFIG["vindr_img_dir"])

    _vd_kwargs = dict(
        batch_size=FT_CONFIG["batch_size"], num_workers=FT_CONFIG["num_workers"],
        pin_memory=torch.cuda.is_available(), shuffle=False,
    )
    vd_train_loader = DataLoader(VinDrDataset(vd_train_df, eval_tf), **_vd_kwargs)
    vd_val_loader   = DataLoader(VinDrDataset(vd_val_df,   eval_tf), **_vd_kwargs)

    print("[VinDr_Train] baseline...")
    vd_tr_bl  = eval_auc(bl,  vd_train_loader, device)
    print("[VinDr_Train] ours...")
    vd_tr_our = eval_auc(our, vd_train_loader, device)
    print("[VinDr_Val] baseline...")
    vd_vl_bl  = eval_auc(bl,  vd_val_loader,   device)
    print("[VinDr_Val] ours...")
    vd_vl_our = eval_auc(our, vd_val_loader,   device)

    def _fmt(v):
        return "nan" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{v:.4f}"

    rows = []
    for col in LABEL_COLS:
        pl_tr_bl  = next(r for r in tr_bl["per_label"]  if r["label"] == col)
        pl_tr_our = next(r for r in tr_our["per_label"] if r["label"] == col)
        pl_vl_bl  = next(r for r in vl_bl["per_label"]  if r["label"] == col)
        pl_vl_our = next(r for r in vl_our["per_label"] if r["label"] == col)

        rows.append({
            "Pathology":               col,
            "CheXpert_Train_ROC_BL":   _fmt(pl_tr_bl["roc_auc"]),
            "CheXpert_Train_ROC_Ours": _fmt(pl_tr_our["roc_auc"]),
            "CheXpert_Train_PR_BL":    _fmt(pl_tr_bl["pr_auc"]),
            "CheXpert_Train_PR_Ours":  _fmt(pl_tr_our["pr_auc"]),
            "CheXpert_Val_ROC_BL":     _fmt(pl_vl_bl["roc_auc"]),
            "CheXpert_Val_ROC_Ours":   _fmt(pl_vl_our["roc_auc"]),
            "CheXpert_Val_PR_BL":      _fmt(pl_vl_bl["pr_auc"]),
            "CheXpert_Val_PR_Ours":    _fmt(pl_vl_our["pr_auc"]),
            "VinDr_Train_ROC_BL":      _fmt(vd_tr_bl[col]),
            "VinDr_Train_ROC_Ours":    _fmt(vd_tr_our[col]),
            "VinDr_Train_PR_BL":       _fmt(vd_tr_bl[f"{col}_pr"]),
            "VinDr_Train_PR_Ours":     _fmt(vd_tr_our[f"{col}_pr"]),
            "VinDr_Val_ROC_BL":        _fmt(vd_vl_bl[col]),
            "VinDr_Val_ROC_Ours":      _fmt(vd_vl_our[col]),
            "VinDr_Val_PR_BL":         _fmt(vd_vl_bl[f"{col}_pr"]),
            "VinDr_Val_PR_Ours":       _fmt(vd_vl_our[f"{col}_pr"]),
        })

    rows.append({
        "Pathology":               "Macro avg.",
        "CheXpert_Train_ROC_BL":   _fmt(tr_bl["macro_roc_auc"]),
        "CheXpert_Train_ROC_Ours": _fmt(tr_our["macro_roc_auc"]),
        "CheXpert_Train_PR_BL":    _fmt(tr_bl["macro_pr_auc"]),
        "CheXpert_Train_PR_Ours":  _fmt(tr_our["macro_pr_auc"]),
        "CheXpert_Val_ROC_BL":     _fmt(vl_bl["macro_roc_auc"]),
        "CheXpert_Val_ROC_Ours":   _fmt(vl_our["macro_roc_auc"]),
        "CheXpert_Val_PR_BL":      _fmt(vl_bl["macro_pr_auc"]),
        "CheXpert_Val_PR_Ours":    _fmt(vl_our["macro_pr_auc"]),
        "VinDr_Train_ROC_BL":      _fmt(vd_tr_bl["macro"]),
        "VinDr_Train_ROC_Ours":    _fmt(vd_tr_our["macro"]),
        "VinDr_Train_PR_BL":       _fmt(vd_tr_bl["macro_pr"]),
        "VinDr_Train_PR_Ours":     _fmt(vd_tr_our["macro_pr"]),
        "VinDr_Val_ROC_BL":        _fmt(vd_vl_bl["macro"]),
        "VinDr_Val_ROC_Ours":      _fmt(vd_vl_our["macro"]),
        "VinDr_Val_PR_BL":         _fmt(vd_vl_bl["macro_pr"]),
        "VinDr_Val_PR_Ours":       _fmt(vd_vl_our["macro_pr"]),
    })

    result = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    result.to_csv(os.path.join(out_dir, "table_cls_all.csv"), index=False)
    print(result.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════
#  TABLE — Unified classification: CheXpert Train/Val + VinDr-CXR
#  Columns match table:cls_all in borrador.tex:
#    Pathology | CheXpert Train (ROC BL/Ours, PR BL/Ours)
#             | CheXpert Val   (ROC BL/Ours, PR BL/Ours)
#             | VinDr-CXR      (ROC BL/Ours, PR BL/Ours)
# ═══════════════════════════════════════════════════════════════════

def table_cls_sub(out_dir: str) -> None:
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from gradcam import load_cxr_model
    from train_cnn import (
        build_train_val_loaders, evaluate, CustomBCEWithLogitsLoss, CONFIG,
    )
    from finetune_vindr import (
        build_vindr_df as build_df, VinDrDataset, _make_transforms, eval_auc, FT_CONFIG,
    )

    VINDR_CSV         = "/scratch/VinDr/train.csv"
    VINDR_IMG_DIR     = "/scratch/VinDr/train"
    BASELINE_PT       = "models/best_densenet_baseline_v4.pt"
    ENHANCED_PT       = "models/best_densenet_enhanced_fullbackward_v4.pt"
    BASELINE_PT = "models/best_densenet_baseline_v4.pt"
    ENHANCED_PT = "models/best_densenet_enhanced_fullbackward_v4.pt"
    LABEL_COLS        = CONFIG["label_cols"]

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = CustomBCEWithLogitsLoss()

    bl        = load_cxr_model(BASELINE_PT,       device, "train_cnn")
    our       = load_cxr_model(ENHANCED_PT,       device, "train_cnn")
    bl  = load_cxr_model(BASELINE_PT, device, "train_cnn")
    our = load_cxr_model(ENHANCED_PT, device, "train_cnn")

    # CheXpert val — reuse the same val loader as training
    _, val_loader, _ = build_train_val_loaders()

    print("[CheXpert_Val] baseline...")
    _, vl_bl  = evaluate(bl,  val_loader, criterion, device)
    print("[CheXpert_Val] ours...")
    _, vl_our = evaluate(our, val_loader, criterion, device)

    # VinDr — reuse build_df + VinDrDataset + _make_transforms from finetune
    sz   = FT_CONFIG["image_size"]
    mean = FT_CONFIG["vindr_mean"]
    std  = FT_CONFIG["vindr_std"]
    vindr_df     = build_df(VINDR_CSV, VINDR_IMG_DIR)
    vindr_ds     = VinDrDataset(vindr_df, _make_transforms(sz, mean, std, augment=False))
    vindr_loader = DataLoader(
        vindr_ds,
        batch_size=FT_CONFIG["batch_size"],
        shuffle=False,
        num_workers=FT_CONFIG["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    print("[VinDr] baseline...")
    vd_bl  = eval_auc(bl,  vindr_loader, device)
    print("[VinDr] ours...")
    vd_our = eval_auc(our, vindr_loader, device)

    def _fmt(v):
        return "nan" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{v:.4f}"

    rows = []
    for col in LABEL_COLS:
        pl_vl_bl  = next(r for r in vl_bl["per_label"]  if r["label"] == col)
        pl_vl_our = next(r for r in vl_our["per_label"] if r["label"] == col)

        rows.append({
            "Pathology":             col,
            "CheXpert_Val_ROC_BL":   _fmt(pl_vl_bl["roc_auc"]),
            "CheXpert_Val_ROC_Ours": _fmt(pl_vl_our["roc_auc"]),
            "CheXpert_Val_PR_BL":    _fmt(pl_vl_bl["pr_auc"]),
            "CheXpert_Val_PR_Ours":  _fmt(pl_vl_our["pr_auc"]),
            "VinDr_ROC_BL":          _fmt(vd_bl[col]),
            "VinDr_ROC_Ours":        _fmt(vd_our[col]),
            "VinDr_PR_BL":           _fmt(vd_bl[f"{col}_pr"]),
            "VinDr_PR_Ours":         _fmt(vd_our[f"{col}_pr"]),
        })

    rows.append({
        "Pathology":             "Macro avg.",
        "CheXpert_Val_ROC_BL":   _fmt(vl_bl["macro_roc_auc"]),
        "CheXpert_Val_ROC_Ours": _fmt(vl_our["macro_roc_auc"]),
        "CheXpert_Val_PR_BL":    _fmt(vl_bl["macro_pr_auc"]),
        "CheXpert_Val_PR_Ours":  _fmt(vl_our["macro_pr_auc"]),
        "VinDr_ROC_BL":          _fmt(vd_bl["macro"]),
        "VinDr_ROC_Ours":        _fmt(vd_our["macro"]),
        "VinDr_PR_BL":           _fmt(vd_bl["macro_pr"]),
        "VinDr_PR_Ours":         _fmt(vd_our["macro_pr"]),
    })

    result = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    result.to_csv(os.path.join(out_dir, "table_cls_all.csv"), index=False)
    print(result.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════
#  TABLE — ViT classification: CheXpert Val, PR-AUC only
#  DeiT-Tiny baseline (train_vit.py) vs. DeiT-Tiny + AGM (train_vit_agm.py).
#  Mirrors table_cls_sub, restricted to CheXpert Val / PR-AUC as requested.
# ═══════════════════════════════════════════════════════════════════

def table_cls_vit(out_dir: str) -> None:
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import v2 as transforms
    from gradcam import load_cxr_model
    from train_vit import evaluate, CustomBCEWithLogitsLoss, CONFIG

    BASELINE_PT = "models/best_deit_tiny_baseline_v1.pt"
    ENHANCED_PT = "models/best_deit_tiny_enhanced_fullbackward_v1.pt"
    LABEL_COLS  = CONFIG["label_cols"]

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = CustomBCEWithLogitsLoss()

    bl  = load_cxr_model(BASELINE_PT, device, "train_vit")
    our = load_cxr_model(ENHANCED_PT, device, "train_vit")

    # ------------------------------------------------------------------ #
    #  CheXpert — build eval loaders without augmentation                 #
    #  (mirrors table_cls_all's CheXpert block, CNN version, exactly)     #
    # ------------------------------------------------------------------ #
    class _CheXpertDataset(Dataset):
        def __init__(self, df, transform):
            self.df         = df.reset_index(drop=True)
            self.transform  = transform
            self.label_cols = CONFIG["label_cols"]
            self.mask_cols  = [f"__mask_{c}" for c in self.label_cols]

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row    = self.df.iloc[idx]
            image  = Image.open(row[CONFIG["image_col"]]).convert("L")
            image  = self.transform(image)
            labels = torch.from_numpy(row[self.label_cols].values.astype(np.float32))
            mask   = torch.from_numpy(row[self.mask_cols].values.astype(np.float32))
            return image, labels, mask

    eval_transforms = transforms.Compose([
        transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.449], std=[0.226]),
    ])

    # --- Train split ---
    train_df = pd.read_csv(CONFIG["train_csv_path"]).copy()
    train_df[CONFIG["image_col"]] = train_df[CONFIG["image_col"]].apply(
        lambda p: os.path.join(CONFIG["base_dir"], p)
    )
    if "Frontal/Lateral" in train_df.columns:
        train_df = train_df[train_df["Frontal/Lateral"] == "Frontal"].copy()
    train_df = train_df.dropna(subset=LABEL_COLS, how="all").copy()
    if "No Finding" in train_df.columns:
        no_finding_mask = train_df["No Finding"] == 1.0
        train_df.loc[no_finding_mask, LABEL_COLS] = 0.0
    U_ONES = set(CONFIG.get("u_ones_labels", []))
    for col in LABEL_COLS:
        train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
        train_df[f"__mask_{col}"] = ((train_df[col] != -1) & train_df[col].notna()).astype(np.float32)
        train_df[col] = train_df[col].replace(-1, 1 if col in U_ONES else 0).fillna(0).astype(np.float32)
    train_df = train_df.reset_index(drop=True)

    # --- Val split ---
    valid_df = pd.read_csv(CONFIG["val_csv_path"]).copy()
    valid_df[CONFIG["image_col"]] = valid_df[CONFIG["image_col"]].apply(
        lambda p: os.path.join(CONFIG["base_dir"], p)
    )
    if "Frontal/Lateral" in valid_df.columns:
        valid_df = valid_df[valid_df["Frontal/Lateral"] == "Frontal"].copy()
    valid_df = valid_df.dropna(subset=LABEL_COLS, how="all").copy()
    for col in LABEL_COLS:
        valid_df[col] = pd.to_numeric(valid_df[col], errors="coerce")
        valid_df[f"__mask_{col}"] = 1.0
        valid_df[col] = valid_df[col].replace(-1, 0).fillna(0).astype(np.float32)
    valid_df = valid_df.reset_index(drop=True)

    _cx_kwargs = dict(
        batch_size=CONFIG["batch_size"], num_workers=CONFIG["num_workers"],
        pin_memory=torch.cuda.is_available(), shuffle=False,
    )
    train_loader = DataLoader(_CheXpertDataset(train_df, eval_transforms), **_cx_kwargs)
    val_loader   = DataLoader(_CheXpertDataset(valid_df, eval_transforms), **_cx_kwargs)

    print("[CheXpert_Train] baseline...")
    _, tr_bl  = evaluate(bl,  train_loader, criterion, device)
    print("[CheXpert_Train] ours (AGM)...")
    _, tr_our = evaluate(our, train_loader, criterion, device)

    print("[CheXpert_Val] baseline...")
    _, vl_bl  = evaluate(bl,  val_loader, criterion, device)
    print("[CheXpert_Val] ours (AGM)...")
    _, vl_our = evaluate(our, val_loader, criterion, device)

    def _fmt(v):
        return "nan" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{v:.4f}"

    rows = []
    for col in LABEL_COLS:
        pl_tr_bl  = next(r for r in tr_bl["per_label"]  if r["label"] == col)
        pl_tr_our = next(r for r in tr_our["per_label"] if r["label"] == col)
        pl_vl_bl  = next(r for r in vl_bl["per_label"]  if r["label"] == col)
        pl_vl_our = next(r for r in vl_our["per_label"] if r["label"] == col)

        rows.append({
            "Pathology":               col,
            "CheXpert_Train_ROC_BL":   _fmt(pl_tr_bl["roc_auc"]),
            "CheXpert_Train_ROC_Ours": _fmt(pl_tr_our["roc_auc"]),
            "CheXpert_Train_PR_BL":    _fmt(pl_tr_bl["pr_auc"]),
            "CheXpert_Train_PR_Ours":  _fmt(pl_tr_our["pr_auc"]),
            "CheXpert_Val_ROC_BL":     _fmt(pl_vl_bl["roc_auc"]),
            "CheXpert_Val_ROC_Ours":   _fmt(pl_vl_our["roc_auc"]),
            "CheXpert_Val_PR_BL":      _fmt(pl_vl_bl["pr_auc"]),
            "CheXpert_Val_PR_Ours":    _fmt(pl_vl_our["pr_auc"]),
        })

    rows.append({
        "Pathology":               "Macro avg.",
        "CheXpert_Train_ROC_BL":   _fmt(tr_bl["macro_roc_auc"]),
        "CheXpert_Train_ROC_Ours": _fmt(tr_our["macro_roc_auc"]),
        "CheXpert_Train_PR_BL":    _fmt(tr_bl["macro_pr_auc"]),
        "CheXpert_Train_PR_Ours":  _fmt(tr_our["macro_pr_auc"]),
        "CheXpert_Val_ROC_BL":     _fmt(vl_bl["macro_roc_auc"]),
        "CheXpert_Val_ROC_Ours":   _fmt(vl_our["macro_roc_auc"]),
        "CheXpert_Val_PR_BL":      _fmt(vl_bl["macro_pr_auc"]),
        "CheXpert_Val_PR_Ours":    _fmt(vl_our["macro_pr_auc"]),
    })

    result = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    result.to_csv(os.path.join(out_dir, "table_cls_vit.csv"), index=False)
    print(result.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════
#  TABLE — Localization at conf ≥0.8 and ≥0.9 (unified)
#  Metrics: RMA, RRA, IoU@.10, IoU@.25, IoU@.50
#  Matches table:localization_all in borrador.tex
# ═══════════════════════════════════════════════════════════════════

def table_localization_all(out_dir: str) -> None:
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from tqdm import tqdm
    from gradcam import GradCAM, get_target_layer, load_cxr_model
    from ersm import apply_ersm, intersect_cam_with_mask

    VINDR_CSV     = "/scratch/VinDr/train.csv"
    VINDR_IMG_DIR = "/scratch/VinDr/train"
    BASELINE_PT   = "models/best_densenet_baseline_v4.pt"
    ENHANCED_PT   = "models/best_densenet_enhanced_fullbackward_v4_enhanced.pt"
    IMAGE_SIZE    = 320
    RADIOLOGISTS  = ("R8", "R9", "R10")
    THRESHOLDS    = (0.8, 0.9)
    LABEL_COLS = [
        "Cardiomegaly", "Lung Opacity", "Consolidation",
        "Atelectasis", "Pneumothorax", "Pleural Effusion",
    ]
    VINDR_MAP = {
        "atelectasis": "Atelectasis", "cardiomegaly": "Cardiomegaly",
        "consolidation": "Consolidation", "lung opacity": "Lung Opacity",
        "pleural effusion": "Pleural Effusion", "pneumothorax": "Pneumothorax",
    }
    METHOD_ORDER = ["Grad-CAM (BL)", "Grad-CAM+ERSM", "ERSM mask", "Grad-CAM (Ours)"]

    # ── localization metrics ────────────────────────────────────────
    def _rma(cam, gt):
        t = float(cam.sum())
        return float((cam * gt).sum() / t) if t > 1e-8 else 0.0

    def _rra(cam, gt):
        K = int(gt.sum())
        if K == 0:
            return 0.0
        top_k = np.argsort(cam.flatten())[-K:]
        return float(gt.flatten()[top_k].sum() / K)

    def _iou_at(cam, gt, tau):
        pred = (cam >= tau).astype(np.float32)
        tp = float((pred * gt).sum())
        fp = float((pred * (1 - gt)).sum())
        fn = float(((1 - pred) * gt).sum())
        return tp / (tp + fp + fn + 1e-8)

    def _load_np(iid):
        for ext in (".jpg", ".jpeg", ".png", ".dicom", ".dcm"):
            p = os.path.join(VINDR_IMG_DIR, iid + ext)
            if not os.path.exists(p):
                continue
            if ext in (".dicom", ".dcm"):
                try:
                    import pydicom
                    ds  = pydicom.dcmread(p)
                    arr = ds.pixel_array.astype(np.float32)
                    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
                    pil = Image.fromarray(arr.astype(np.uint8)).convert("L")
                except Exception:
                    continue
            else:
                try:
                    pil = Image.open(p).convert("L")
                except Exception:
                    continue
            return np.array(pil.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR),
                            dtype=np.uint8)
        return None

    def _gt_mask(ann_rows, orig_w, orig_h):
        m = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        for _, r in ann_rows.iterrows():
            x1 = max(0, int(r["x_min"] / orig_w * IMAGE_SIZE))
            y1 = max(0, int(r["y_min"] / orig_h * IMAGE_SIZE))
            x2 = min(IMAGE_SIZE, int(r["x_max"] / orig_w * IMAGE_SIZE))
            y2 = min(IMAGE_SIZE, int(r["y_max"] / orig_h * IMAGE_SIZE))
            m[y1:y2, x1:x2] = 1.0
        return m

    # ── load data + models ──────────────────────────────────────────
    ann_df = pd.read_csv(VINDR_CSV)
    ann_df["_cls"] = ann_df["class_name"].str.lower().str.strip()
    ann_df = ann_df[ann_df["_cls"].isin(VINDR_MAP)].copy()
    ann_df["chexpert_label"] = ann_df["_cls"].map(VINDR_MAP)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bl  = load_cxr_model(BASELINE_PT, device, "train_cnn")
    our = load_cxr_model(ENHANCED_PT, device, "train_cnn")
    gc_bl  = GradCAM(bl,  get_target_layer(bl,  "densenet"))
    gc_our = GradCAM(our, get_target_layer(our, "densenet"))

    # ── precompute Ours model scores (unified threshold filter) ────────
    print("Precomputing Ours model scores for threshold filtering...")
    our_scores = {}
    for iid in tqdm(ann_df["image_id"].unique(), desc="Scores", leave=False):
        img_np = _load_np(iid)
        if img_np is None:
            continue
        img_t = torch.from_numpy((img_np.astype(np.float32) / 255.0 - 0.4987) / 0.1970).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            p_our = our(img_t).sigmoid().cpu().numpy()[0]
        our_scores[iid] = {col: float(p_our[i]) for i, col in enumerate(LABEL_COLS)}

    # ── compute per-(image, pathology, method, radiologist) metrics ─
    print("Computing localization metrics...")
    all_records = []

    for label in LABEL_COLS:
        label_ann = ann_df[ann_df["chexpert_label"] == label]
        cls_idx   = LABEL_COLS.index(label)

        for iid in tqdm(label_ann["image_id"].unique(), desc=label, leave=False):
            img_np = _load_np(iid)
            if img_np is None:
                continue
            img_t = torch.from_numpy((img_np.astype(np.float32) / 255.0 - 0.4987) / 0.1970).unsqueeze(0).unsqueeze(0).to(device)

            # Grad-CAM heatmaps
            cam_bl = cv2.resize(gc_bl.generate(img_t, cls_idx), (IMAGE_SIZE, IMAGE_SIZE))
            if cam_bl.max() > 0: cam_bl /= cam_bl.max()

            cam_our = cv2.resize(gc_our.generate(img_t, cls_idx), (IMAGE_SIZE, IMAGE_SIZE))
            if cam_our.max() > 0: cam_our /= cam_our.max()

            # ERSM post-hoc and mask
            ersm_m = apply_ersm(img_np, label)
            if ersm_m is not None:
                cam_ersm = intersect_cam_with_mask(cam_bl, ersm_m)
                if cam_ersm is None:
                    cam_ersm = cam_bl
                elif cam_ersm.max() > 0:
                    cam_ersm /= cam_ersm.max()
                ersm_only = np.array(ersm_m, dtype=np.float32)
                if ersm_only.shape != (IMAGE_SIZE, IMAGE_SIZE):
                    ersm_only = cv2.resize(ersm_only, (IMAGE_SIZE, IMAGE_SIZE))
            else:
                cam_ersm  = cam_bl
                ersm_only = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)

            prob_our = our_scores.get(iid, {}).get(label, 0.0)

            methods = [
                ("Grad-CAM (BL)",   cam_bl),
                ("Grad-CAM+ERSM",   cam_ersm),
                ("ERSM mask",       ersm_only),
                ("Grad-CAM (Ours)", cam_our),
            ]

            img_ann = label_ann[label_ann["image_id"] == iid]
            orig_w = int(img_ann["orig_width"].iloc[0])  if "orig_width"  in img_ann.columns else IMAGE_SIZE
            orig_h = int(img_ann["orig_height"].iloc[0]) if "orig_height" in img_ann.columns else IMAGE_SIZE

            for rad in RADIOLOGISTS:
                sub = img_ann[img_ann["rad_id"] == rad]
                if len(sub) == 0:
                    continue
                gt = _gt_mask(sub, orig_w, orig_h)
                if gt.sum() == 0:
                    continue

                for method_name, cam in methods:
                    all_records.append({
                        "iid":       iid,
                        "split":     "train",
                        "method":    method_name,
                        "pathology": label,
                        "rad":       rad,
                        "prob_our":  prob_our,  # unified filter: Ours confidence on same image
                        "rma":       _rma(cam, gt),
                        "rra":       _rra(cam, gt),
                        "iou10":     _iou_at(cam, gt, 0.10),
                        "iou25":     _iou_at(cam, gt, 0.25),
                        "iou50":     _iou_at(cam, gt, 0.50),
                    })

    del gc_bl, gc_our

    df = pd.DataFrame(all_records)
    metric_cols = ["rma", "rra", "iou10", "iou25", "iou50"]

    # ── aggregate: for each (split, pathology, method, threshold) ────
    # All methods are filtered by the *Ours* model's confidence on the same image,
    # so every method is evaluated on the same image subset.
    # Two-level average: mean per radiologist first, then mean across radiologists.
    os.makedirs(out_dir, exist_ok=True)
    output_rows = []
    for label in LABEL_COLS:
        for method in METHOD_ORDER:
            row = {"Pathology": label, "Method": method}
            for thr in THRESHOLDS:
                tkey = f"thr{int(thr*10)}"
                sub = df[(df["pathology"] == label) & (df["method"] == method)]
                sub = sub[sub["prob_our"] >= thr]
                if len(sub) == 0:
                    for m in metric_cols:
                        row[f"{tkey}_{m}"] = "—"
                else:
                    rad_means = sub.groupby("rad")[metric_cols].mean()
                    agg = rad_means.mean()
                    for m in metric_cols:
                        row[f"{tkey}_{m}"] = f"{agg[m]:.4f}"
            output_rows.append(row)

        result = pd.DataFrame(output_rows)
        csv_name = f"table_localization_all.csv"
        result.to_csv(os.path.join(out_dir, csv_name), index=False)
        print(f"\n[Saved] {csv_name} ({len(result)} rows)")
        print(result.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════
#  TABLE — Localization at conf ≥0.8 and ≥0.9, Vision Transformer
#  Metrics: RMA, RRA, IoU@.10/.25/.50. Same four methods as the CNN table
#  (Baseline, ERSM mask, Grad-CAM+ERSM, EAGLE), DeiT-Tiny Baseline vs. AGM.
# ═══════════════════════════════════════════════════════════════════

def table_localization_all_vit(out_dir: str) -> None:
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from tqdm import tqdm
    from gradcam import ViTGradCAM, get_target_layer, get_patch_grid, get_num_prefix_tokens, load_cxr_model
    from ersm import apply_ersm, intersect_cam_with_mask

    VINDR_CSV     = "/scratch/VinDr/train.csv"
    VINDR_IMG_DIR = "/scratch/VinDr/train"
    BASELINE_PT   = "models/best_deit_tiny_baseline_v1.pt"
    ENHANCED_PT   = "models/best_deit_tiny_enhanced_fullbackward_v1.pt"
    # ViT's patch16 positional embeddings are fixed to 224x224 (14x14
    # patches); unlike the CNN table's 320, this cannot be changed without
    # breaking the model's fixed patch grid.
    IMAGE_SIZE    = 224
    RADIOLOGISTS  = ("R8", "R9", "R10")
    THRESHOLDS    = (0.8, 0.9)
    LABEL_COLS = [
        "Cardiomegaly", "Lung Opacity", "Consolidation",
        "Atelectasis", "Pneumothorax", "Pleural Effusion",
    ]
    VINDR_MAP = {
        "atelectasis": "Atelectasis", "cardiomegaly": "Cardiomegaly",
        "consolidation": "Consolidation", "lung opacity": "Lung Opacity",
        "pleural effusion": "Pleural Effusion", "pneumothorax": "Pneumothorax",
    }
    # Same four method labels as table_localization_all (CNN): Baseline,
    # ERSM-Phase~1 ("ERSM mask" — the raw ERSM anatomical mask alone, no
    # classifier or Grad-CAM involved, hence backbone-independent in
    # principle; recomputed here at ViT's 224 resolution rather than
    # reused from the CNN table's 320 run), Grad-CAM+ERSM (post-hoc
    # correction of the baseline's Grad-CAM), and EAGLE (AGM-trained
    # model's own Grad-CAM, no post-hoc correction).
    METHOD_ORDER = ["Grad-CAM (BL)", "Grad-CAM+ERSM", "ERSM mask", "Grad-CAM (Ours)"]

    # ── localization metrics (identical to table_localization_all) ──
    def _rma(cam, gt):
        t = float(cam.sum())
        return float((cam * gt).sum() / t) if t > 1e-8 else 0.0

    def _rra(cam, gt):
        K = int(gt.sum())
        if K == 0:
            return 0.0
        top_k = np.argsort(cam.flatten())[-K:]
        return float(gt.flatten()[top_k].sum() / K)

    def _iou_at(cam, gt, tau):
        pred = (cam >= tau).astype(np.float32)
        tp = float((pred * gt).sum())
        fp = float((pred * (1 - gt)).sum())
        fn = float(((1 - pred) * gt).sum())
        return tp / (tp + fp + fn + 1e-8)

    def _load_np(iid):
        for ext in (".jpg", ".jpeg", ".png", ".dicom", ".dcm"):
            p = os.path.join(VINDR_IMG_DIR, iid + ext)
            if not os.path.exists(p):
                continue
            if ext in (".dicom", ".dcm"):
                try:
                    import pydicom
                    ds  = pydicom.dcmread(p)
                    arr = ds.pixel_array.astype(np.float32)
                    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
                    pil = Image.fromarray(arr.astype(np.uint8)).convert("L")
                except Exception:
                    continue
            else:
                try:
                    pil = Image.open(p).convert("L")
                except Exception:
                    continue
            return np.array(pil.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR),
                            dtype=np.uint8)
        return None

    def _gt_mask(ann_rows, orig_w, orig_h):
        m = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        for _, r in ann_rows.iterrows():
            x1 = max(0, int(r["x_min"] / orig_w * IMAGE_SIZE))
            y1 = max(0, int(r["y_min"] / orig_h * IMAGE_SIZE))
            x2 = min(IMAGE_SIZE, int(r["x_max"] / orig_w * IMAGE_SIZE))
            y2 = min(IMAGE_SIZE, int(r["y_max"] / orig_h * IMAGE_SIZE))
            m[y1:y2, x1:x2] = 1.0
        return m

    # ── load data + models ──────────────────────────────────────────
    ann_df = pd.read_csv(VINDR_CSV)
    ann_df["_cls"] = ann_df["class_name"].str.lower().str.strip()
    ann_df = ann_df[ann_df["_cls"].isin(VINDR_MAP)].copy()
    ann_df["chexpert_label"] = ann_df["_cls"].map(VINDR_MAP)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bl  = load_cxr_model(BASELINE_PT, device, "train_vit")
    our = load_cxr_model(ENHANCED_PT, device, "train_vit")
    grid_size  = get_patch_grid(bl)
    num_prefix = get_num_prefix_tokens(bl)
    gc_bl  = ViTGradCAM(bl,  get_target_layer(bl,  "deit_tiny"), grid_size, num_prefix)
    gc_our = ViTGradCAM(our, get_target_layer(our, "deit_tiny"), grid_size, num_prefix)

    # ── precompute Ours model scores (unified threshold filter) ────────
    print("Precomputing Ours model scores for threshold filtering...")
    our_scores = {}
    for iid in tqdm(ann_df["image_id"].unique(), desc="Scores", leave=False):
        img_np = _load_np(iid)
        if img_np is None:
            continue
        img_t = torch.from_numpy((img_np.astype(np.float32) / 255.0 - 0.4987) / 0.1970).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            p_our = our(img_t).sigmoid().cpu().numpy()[0]
        our_scores[iid] = {col: float(p_our[i]) for i, col in enumerate(LABEL_COLS)}

    # ── compute per-(image, pathology, method, radiologist) metrics ─
    print("Computing localization metrics...")
    all_records = []

    for label in LABEL_COLS:
        label_ann = ann_df[ann_df["chexpert_label"] == label]
        cls_idx   = LABEL_COLS.index(label)

        for iid in tqdm(label_ann["image_id"].unique(), desc=label, leave=False):
            img_np = _load_np(iid)
            if img_np is None:
                continue
            img_t = torch.from_numpy((img_np.astype(np.float32) / 255.0 - 0.4987) / 0.1970).unsqueeze(0).unsqueeze(0).to(device)

            # Grad-CAM heatmaps
            cam_bl = cv2.resize(gc_bl.generate(img_t, cls_idx), (IMAGE_SIZE, IMAGE_SIZE))
            if cam_bl.max() > 0: cam_bl /= cam_bl.max()

            cam_our = cv2.resize(gc_our.generate(img_t, cls_idx), (IMAGE_SIZE, IMAGE_SIZE))
            if cam_our.max() > 0: cam_our /= cam_our.max()

            # ERSM post-hoc correction, applied to the *baseline* ViT's
            # Grad-CAM (train_vit.py model), same recipe as the CNN table.
            ersm_m = apply_ersm(img_np, label)
            if ersm_m is not None:
                cam_ersm = intersect_cam_with_mask(cam_bl, ersm_m)
                if cam_ersm is None:
                    cam_ersm = cam_bl
                elif cam_ersm.max() > 0:
                    cam_ersm /= cam_ersm.max()
                ersm_only = np.array(ersm_m, dtype=np.float32)
                if ersm_only.shape != (IMAGE_SIZE, IMAGE_SIZE):
                    ersm_only = cv2.resize(ersm_only, (IMAGE_SIZE, IMAGE_SIZE))
            else:
                cam_ersm  = cam_bl
                ersm_only = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)

            prob_our = our_scores.get(iid, {}).get(label, 0.0)

            methods = [
                ("Grad-CAM (BL)",   cam_bl),
                ("Grad-CAM+ERSM",   cam_ersm),
                ("ERSM mask",       ersm_only),
                ("Grad-CAM (Ours)", cam_our),
            ]

            img_ann = label_ann[label_ann["image_id"] == iid]
            orig_w = int(img_ann["orig_width"].iloc[0])  if "orig_width"  in img_ann.columns else IMAGE_SIZE
            orig_h = int(img_ann["orig_height"].iloc[0]) if "orig_height" in img_ann.columns else IMAGE_SIZE

            for rad in RADIOLOGISTS:
                sub = img_ann[img_ann["rad_id"] == rad]
                if len(sub) == 0:
                    continue
                gt = _gt_mask(sub, orig_w, orig_h)
                if gt.sum() == 0:
                    continue

                for method_name, cam in methods:
                    all_records.append({
                        "iid":       iid,
                        "split":     "train",
                        "method":    method_name,
                        "pathology": label,
                        "rad":       rad,
                        "prob_our":  prob_our,  # unified filter: Ours confidence on same image
                        "rma":       _rma(cam, gt),
                        "rra":       _rra(cam, gt),
                        "iou10":     _iou_at(cam, gt, 0.10),
                        "iou25":     _iou_at(cam, gt, 0.25),
                        "iou50":     _iou_at(cam, gt, 0.50),
                    })

    del gc_bl, gc_our

    df = pd.DataFrame(all_records)
    metric_cols = ["rma", "rra", "iou10", "iou25", "iou50"]

    # ── aggregate: for each (pathology, method, threshold) ───────────
    # All four methods are filtered by the *Ours* (EAGLE) model's
    # confidence on the same image, so all are evaluated on the same subset.
    # Two-level average: mean per radiologist first, then mean across radiologists.
    os.makedirs(out_dir, exist_ok=True)
    output_rows = []
    for label in LABEL_COLS:
        for method in METHOD_ORDER:
            row = {"Pathology": label, "Method": method}
            for thr in THRESHOLDS:
                tkey = f"thr{int(thr*10)}"
                sub = df[(df["pathology"] == label) & (df["method"] == method)]
                sub = sub[sub["prob_our"] >= thr]
                if len(sub) == 0:
                    for m in metric_cols:
                        row[f"{tkey}_{m}"] = "—"
                else:
                    rad_means = sub.groupby("rad")[metric_cols].mean()
                    agg = rad_means.mean()
                    for m in metric_cols:
                        row[f"{tkey}_{m}"] = f"{agg[m]:.4f}"
            output_rows.append(row)

    result = pd.DataFrame(output_rows)
    csv_name = "table_localization_all_vit.csv"
    result.to_csv(os.path.join(out_dir, csv_name), index=False)
    print(f"\n[Saved] {csv_name} ({len(result)} rows)")
    print(result.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════
#  TABLE — LaTeX export of table_cls_all.csv
# ═══════════════════════════════════════════════════════════════════

def table_cls_all_tex(out_dir: str) -> None:
    import math
    import pandas as pd

    CSV_PATH    = os.path.join(out_dir, "table_cls_all.csv")
    TEX_CX_PATH = os.path.join(out_dir, "table_cls_chexpert.tex")
    TEX_VD_PATH = os.path.join(out_dir, "table_cls.tex")

    PATHOLOGY_ORDER = [
        "Atelectasis", "Cardiomegaly", "Consolidation",
        "Lung Opacity", "Pleural Effusion", "Pneumothorax",
    ]

    CHEXPERT_COLS = [
        ("CheXpert_Train_ROC_BL", "CheXpert_Train_ROC_Ours"),
        ("CheXpert_Train_PR_BL",  "CheXpert_Train_PR_Ours"),
        ("CheXpert_Val_ROC_BL",   "CheXpert_Val_ROC_Ours"),
        ("CheXpert_Val_PR_BL",    "CheXpert_Val_PR_Ours"),
    ]

    VINDR_COLS = [
        ("VinDr_Train_ROC_BL", "VinDr_Train_ROC_Ours"),
        ("VinDr_Train_PR_BL",  "VinDr_Train_PR_Ours"),
        ("VinDr_Val_ROC_BL",   "VinDr_Val_ROC_Ours"),
        ("VinDr_Val_PR_BL",    "VinDr_Val_PR_Ours"),
    ]

    df = pd.read_csv(CSV_PATH)
    df_idx = df.set_index("Pathology")

    def _fmt(val) -> str:
        try:
            v = float(val)
            return "—" if math.isnan(v) else f"{v * 100:.1f}"
        except (ValueError, TypeError):
            return "—"

    def _cell_pair(row, bl_col, our_col):
        bl = _fmt(row[bl_col] if bl_col in row.index else "—")
        ou = _fmt(row[our_col] if our_col in row.index else "—")
        if bl == "—" or ou == "—":
            return (bl, ou)
        bl_v, ou_v = float(bl), float(ou)
        if bl_v > ou_v:
            return (f"\\textbf{{{bl}\\%}}", f"{ou}\\%")
        elif ou_v > bl_v:
            return (f"{bl}\\%", f"\\textbf{{{ou}\\%}}")
        else:
            return (f"\\textbf{{{bl}\\%}}", f"\\textbf{{{ou}\\%}}")

    def _row_tex(row, metric_cols):
        cells = []
        for bl_col, our_col in metric_cols:
            cells.extend(_cell_pair(row, bl_col, our_col))
        return " & ".join(cells)

    def _build_table(metric_cols, train_header, val_header):
        L = []
        L.append(r"\begin{tabular}{lcccccccc}")
        L.append(r"\toprule")
        L.append(
            f" & \\multicolumn{{4}}{{c}}{{\\textbf{{{train_header}}}}}"
            f" & \\multicolumn{{4}}{{c}}{{\\textbf{{{val_header}}}}} \\\\"
        )
        L.append(r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}")
        L.append(
            r" & \multicolumn{2}{c}{\textbf{ROC-AUC}} & \multicolumn{2}{c}{\textbf{PR-AUC}}"
            r" & \multicolumn{2}{c}{\textbf{ROC-AUC}} & \multicolumn{2}{c}{\textbf{PR-AUC}} \\"
        )
        L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}")
        L.append(r"\textbf{Pathology} & BL & Ours & BL & Ours & BL & Ours & BL & Ours \\")
        L.append(r"\midrule")

        for path in PATHOLOGY_ORDER:
            if path not in df_idx.index:
                continue
            L.append(f"{path} & {_row_tex(df_idx.loc[path], metric_cols)} \\\\")

        L.append(r"\midrule")

        if "Macro avg." in df_idx.index:
            L.append(
                r"\textbf{Macro avg.} & "
                + _row_tex(df_idx.loc["Macro avg."], metric_cols)
                + r" \\"
            )

        L.append(r"\bottomrule")
        L.append(r"\end{tabular}")
        return L

    os.makedirs(out_dir, exist_ok=True)

    cx_lines = _build_table(CHEXPERT_COLS, "CheXpert Train", "CheXpert Val")
    with open(TEX_CX_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(cx_lines) + "\n")
    print(f"[table_cls_all_tex] → {TEX_CX_PATH}")

    vd_lines = _build_table(VINDR_COLS, "VinDr Train", "VinDr Val")
    with open(TEX_VD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(vd_lines) + "\n")
    print(f"[table_cls_all_tex] → {TEX_VD_PATH}")


# ═══════════════════════════════════════════════════════════════════
#  TABLE (TEX) — ViT PR-AUC table from plots/table_cls_vit.csv
#  CheXpert Val only, DeiT-Tiny BL vs. DeiT-Tiny + AGM.
# ═══════════════════════════════════════════════════════════════════

def table_cls_vit_tex(out_dir: str) -> None:
    import math
    import pandas as pd

    CSV_PATH = os.path.join(out_dir, "table_cls_vit.csv")
    TEX_PATH = os.path.join(out_dir, "table_cls_vit.tex")

    PATHOLOGY_ORDER = [
        "Atelectasis", "Cardiomegaly", "Consolidation",
        "Lung Opacity", "Pleural Effusion", "Pneumothorax",
    ]

    df     = pd.read_csv(CSV_PATH)
    df_idx = df.set_index("Pathology")

    def _fmt(val) -> str:
        try:
            v = float(val)
            return "—" if math.isnan(v) else f"{v * 100:.1f}"
        except (ValueError, TypeError):
            return "—"

    CHEXPERT_COLS = [
        ("CheXpert_Train_ROC_BL", "CheXpert_Train_ROC_Ours"),
        ("CheXpert_Train_PR_BL",  "CheXpert_Train_PR_Ours"),
        ("CheXpert_Val_ROC_BL",   "CheXpert_Val_ROC_Ours"),
        ("CheXpert_Val_PR_BL",    "CheXpert_Val_PR_Ours"),
    ]

    def _cell_pair(row, bl_col, our_col):
        bl = _fmt(row[bl_col])
        ou = _fmt(row[our_col])
        if bl == "—" or ou == "—":
            return bl, ou
        bl_v, ou_v = float(bl), float(ou)
        if bl_v > ou_v:
            return f"\\textbf{{{bl}\\%}}", f"{ou}\\%"
        elif ou_v > bl_v:
            return f"{bl}\\%", f"\\textbf{{{ou}\\%}}"
        else:
            return f"\\textbf{{{bl}\\%}}", f"\\textbf{{{ou}\\%}}"

    def _row_tex(row):
        cells = []
        for bl_col, our_col in CHEXPERT_COLS:
            cells.extend(_cell_pair(row, bl_col, our_col))
        return " & ".join(cells)

    # Same 9-column layout as table_cls_all_tex's CheXpert block (CNN),
    # restricted to CheXpert (no VinDr), matching the DenseNet-121 table.
    L = []
    L.append(r"\begin{tabular}{lcccccccc}")
    L.append(r"\toprule")
    L.append(
        r" & \multicolumn{4}{c}{\textbf{CheXpert Train}}"
        r" & \multicolumn{4}{c}{\textbf{CheXpert Val}} \\"
    )
    L.append(r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}")
    L.append(
        r" & \multicolumn{2}{c}{\textbf{ROC-AUC}} & \multicolumn{2}{c}{\textbf{PR-AUC}}"
        r" & \multicolumn{2}{c}{\textbf{ROC-AUC}} & \multicolumn{2}{c}{\textbf{PR-AUC}} \\"
    )
    L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}")
    L.append(r"\textbf{Pathology} & BL & Ours & BL & Ours & BL & Ours & BL & Ours \\")
    L.append(r"\midrule")

    for path in PATHOLOGY_ORDER:
        if path not in df_idx.index:
            continue
        L.append(f"{path} & {_row_tex(df_idx.loc[path])} \\\\")

    L.append(r"\midrule")
    if "Macro avg." in df_idx.index:
        L.append(r"\textbf{Macro avg.} & " + _row_tex(df_idx.loc["Macro avg."]) + r" \\")

    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")

    os.makedirs(out_dir, exist_ok=True)
    with open(TEX_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[table_cls_vit_tex] → {TEX_PATH}")


# ═══════════════════════════════════════════════════════════════════
#  TABLE (TEX) — Localization table from plots/table_localization_all.csv
# ═══════════════════════════════════════════════════════════════════

def table_localization_all_tex(out_dir: str) -> None:
    import math
    import pandas as pd

    CSV_PATH = os.path.join(out_dir, "table_localization_all.csv")
    TEX_PATH = os.path.join(out_dir, "table_localization_all.tex")

    PATHOLOGY_ORDER = [
        "Atelectasis", "Cardiomegaly", "Consolidation",
        "Lung Opacity", "Pleural Effusion", "Pneumothorax",
    ]
    METHOD_ORDER = ["Grad-CAM (BL)", "ERSM mask", "Grad-CAM+ERSM", "Grad-CAM (Ours)"]
    METRIC_COLS = [
        "thr8_rma", "thr8_rra", "thr8_iou50",
        "thr9_rma", "thr9_rra", "thr9_iou50",
    ]

    df = pd.read_csv(CSV_PATH)

    def _fmt(val) -> str:
        try:
            v = float(val)
            return "—" if math.isnan(v) else f"{v * 100:.1f}"
        except (ValueError, TypeError):
            return "—"

    def _cell(raw, bold: bool) -> str:
        fmt = _fmt(raw)
        if fmt == "—":
            return "—"
        if bold:
            return rf"\textbf{{{fmt}\%}}"
        return f"{fmt}\\%"

    def _unique_winner(sub, col):
        """Return the single method with the max value in col, or None if tie/no data."""
        vals = {}
        for m in METHOD_ORDER:
            if m not in sub.index:
                continue
            try:
                v = float(sub.loc[m, col])
                if not math.isnan(v):
                    vals[m] = v
            except (ValueError, TypeError):
                pass
        if not vals:
            return None
        max_val = max(vals.values())
        winners = [m for m, v in vals.items() if abs(v - max_val) < 1e-9]
        return winners[0] if len(winners) == 1 else None

    L = []
    L.append(r"\begin{tabular}{llccccccc}")
    L.append(r"\toprule")
    L.append(
        r" & & \multicolumn{3}{c}{\textbf{Confidence $\geq 0.8$}}"
        r" & \multicolumn{3}{c}{\textbf{Confidence $\geq 0.9$}} \\"
    )
    L.append(r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}")
    L.append(
        r"\textbf{Pathology} & \textbf{Method}"
        r" & \textbf{RMA} & \textbf{RRA} & \textbf{IoU@.50}"
        r" & \textbf{RMA} & \textbf{RRA} & \textbf{IoU@.50} \\"
    )
    L.append(r"\midrule")

    for path in PATHOLOGY_ORDER:
        sub = df[df["Pathology"] == path].set_index("Method")
        if len(sub) == 0:
            continue

        # bold_methods: col -> set of method names to render in bold
        bold_methods: dict = {}
        for col in ["thr8_rma", "thr8_rra", "thr8_iou50", "thr9_rma", "thr9_rra", "thr9_iou50"]:
            vals = {}
            for m in METHOD_ORDER:
                if m not in sub.index:
                    continue
                try:
                    v = float(sub.loc[m, col])
                    if not math.isnan(v):
                        vals[m] = v
                except (ValueError, TypeError):
                    pass
            if vals:
                max_val = max(vals.values())
                bold_methods[col] = {m for m, v in vals.items() if abs(v - max_val) < 1e-9}
            else:
                bold_methods[col] = set()

        for i, method in enumerate(METHOD_ORDER):
            if method not in sub.index:
                continue
            row = sub.loc[method]
            cells = [_cell(row[col], method in bold_methods.get(col, set())) for col in METRIC_COLS]
            row_str = " & ".join(cells)
            if i == 0:
                L.append(f"\\multirow{{4}}{{*}}{{{path}}}")
            L.append(f" & {method:<15} & {row_str} \\\\")

        L.append(r"\midrule")

    if L and L[-1] == r"\midrule":
        L[-1] = r"\bottomrule"

    L.append(r"\end{tabular}")

    os.makedirs(out_dir, exist_ok=True)
    with open(TEX_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[table_localization_all_tex] -> {TEX_PATH}")


# ═══════════════════════════════════════════════════════════════════
#  TABLE (TEX) — ViT localization table from plots/table_localization_all_vit.csv
#  Same structure as table_localization_all_tex, but only two method rows
#  per pathology (Baseline, EAGLE), see table_localization_all_vit above.
# ═══════════════════════════════════════════════════════════════════

def table_localization_all_vit_tex(out_dir: str) -> None:
    import math
    import pandas as pd

    CSV_PATH = os.path.join(out_dir, "table_localization_all_vit.csv")
    TEX_PATH = os.path.join(out_dir, "table_localization_all_vit.tex")

    PATHOLOGY_ORDER = [
        "Atelectasis", "Cardiomegaly", "Consolidation",
        "Lung Opacity", "Pleural Effusion", "Pneumothorax",
    ]
    # Same order as table_localization_all_tex (CNN).
    METHOD_ORDER = ["Grad-CAM (BL)", "ERSM mask", "Grad-CAM+ERSM", "Grad-CAM (Ours)"]
    METRIC_COLS = [
        "thr8_rma", "thr8_rra", "thr8_iou50",
        "thr9_rma", "thr9_rra", "thr9_iou50",
    ]

    df = pd.read_csv(CSV_PATH)

    def _fmt(val) -> str:
        try:
            v = float(val)
            return "—" if math.isnan(v) else f"{v * 100:.1f}"
        except (ValueError, TypeError):
            return "—"

    def _cell(raw, bold: bool) -> str:
        fmt = _fmt(raw)
        if fmt == "—":
            return "—"
        if bold:
            return rf"\textbf{{{fmt}\%}}"
        return f"{fmt}\\%"

    L = []
    L.append(r"\begin{tabular}{llcccccc}")
    L.append(r"\toprule")
    L.append(
        r" & & \multicolumn{3}{c}{\textbf{Confidence $\geq 0.8$}}"
        r" & \multicolumn{3}{c}{\textbf{Confidence $\geq 0.9$}} \\"
    )
    L.append(r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}")
    L.append(
        r"\textbf{Pathology} & \textbf{Method}"
        r" & \textbf{RMA} & \textbf{RRA} & \textbf{IoU@.50}"
        r" & \textbf{RMA} & \textbf{RRA} & \textbf{IoU@.50} \\"
    )
    L.append(r"\midrule")

    for path in PATHOLOGY_ORDER:
        sub = df[df["Pathology"] == path].set_index("Method")
        if len(sub) == 0:
            continue

        bold_methods: dict = {}
        for col in METRIC_COLS:
            vals = {}
            for m in METHOD_ORDER:
                if m not in sub.index:
                    continue
                try:
                    v = float(sub.loc[m, col])
                    if not math.isnan(v):
                        vals[m] = v
                except (ValueError, TypeError):
                    pass
            if vals:
                max_val = max(vals.values())
                bold_methods[col] = {m for m, v in vals.items() if abs(v - max_val) < 1e-9}
            else:
                bold_methods[col] = set()

        for i, method in enumerate(METHOD_ORDER):
            if method not in sub.index:
                continue
            row = sub.loc[method]
            cells = [_cell(row[col], method in bold_methods.get(col, set())) for col in METRIC_COLS]
            row_str = " & ".join(cells)
            if i == 0:
                L.append(f"\\multirow{{4}}{{*}}{{{path}}}")
            L.append(f" & {method:<15} & {row_str} \\\\")

        L.append(r"\midrule")

    if L and L[-1] == r"\midrule":
        L[-1] = r"\bottomrule"

    L.append(r"\end{tabular}")

    os.makedirs(out_dir, exist_ok=True)
    with open(TEX_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[table_localization_all_vit_tex] -> {TEX_PATH}")


# ═══════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════

ALL = {
    "table_cls_all":             table_cls_sub,
    "table_cls_all_tex":         table_cls_all_tex,
    "table_cls_vit":             table_cls_vit,
    "table_cls_vit_tex":         table_cls_vit_tex,
    "table_localization_all":    table_localization_all,
    "table_localization_all_tex":table_localization_all_tex,
    "table_localization_all_vit":table_localization_all_vit,
    "table_localization_all_vit_tex":table_localization_all_vit_tex,
}


def main() -> None:
    output_dir = "plots"
    only = ["table_cls_vit", "table_cls_vit_tex", "table_localization_all_vit", "table_localization_all_vit_tex"]
    ALL.pop("table_cls_all")
    ALL.pop("table_cls_all_tex")

    targets = only if only else list(ALL)
    for name in targets:
        if name not in ALL:
            print(f"[WARN] unknown generator: {name}"); continue
        print(f"\n{'─'*60}\n{name}\n{'─'*60}")
        try:
            ALL[name](output_dir)
        except Exception:
            print(f"[ERROR] {name}:"); traceback.print_exc()


if __name__ == "__main__":
    main()
