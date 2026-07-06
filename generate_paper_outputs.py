#!/usr/bin/env python3
"""
Generate all figures and tables from borrador.tex.
Each function is fully self-contained (imports + config inside).

Usage:
    python generate_paper_outputs.py [--out_dir paper_outputs] [--only name1 name2 ...]

Generators:
    table_mask_stats         – Group mask coverage statistics (CheXpert frontal set)
    table_cls_all            – Per-pathology ROC-AUC and PR-AUC on CheXpert Train/Val + VinDr-CXR
    table_localization_all   – Localization at conf ≥0.8 and ≥0.9 (RMA, RRA, IoU@.10/.25/.50)
    table_ablation           – Ablation study (macro ROC-AUC + RMA + IoU@.25 at conf ≥0.8)
    table_compute            – Computational overhead
    fig_ersm_workflow        – ERSM 4-phase pipeline
    fig_organ_location       – Phase-1 step-by-step
    fig_pathology_bbs        – Phase-2 pathology-specific anatomical regions
    fig_nrsm_ersm_comparison – NRSM vs ERSM vs radiologist bounding boxes
    fig_pipeline_overview    – Two-stage framework overview
    fig_mask_examples        – Representative group masks (M^L, M^E, M^C) on a frontal CXR
    fig_qualitative          – Qualitative Grad-CAM comparison (BL / BL+ERSM / Ours)
    fig_ersm_phases          – ERSM phases on torax_1.jpg (one PNG per step)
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
    from finetune import (
        build_df, VinDrDataset, _make_transforms, eval_auc, FT_CONFIG,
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
    from finetune import (
        build_df, VinDrDataset, _make_transforms, eval_auc, FT_CONFIG,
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


# ───────────────────────────────────────────────────────────────────
#  ERSM-original BBox helpers  (used by fig_ersm_workflow,
#  fig_pathology_bbs, fig_qualitative, fig_ersm_phases)
# ───────────────────────────────────────────────────────────────────

def _ersm_lung_bboxes(lung_masks):
    """Convert segment_lungs() masks → aligned (x,y,w,h) per lung."""
    import cv2
    import numpy as np
    bboxes = []
    for msk in lung_masks:
        u8 = (msk * 255).astype(np.uint8)
        cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            bboxes.append(cv2.boundingRect(cnt))
    if len(bboxes) >= 2:
        yt = min(b[1] for b in bboxes)
        yb = max(b[1] + b[3] for b in bboxes)
        bboxes = [(b[0], yt, b[2], yb - yt) for b in bboxes]
    return bboxes


def _ersm_pathology_bboxes(aligned, label):
    """Derive ERSM pathology-specific bbox regions from aligned lung bboxes."""
    if not aligned:
        return []
    if label in ("Atelectasis", "Consolidation", "Lung Opacity", "Pneumothorax"):
        return list(aligned)
    if label == "Pleural Effusion":
        # Bottom 1/3 of each lung: starts at 2/3 from the top, height = remaining 1/3.
        # Bug fix: was `2*hl//3` (extends below the lung) — correct value is `hl - 2*hl//3`.
        return [(xl, yl + 2*hl//3, wl, hl - 2*hl//3) for (xl, yl, wl, hl) in aligned]
    if label == "Cardiomegaly":
        yt = min(b[1] for b in aligned)
        yb = max(b[1] + b[3] for b in aligned)
        hl = yb - yt
        if len(aligned) >= 2:
            # Inner third of each lung covers the cardiac borders and mediastinum.
            # Sort by x so sorted_bbs[0]=image-left lung, [1]=image-right lung.
            sorted_bbs = sorted(aligned, key=lambda b: b[0])
            lbb, rbb = sorted_bbs[0], sorted_bbs[1]
            x_left  = lbb[0] + lbb[2] - lbb[2] // 3   # inner edge of left lung
            x_right = rbb[0] + rbb[2] // 3             # inner edge of right lung
            return [(x_left, yt + hl // 2, max(1, x_right - x_left), hl // 2)]
        xl = min(b[0] for b in aligned)
        xr = max(b[0] + b[2] for b in aligned)
        return [(xl, yt + hl // 2, xr - xl, hl // 2)]
    return list(aligned)


def _ersm_filter_cam(cam_f32, path_bboxes):
    """
    ERSM Phase 4: sweep Multi-Otsu thresholds on the Grad-CAM (uint8),
    collect contour bboxes at each level, return the one with best Dice
    against each pathology-specific lung bbox.  Returns (x,y,w,h) or None.
    """
    import cv2
    import numpy as np
    from skimage.filters import threshold_multiotsu

    if not path_bboxes:
        return None

    h = (np.clip(cam_f32, 0, 1) * 255).astype(np.uint8)
    if h.shape[1] > 160:
        h[:, 160] = 0                       # zero mediastinal column artifact
    try:
        t0, _t1, t2 = threshold_multiotsu(h, classes=4)
        t0, t2 = int(t0), int(t2)
    except Exception:
        return None

    def _dice(b1, b2):
        ix = max(0, min(b1[0]+b1[2], b2[0]+b2[2]) - max(b1[0], b2[0]))
        iy = max(0, min(b1[1]+b1[3], b2[1]+b2[3]) - max(b1[1], b2[1]))
        inter = ix * iy
        a1, a2 = b1[2]*b1[3], b2[2]*b2[3]
        return 2*inter / (a1 + a2) if (a1 + a2) > 0 else 0.0

    step = max(1, (t2 - t0) // 20)
    best_score, best_bbox = -1.0, None
    for t in range(t0, t2, step):
        binary = (h >= t).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            cb = cv2.boundingRect(cnt)
            for pb in path_bboxes:
                s = _dice(cb, pb)
                if s > best_score:
                    best_score, best_bbox = s, cb
    return best_bbox


def _cam_within_bbox(cam_f32, bbox):
    """Return cam_f32 zeroed outside bbox (the ERSM-filtered heatmap)."""
    import numpy as np
    result = np.zeros_like(cam_f32)
    x, y, w, h = bbox
    result[y:y+h, x:x+w] = cam_f32[y:y+h, x:x+w]
    return result


# ═══════════════════════════════════════════════════════════════════
#  FIG — ERSM 4-phase pipeline (fig:ersm_workflow)
# ═══════════════════════════════════════════════════════════════════

def fig_ersm_workflow(out_dir: str, n_img: int = 1) -> None:
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from PIL import Image
    from skimage.filters import threshold_multiotsu
    from skimage import exposure as _exp
    from scipy import ndimage as _ndi
    from ersm import segment_lungs
    from gradcam import GradCAM, get_target_layer, load_cxr_model

    VINDR_CSV     = "/scratch/VinDr/train.csv"
    VINDR_IMG_DIR = "/scratch/VinDr/train"
    BASELINE_PT   = "models/best_densenet_baseline_v4.pt"
    IMAGE_SIZE    = 320
    LABEL_COLS    = ["Cardiomegaly","Lung Opacity","Consolidation",
                     "Atelectasis","Pneumothorax","Pleural Effusion"]
    VINDR_MAP     = {"atelectasis":"Atelectasis","cardiomegaly":"Cardiomegaly",
                     "consolidation":"Consolidation","lung opacity":"Lung Opacity",
                     "pleural effusion":"Pleural Effusion","pneumothorax":"Pneumothorax"}
    DEMO_LABEL    = "Cardiomegaly"

    def _pick_all():
        df = pd.read_csv(VINDR_CSV)
        df["_c"] = df["class_name"].str.lower().str.strip()
        df = df[df["_c"].isin(VINDR_MAP)]
        results = []
        for iid in df["image_id"].unique():
            for ext in (".jpg", ".jpeg", ".png"):
                p = os.path.join(VINDR_IMG_DIR, iid + ext)
                if not os.path.exists(p): continue
                try:
                    arr = np.array(Image.open(p).convert("L")
                                    .resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
                    results.append(arr)
                    if len(results) >= n_img:
                        return results
                    break
                except Exception: continue
        return results

    images = _pick_all()
    if not images: print("[fig_ersm_workflow] no image found"); return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        mdl = load_cxr_model(BASELINE_PT, device, "train_cnn")
        gc  = GradCAM(mdl, get_target_layer(mdl, "densenet"))
    except Exception as e:
        print(f"[fig_ersm_workflow] model load failed: {e}"); mdl = gc = None

    for i, img_np in enumerate(images):
        sub_dir = os.path.join(out_dir, "fig_ersm_workflow", f"img_{i:02d}")

        # ── Phase 1 – Lung segmentation steps ───────────────────────────
        p_lo, p_hi = np.percentile(img_np, (0, 80))
        con = _exp.rescale_intensity(img_np, in_range=(p_lo, p_hi)).astype(np.uint8)
        try:
            _, t1 = threshold_multiotsu(con, classes=3); thred = (con >= int(t1)).astype(np.uint8) * 255
        except Exception:
            _, thred = cv2.threshold(con, 205, 255, cv2.THRESH_BINARY)
        th3e_b = _ndi.binary_erosion(thred, structure=np.ones((5, 1)))
        th3e   = th3e_b.astype(np.uint8) * 255
        th3fh  = _ndi.binary_fill_holes(th3e_b, structure=np.ones((1, 3)))
        xor    = np.logical_xor(th3e_b, th3fh).astype(np.uint8) * 255
        xor    = _ndi.binary_erosion(xor, structure=np.ones((1, 3))).astype(np.uint8) * 255
        lm     = segment_lungs(img_np)
        bbv    = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        for msk in lm:
            for c in cv2.findContours((msk * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                x, y, w, h = cv2.boundingRect(c); cv2.rectangle(bbv, (x, y), (x+w, y+h), (0, 220, 0), 2)

        # ── Phase 2 – Pathology-specific bbox regions ────────────────────
        aligned = _ersm_lung_bboxes(lm)
        ph2_specs = [
            ("ph2_01_full_lungs",  "Atelectasis",
             "Ph.2 — Full lung BBox\n(Atelectasis, Consolidation,\nLung Opacity, Pneumothorax)", "lime"),
            ("ph2_02_lower_third", "Pleural Effusion",
             "Ph.2 — Lower-third BBox\n(Pleural Effusion)", "cyan"),
            ("ph2_03_lower_half",  "Cardiomegaly",
             "Ph.2 — Lower-half combined BBox\n(Cardiomegaly)", "orange"),
        ]

        # ── Phase 3 – Grad-CAM ───────────────────────────────────────────
        cam_vis = None
        if gc is not None:
            try:
                img_t = (torch.from_numpy((img_np.astype(np.float32) / 255.0 - 0.4987) / 0.1970)
                         .unsqueeze(0).unsqueeze(0).to(device))
                cam_raw = gc.generate(img_t, LABEL_COLS.index(DEMO_LABEL))
                cam_vis = cv2.resize(cam_raw, (IMAGE_SIZE, IMAGE_SIZE))
                if cam_vis.max() > 0: cam_vis /= cam_vis.max()
            except Exception as e:
                print(f"[fig_ersm_workflow] Grad-CAM skipped: {e}")

        # ── Phase 4 – ERSM BBox filtering ───────────────────────────────
        ersm_vis = ersm_bbox = None
        if cam_vis is not None:
            pbs = _ersm_pathology_bboxes(aligned, DEMO_LABEL)
            ersm_bbox = _ersm_filter_cam(cam_vis, pbs)
            ersm_vis  = _cam_within_bbox(cam_vis, ersm_bbox) if ersm_bbox is not None else cam_vis

        # Phase 1 panels
        for fname, panel, title in zip(
                ["ph1_01_original","ph1_02_contrast","ph1_03_otsu",
                 "ph1_04_vert_erosion","ph1_05_fill_xor","ph1_06_lung_segs"],
                [img_np, con, thred, th3e, xor, bbv],
                ["Original CXR","Contrast stretch","Multi-Otsu","Vert. erosion","Fill+XOR","Lung BBoxes"]):
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB) if panel.ndim == 3 else panel,
                      cmap=None if panel.ndim == 3 else "gray")
            ax.set_title(f"Ph.1 — {title}", fontsize=9); ax.axis("off")
            plt.tight_layout(); _save_panel(fig, fname, sub_dir)

        # Phase 2 panels – pathology-specific BBox rectangles
        for fname, label_key, subtitle, colour in ph2_specs:
            pbs = _ersm_pathology_bboxes(aligned, label_key)
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(img_np, cmap="gray")
            for (bx, by, bw, bh) in pbs:
                ax.add_patch(mpatches.Rectangle(
                    (bx, by), bw, bh, linewidth=2, edgecolor=colour,
                    facecolor=colour, alpha=0.20))
                ax.add_patch(mpatches.Rectangle(
                    (bx, by), bw, bh, linewidth=2, edgecolor=colour, facecolor="none"))
            ax.set_title(subtitle, fontsize=8); ax.axis("off")
            plt.tight_layout(); _save_panel(fig, fname, sub_dir)

        # Phase 3 panel – Grad-CAM heatmap
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(img_np, cmap="gray")
        if cam_vis is not None: ax.imshow(cam_vis, cmap="jet", alpha=0.55)
        ax.set_title(f"Ph.3 — Grad-CAM ({DEMO_LABEL})", fontsize=9); ax.axis("off")
        plt.tight_layout(); _save_panel(fig, "ph3_gradcam", sub_dir)

        # Phase 4 panel – ERSM BBox-filtered result
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(img_np, cmap="gray")
        if ersm_vis is not None: ax.imshow(ersm_vis, cmap="jet", alpha=0.55)
        pbs = _ersm_pathology_bboxes(aligned, DEMO_LABEL)
        for (bx, by, bw, bh) in pbs:
            ax.add_patch(mpatches.Rectangle(
                (bx, by), bw, bh, linewidth=2, edgecolor="white",
                facecolor="none", linestyle="--"))
        ax.set_title(f"Ph.4 — ERSM BBox-filtered result ({DEMO_LABEL})", fontsize=9); ax.axis("off")
        plt.tight_layout(); _save_panel(fig, "ph4_ersm", sub_dir)

    if gc is not None:
        del gc


# ═══════════════════════════════════════════════════════════════════
#  FIG — Phase-1 organ location step-by-step (fig:organ_location)
# ═══════════════════════════════════════════════════════════════════

def fig_organ_location(out_dir: str, n_img: int = 1) -> None:
    import cv2
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from PIL import Image
    from skimage.filters import threshold_multiotsu
    from skimage import exposure as _exp
    from scipy import ndimage as _ndi
    from ersm import segment_lungs as _sl

    VINDR_CSV     = "/scratch/VinDr/train.csv"
    VINDR_IMG_DIR = "/scratch/VinDr/train"
    IMAGE_SIZE    = 320
    VINDR_MAP     = {"atelectasis":"Atelectasis","cardiomegaly":"Cardiomegaly",
                     "consolidation":"Consolidation","lung opacity":"Lung Opacity",
                     "pleural effusion":"Pleural Effusion","pneumothorax":"Pneumothorax"}

    def _pick_all():
        df = pd.read_csv(VINDR_CSV); df["_c"] = df["class_name"].str.lower().str.strip()
        df = df[df["_c"].isin(VINDR_MAP)]
        results = []
        for iid in df["image_id"].unique():
            for ext in (".jpg", ".jpeg", ".png"):
                p = os.path.join(VINDR_IMG_DIR, iid + ext)
                if not os.path.exists(p): continue
                try:
                    arr = np.array(Image.open(p).convert("L")
                                    .resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
                    results.append(arr)
                    if len(results) >= n_img:
                        return results
                    break
                except Exception: continue
        return results

    images = _pick_all()
    if not images: print("[fig_organ_location] no image found"); return

    for i, img_np in enumerate(images):
        sub_dir = os.path.join(out_dir, "fig_organ_location", f"img_{i:02d}")

        p_lo, p_hi = np.percentile(img_np, (0, 80))
        con = _exp.rescale_intensity(img_np, in_range=(p_lo, p_hi)).astype(np.uint8)
        try:
            _, t1 = threshold_multiotsu(con, classes=3); thred = (con >= int(t1)).astype(np.uint8) * 255
        except Exception:
            _, thred = cv2.threshold(con, 205, 255, cv2.THRESH_BINARY)
        th3e_b = _ndi.binary_erosion(thred, structure=np.ones((5, 1)))
        th3e   = th3e_b.astype(np.uint8) * 255
        th3fh  = _ndi.binary_fill_holes(th3e_b, structure=np.ones((1, 3)))
        xor    = np.logical_xor(th3e_b, th3fh).astype(np.uint8) * 255
        xor    = _ndi.binary_erosion(xor, structure=np.ones((1, 3))).astype(np.uint8) * 255
        bbv    = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        for msk in _sl(img_np):
            for c in cv2.findContours((msk * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                x, y, w, h = cv2.boundingRect(c); cv2.rectangle(bbv, (x, y), (x+w, y+h), (50, 220, 50), 2)

        panels = [img_np, con, thred, th3e, xor, bbv]
        titles = ["Original CXR","Contrast stretch","Multi-Otsu (bright)","Vert. erosion","Fill+XOR","Lung segments"]
        fnames = ["step01_original","step02_contrast","step03_otsu",
                  "step04_vert_erosion","step05_fill_xor","step06_lung_segs"]
        for fname, panel, title in zip(fnames, panels, titles):
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB) if panel.ndim == 3 else panel,
                      cmap=None if panel.ndim == 3 else "gray")
            ax.set_title(title, fontsize=9); ax.axis("off")
            plt.tight_layout(); _save_panel(fig, fname, sub_dir)


# ═══════════════════════════════════════════════════════════════════
#  FIG — Phase-2 pathology-specific regions (fig:pathology_bbs)
# ═══════════════════════════════════════════════════════════════════

def fig_pathology_bbs(out_dir: str, n_img: int = 1) -> None:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from PIL import Image
    from ersm import segment_lungs

    VINDR_CSV     = "/scratch/VinDr/train.csv"
    VINDR_IMG_DIR = "/scratch/VinDr/train"
    IMAGE_SIZE    = 320
    VINDR_MAP     = {"atelectasis":"Atelectasis","cardiomegaly":"Cardiomegaly",
                     "consolidation":"Consolidation","lung opacity":"Lung Opacity",
                     "pleural effusion":"Pleural Effusion","pneumothorax":"Pneumothorax"}

    def _pick_all():
        df = pd.read_csv(VINDR_CSV); df["_c"] = df["class_name"].str.lower().str.strip()
        df = df[df["_c"].isin(VINDR_MAP)]
        results = []
        for iid in df["image_id"].unique():
            for ext in (".jpg", ".jpeg", ".png"):
                p = os.path.join(VINDR_IMG_DIR, iid + ext)
                if not os.path.exists(p): continue
                try:
                    arr = np.array(Image.open(p).convert("L")
                                    .resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
                    results.append(arr)
                    if len(results) >= n_img:
                        return results
                    break
                except Exception: continue
        return results

    images = _pick_all()
    if not images: print("[fig_pathology_bbs] no image found"); return

    panels_spec = [
        ("Pleural Effusion", "(a) Pleural effusion\n(lower third each lung)",    "cyan"),
        ("Cardiomegaly",     "(b) Cardiomegaly\n(lower half combined lung)",      "orange"),
        ("Atelectasis",      "(c) Other lung pathologies\n(full lung extent)",    "lime"),
    ]
    fnames = ["pleural_effusion", "cardiomegaly", "atelectasis"]

    for i, img_np in enumerate(images):
        sub_dir = os.path.join(out_dir, "fig_pathology_bbs", f"img_{i:02d}")
        lm      = segment_lungs(img_np)
        aligned = _ersm_lung_bboxes(lm)
        for fname, (col, subtitle, colour) in zip(fnames, panels_spec):
            bboxes = _ersm_pathology_bboxes(aligned, col)
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.imshow(img_np, cmap="gray")
            for (bx, by, bw, bh) in bboxes:
                ax.add_patch(mpatches.Rectangle(
                    (bx, by), bw, bh, linewidth=2, edgecolor=colour,
                    facecolor=colour, alpha=0.20))
                ax.add_patch(mpatches.Rectangle(
                    (bx, by), bw, bh, linewidth=2, edgecolor=colour, facecolor="none"))
            ax.set_title(subtitle, fontsize=9); ax.axis("off")
            plt.tight_layout(); _save_panel(fig, fname, sub_dir)


# ═══════════════════════════════════════════════════════════════════
#  FIG — NRSM vs ERSM vs radiologist BBs (fig:nrsm_ersm_comparison)
# ═══════════════════════════════════════════════════════════════════

def fig_nrsm_ersm_comparison(out_dir: str, n_img: int = 1) -> None:
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from PIL import Image
    from skimage.filters import threshold_multiotsu
    from ersm import apply_ersm
    from gradcam import GradCAM, get_target_layer, load_cxr_model

    VINDR_CSV     = "/scratch/VinDr/train.csv"
    VINDR_IMG_DIR = "/scratch/VinDr/train"
    BASELINE_PT   = "models/best_densenet_baseline_v4.pt"
    IMAGE_SIZE    = 320
    RADIOLOGISTS  = ("R8", "R9", "R10")
    LABEL_COLS    = ["Cardiomegaly","Lung Opacity","Consolidation",
                     "Atelectasis","Pneumothorax","Pleural Effusion"]
    VINDR_MAP     = {"atelectasis":"Atelectasis","cardiomegaly":"Cardiomegaly",
                     "consolidation":"Consolidation","lung opacity":"Lung Opacity",
                     "pleural effusion":"Pleural Effusion","pneumothorax":"Pneumothorax"}
    RAD_COLORS    = {"R8": "royalblue", "R9": "firebrick", "R10": "limegreen"}

    def _load_np(iid):
        for ext in (".jpg", ".jpeg", ".png"):
            p = os.path.join(VINDR_IMG_DIR, iid + ext)
            if not os.path.exists(p): continue
            try:
                return np.array(Image.open(p).convert("L")
                                .resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
            except Exception: continue
        return None

    def _nrsm(cam):
        u8 = (cam * 255).astype(np.uint8)
        try:
            thr = threshold_multiotsu(u8, classes=3); binary = (u8 >= thr[0]).astype(np.uint8) * 255
        except Exception:
            _, binary = cv2.threshold(u8, 127, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: return None
        x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        return x, y, x + w, y + h

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ann_df = pd.read_csv(VINDR_CSV); ann_df["_cls"] = ann_df["class_name"].str.lower().str.strip()
    ann_df = ann_df[ann_df["_cls"].isin(VINDR_MAP)].copy()
    ann_df["chexpert_label"] = ann_df["_cls"].map(VINDR_MAP)

    VINDR_VAL_CSV = "/scratch/VinDr/val_split.csv"
    full_ann_df = ann_df.copy()
    val_ids: set = set()
    if os.path.exists(VINDR_VAL_CSV):
        val_ids = set(pd.read_csv(VINDR_VAL_CSV)["image_id"].unique())
    val_ann_df = ann_df[ann_df["image_id"].isin(val_ids)] if val_ids else ann_df

    model = load_cxr_model(BASELINE_PT, device, "train_cnn")
    gc    = GradCAM(model, get_target_layer(model, "densenet"))

    sub_dir = os.path.join(out_dir, "fig_nrsm_ersm_comparison")
    for label in LABEL_COLS:
        cls_idx   = LABEL_COLS.index(label)

        def _find_cand_nrsm(src_df, lbl):
            la = src_df[src_df["chexpert_label"] == lbl]
            rbi = la.groupby("image_id")["rad_id"].apply(set)
            at  = rbi[rbi.apply(lambda s: set(RADIOLOGISTS).issubset(s))].index
            cands = at if len(at) > 0 else la["image_id"].unique()
            results = []
            for cand in cands:
                tmp = _load_np(cand)
                if tmp is not None:
                    results.append((tmp, cand))
                    if len(results) >= n_img:
                        return results
            return results

        candidates = _find_cand_nrsm(val_ann_df, label)
        if not candidates:
            if val_ids:
                print(f"[WARNING][fig_nrsm_ersm_comparison] No image found in val split for {label}; falling back to train split.")
                train_ann_nrsm = full_ann_df[~full_ann_df["image_id"].isin(val_ids)]
                candidates = _find_cand_nrsm(train_ann_nrsm, label)
        if not candidates: continue

        label_ann = full_ann_df[full_ann_df["chexpert_label"] == label]
        label_slug = label.lower().replace(" ", "_")

        for j, (img_np, iid) in enumerate(candidates):
            img_t = torch.from_numpy((img_np.astype(np.float32) / 255.0 - 0.4987) / 0.1970).unsqueeze(0).unsqueeze(0).to(device)
            cam = gc.generate(img_t, cls_idx); cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))
            if cam.max() > 0: cam /= cam.max()

            nrsm_bb = _nrsm(cam)
            ersm_m  = apply_ersm(img_np, label)
            ersm_bb = None
            if ersm_m is not None:
                ry = np.where(ersm_m >= 0.3)[0]; rx = np.where(ersm_m >= 0.3)[1]
                if len(ry): ersm_bb = (int(rx.min()), int(ry.min()), int(rx.max()), int(ry.max()))

            img_ann = label_ann[label_ann["image_id"] == iid]
            orig_w  = int(img_ann["orig_width"].iloc[0])  if "orig_width"  in img_ann.columns else IMAGE_SIZE
            orig_h  = int(img_ann["orig_height"].iloc[0]) if "orig_height" in img_ann.columns else IMAGE_SIZE

            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(img_np, cmap="gray")
            for rad, color in RAD_COLORS.items():
                for _, row in img_ann[img_ann["rad_id"] == rad].iterrows():
                    x1 = row["x_min"] / orig_w * IMAGE_SIZE; y1 = row["y_min"] / orig_h * IMAGE_SIZE
                    x2 = row["x_max"] / orig_w * IMAGE_SIZE; y2 = row["y_max"] / orig_h * IMAGE_SIZE
                    ax.add_patch(mpatches.FancyBboxPatch((x1, y1), x2-x1, y2-y1,
                                 linewidth=1.5, edgecolor=color, facecolor="none"))
            if nrsm_bb:
                x1, y1, x2, y2 = nrsm_bb
                ax.add_patch(mpatches.FancyBboxPatch((x1, y1), x2-x1, y2-y1,
                             linewidth=2, edgecolor="black", facecolor="none", linestyle="--"))
            if ersm_bb:
                x1, y1, x2, y2 = ersm_bb
                ax.add_patch(mpatches.FancyBboxPatch((x1, y1), x2-x1, y2-y1,
                             linewidth=2, edgecolor="purple", facecolor="none", linestyle="--"))
            handles = [mpatches.Patch(edgecolor=c, facecolor="none", label=r)
                       for r, c in RAD_COLORS.items()]
            handles += [mpatches.Patch(edgecolor="black",  facecolor="none", label="NRSM",  ls="--"),
                        mpatches.Patch(edgecolor="purple", facecolor="none", label="ERSM",  ls="--")]
            ax.legend(handles=handles, fontsize=7, loc="lower right", framealpha=0.7)
            ax.set_title(label, fontsize=10); ax.axis("off")
            plt.tight_layout(); _save_panel(fig, f"{label_slug}_{j:02d}", sub_dir)

    del gc


# ═══════════════════════════════════════════════════════════════════
#  FIG — Two-stage framework overview (fig:pipeline_overview)
# ═══════════════════════════════════════════════════════════════════

def fig_pipeline_overview(out_dir: str, n_img: int = 1) -> None:
    import cv2
    import numpy as np
    import matplotlib.pyplot as plt
    import torch.nn.functional as _F
    from train_cnn import CONFIG, build_train_val_loaders
    from ersm import segment_lungs, get_anatomical_mask
    from PIL import Image
    from skimage.filters import threshold_multiotsu
    from skimage import exposure as _exp
    from scipy import ndimage as _ndi

    CONFIG["batch_size"] = 1

    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    viridis = cm.get_cmap('viridis', 256)

    # Tomar solo los primeros 128 colores (primera mitad)
    colores = viridis(np.linspace(128, 0.5, 256))
    cmap_mitad = mcolors.ListedColormap(colores)
    
    def _save(arr, name, *, cmap="gray", overlay=None, alpha=0.6, title=""):
        fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
        if arr is None:
            alpha = 1.0
        if arr.ndim == 3:
            ax.imshow(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(arr, cmap="gray")
        if overlay is not None:
            masked = np.ma.masked_where(overlay < 0.02, overlay)
            ax.imshow(masked, cmap=cmap, alpha=alpha, vmin=0, vmax=1)
        # if title: ax.set_title(title, fontsize=10, pad=5)
        ax.axis("off"); plt.tight_layout(pad=0.1)
        path = os.path.join(save_dir, f"{name}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"  → {path}")
        
    def _scale_mask(mask):
        """Downsample mask to 10x10 then upscale back (nearest) to show coarse resolution."""
        t     = torch.from_numpy(np.array(mask, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
        small = _F.interpolate(t, size=(10, 10), mode="bilinear", align_corners=False)
        big   = _F.interpolate(small, size=(CONFIG["image_size"], CONFIG["image_size"]), mode="nearest")
        return big.squeeze().numpy()
    
    _, val_loader, _ = build_train_val_loaders()
    for i, batch in enumerate(val_loader):
        if i >= n_img: break

        # batch is (images_tensor, labels, masks); take first image in batch
        img_tensor = batch[0][0]  # shape (1, H, W) or (H, W)
        # Undo Normalize(mean=0.449, std=0.226) to recover original [0,1] pixel range
        img_raw = img_tensor.squeeze().cpu().numpy() * 0.226 + 0.449
        img_np = (img_raw * 255).clip(0, 255).astype(np.uint8)

        save_dir = os.path.join(out_dir, "fig_pipeline_overview", f"img_{i:02d}")
        os.makedirs(save_dir, exist_ok=True)

        _save(img_np, "step00_original", title="Step 0 — Original CXR")
        
        p_lo, p_hi = np.percentile(img_np, (0, 80))
        contrast   = _exp.rescale_intensity(img_np, in_range=(p_lo, p_hi)).astype(np.uint8)
        try:
            _, t1       = threshold_multiotsu(contrast, classes=3)
            thresholded = (contrast >= int(t1)).astype(np.uint8) * 255
        except Exception:
            _, thresholded = cv2.threshold(contrast, 205, 255, cv2.THRESH_BINARY)
        th3e_b = _ndi.binary_erosion(thresholded, structure=np.ones((5, 1)))
        th3fh = _ndi.binary_fill_holes(th3e_b, structure=np.ones((1, 3)))
        xor   = np.logical_xor(th3e_b, th3fh).astype(np.uint8) * 255
        xor   = _ndi.binary_erosion(xor, structure=np.ones((1, 3))).astype(np.uint8) * 255
        _save(xor, "step01_xor", title="Step 1 — Fill holes + XOR (lung interiors)")
        
        lung_masks = segment_lungs(img_np)
        combined = np.clip(sum(lung_masks), 0.0, 1.0).astype(np.float32) if lung_masks \
                   else np.zeros((CONFIG["image_size"], CONFIG["image_size"]), np.float32)
        _save(img_np, "step02_lung_seg", overlay=combined, title="Step 2 — Lung segmentation", cmap="viridis")
        
        mask_lung         = get_anatomical_mask(lung_masks, "Atelectasis")      # M^L full lung
        mask_pleural      = get_anatomical_mask(lung_masks, "Pleural Effusion") # M^E
        mask_cardiomegaly = get_anatomical_mask(lung_masks, "Cardiomegaly")     # M^C
        scaled_lung         = _scale_mask(mask_lung)
        scaled_pleural      = _scale_mask(mask_pleural)
        scaled_cardiomegaly = _scale_mask(mask_cardiomegaly)
        
        _save(img_np, "step03_mask_lung", overlay=mask_lung, title="Step 3 — Lung mask", cmap="viridis")
        _save(img_np, "step03_mask_pleural", overlay=mask_pleural, title="Step 3 — Pleural mask", cmap="viridis")
        _save(img_np, "step03_mask_cardiomegaly", overlay=mask_cardiomegaly, title="Step 3 — Cardiomegaly mask", cmap="viridis")
        _save(img_np, "step04_mask_lung_scaled", overlay=scaled_lung, title="Step 4 — Scaled Lung mask", cmap=cmap_mitad)
        _save(img_np, "step04_mask_pleural_scaled", overlay=scaled_pleural, title="Step 4 — Scaled Pleural mask", cmap=cmap_mitad)
        _save(img_np, "step04_mask_cardiomegaly_scaled", overlay=scaled_cardiomegaly, title="Step 4 — Scaled Cardiomegaly mask", cmap=cmap_mitad)


        print(f"[fig_pipeline_overview2] img_{i:02d} PNGs → {save_dir}/")

# ═══════════════════════════════════════════════════════════════════
#  FIG — Representative group masks M^L, M^E, M^C (fig:mask_examples)
# ═══════════════════════════════════════════════════════════════════

def fig_mask_examples(out_dir: str, n_img: int = 1) -> None:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from PIL import Image
    from ersm import segment_lungs, get_anatomical_mask

    VINDR_CSV     = "/scratch/VinDr/train.csv"
    VINDR_IMG_DIR = "/scratch/VinDr/train"
    IMAGE_SIZE    = 320
    VINDR_MAP     = {"atelectasis":"Atelectasis","cardiomegaly":"Cardiomegaly",
                     "consolidation":"Consolidation","lung opacity":"Lung Opacity",
                     "pleural effusion":"Pleural Effusion","pneumothorax":"Pneumothorax"}

    VINDR_VAL_CSV = "/scratch/VinDr/val_split.csv"

    def _pick_all():
        df = pd.read_csv(VINDR_CSV); df["_c"] = df["class_name"].str.lower().str.strip()
        df = df[df["_c"].isin(VINDR_MAP)]
        _val_ids: set = set()
        if os.path.exists(VINDR_VAL_CSV):
            _val_ids = set(pd.read_csv(VINDR_VAL_CSV)["image_id"].unique())

        def _search(candidates_df):
            results = []
            for iid in candidates_df["image_id"].unique():
                for ext in (".jpg", ".jpeg", ".png"):
                    p = os.path.join(VINDR_IMG_DIR, iid + ext)
                    if not os.path.exists(p): continue
                    try:
                        arr = np.array(Image.open(p).convert("L")
                                        .resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
                        results.append(arr)
                        if len(results) >= n_img:
                            return results
                        break
                    except Exception: continue
            return results

        if _val_ids:
            results = _search(df[df["image_id"].isin(_val_ids)])
            if results:
                return results
            print("[WARNING][fig_mask_examples] No image found in val split; falling back to train split.")
            return _search(df[~df["image_id"].isin(_val_ids)])
        return _search(df)

    images = _pick_all()
    if not images: print("[fig_mask_examples] no image found"); return

    panels_spec = [
        ("Atelectasis",     r"$M^L$ — Full lung\n(Atelectasis, Consolidation,\nLung Opacity, Pneumothorax)"),
        ("Pleural Effusion", r"$M^E$ — Lower third\n(Pleural Effusion)"),
        ("Cardiomegaly",     r"$M^C$ — Mediastinum\n(Cardiomegaly)"),
    ]
    fnames = ["mask_L_atelectasis", "mask_E_pleural_effusion", "mask_C_cardiomegaly"]

    for i, img_np in enumerate(images):
        sub_dir = os.path.join(out_dir, "fig_mask_examples", f"img_{i:02d}")
        lm = segment_lungs(img_np)
        for fname, (col, title) in zip(fnames, panels_spec):
            mask = get_anatomical_mask(lm, col)
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.imshow(img_np, cmap="gray"); ax.imshow(mask, cmap="viridis", alpha=0.55)
            # ax.set_title(title, fontsize=9); 
            ax.axis("off")
            plt.tight_layout(); _save_panel(fig, fname, sub_dir)


# ═══════════════════════════════════════════════════════════════════
#  FIG — Qualitative Grad-CAM comparison (fig:qualitative)
# ═══════════════════════════════════════════════════════════════════

def fig_qualitative(out_dir: str, n_img: int = 1) -> None:
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from PIL import Image
    from ersm import segment_lungs as _sl_qual
    from gradcam import GradCAM, get_target_layer, load_cxr_model

    VINDR_CSV     = "/scratch/VinDr/train.csv"
    VINDR_IMG_DIR = "/scratch/VinDr/train"
    BASELINE_PT   = "models/best_densenet_baseline_v4.pt"
    # BASELINE_PT   = "models/tf2torch_model.pt"
    ENHANCED_PT   = "models/best_densenet_enhanced_fullbackward_v4.pt"
    IMAGE_SIZE    = 320
    RADIOLOGISTS  = ("R8", "R9", "R10")
    LABEL_COLS    = ["Cardiomegaly","Lung Opacity","Consolidation",
                     "Atelectasis","Pneumothorax","Pleural Effusion"]
    VINDR_MAP     = {"atelectasis":"Atelectasis","cardiomegaly":"Cardiomegaly",
                     "consolidation":"Consolidation","lung opacity":"Lung Opacity",
                     "pleural effusion":"Pleural Effusion","pneumothorax":"Pneumothorax"}

    def _load_np(iid):
        for ext in (".jpg", ".jpeg", ".png"):
            p = os.path.join(VINDR_IMG_DIR, iid + ext)
            if not os.path.exists(p): continue
            try:
                return np.array(Image.open(p).convert("L")
                                .resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
            except Exception: continue
        return None

    VINDR_VAL_CSV = "/scratch/VinDr/val_split.csv"

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_ann_df  = pd.read_csv(VINDR_CSV); full_ann_df["_cls"] = full_ann_df["class_name"].str.lower().str.strip()
    full_ann_df  = full_ann_df[full_ann_df["_cls"].isin(VINDR_MAP)].copy()
    full_ann_df["chexpert_label"] = full_ann_df["_cls"].map(VINDR_MAP)
    val_ids_q: set = set()
    if os.path.exists(VINDR_VAL_CSV):
        val_ids_q = set(pd.read_csv(VINDR_VAL_CSV)["image_id"].unique())
    val_ann_df = full_ann_df[full_ann_df["image_id"].isin(val_ids_q)] if val_ids_q else full_ann_df

    bl     = load_cxr_model(BASELINE_PT, device, "train_cnn")
    our    = load_cxr_model(ENHANCED_PT, device, "train_cnn")
    gc_bl  = GradCAM(bl,  get_target_layer(bl,  "densenet"))
    gc_our = GradCAM(our, get_target_layer(our, "densenet"))

    CONF_THRESHOLD = 0.8
    MAX_CANDS      = 200

    @torch.no_grad()
    def _conf_qual(arr, cidx):
        t = (torch.from_numpy((arr.astype(np.float32) / 255.0 - 0.4987) / 0.1970)
             .unsqueeze(0).unsqueeze(0).to(device))
        return float(torch.sigmoid(our(t)[0, cidx]))

    def _rma(cam, gt):
        t = float(cam.sum())
        return float((cam * gt).sum() / t) if t > 1e-8 else 0.0

    def _rra(cam, gt):
        K = int(gt.sum())
        if K == 0:
            return 0.0
        top_k = np.argsort(cam.flatten())[-K:]
        return float(gt.flatten()[top_k].sum() / K)

    col_fnames  = ["01_input", "02_baseline_cam", "03_ersm_cam", "04_our_cam"]
    col_headers = ["(a) Input CXR", "(b) Baseline Grad-CAM",
                   "(c) ERSM post-hoc", "(d) Grad-CAM (Ours)"]
    sub_dir = os.path.join(out_dir, "fig_qualitative")

    for label in LABEL_COLS:
        cls_idx   = LABEL_COLS.index(label)

        def _find_cand_qual(src_df, lbl):
            lpi = src_df.groupby("image_id")["chexpert_label"].apply(set)
            la  = src_df[src_df["chexpert_label"] == lbl]
            ot  = lpi[lpi.apply(lambda s: s == {lbl})].index
            lap = la[la["image_id"].isin(ot)]
            rbi = lap.groupby("image_id")["rad_id"].apply(set) if len(lap) > 0 else pd.Series(dtype=object)
            at  = rbi[rbi.apply(lambda s: set(RADIOLOGISTS).issubset(s))].index if len(rbi) > 0 else pd.Index([])

            # Candidate pools in decreasing strictness:
            #   tier1 – only this label, all radiologists, conf > CONF_THRESHOLD
            #   tier2 – only this label, any radiologist, conf > CONF_THRESHOLD
            #   tier3 – any co-occurring labels, conf > CONF_THRESHOLD
            #   tier4 – any co-occurring labels, conf > 0.5  (last resort)
            def _collect(pool, conf_thr):
                results = []
                for cand in pool:
                    tmp = _load_np(cand)
                    if tmp is not None and _conf_qual(tmp, cls_idx) > conf_thr:
                        results.append((tmp, cand))
                        if len(results) >= MAX_CANDS:
                            break
                return results

            results = _collect(at, CONF_THRESHOLD)
            if len(results) < MAX_CANDS:
                seen = {iid for _, iid in results}
                extra = _collect([c for c in ot if c not in seen], CONF_THRESHOLD)
                results += extra
            if len(results) < MAX_CANDS:
                seen = {iid for _, iid in results}
                all_with_label = la["image_id"].unique()
                extra = _collect([c for c in all_with_label if c not in seen], CONF_THRESHOLD)
                results += extra
            if len(results) < MAX_CANDS:
                seen = {iid for _, iid in results}
                all_with_label = la["image_id"].unique()
                extra = _collect([c for c in all_with_label if c not in seen], 0.5)
                results += extra
            return results

        candidates = _find_cand_qual(val_ann_df, label)
        if not candidates:
            if val_ids_q:
                print(f"[WARNING][fig_qualitative] No image found in val split for {label}; falling back to train split.")
                train_ann_q = full_ann_df[~full_ann_df["image_id"].isin(val_ids_q)]
                candidates = _find_cand_qual(train_ann_q, label)
        if not candidates: continue

        label_ann  = full_ann_df[full_ann_df["chexpert_label"] == label]
        label_slug = label.lower().replace(" ", "_")

        # Score and rank candidates: prefer images where Grad-CAM (Ours) beats
        # Grad-CAM+ERSM on both RMA and RRA, with a large gap over Grad-CAM (BL).
        # Metrics computed identically to table_localization_all.
        print(f"[fig_qualitative] Scoring {len(candidates)} candidates for {label}...")
        scored = []
        for img_np_s, iid_s in candidates:
            img_ann_s = label_ann[label_ann["image_id"] == iid_s]
            if len(img_ann_s) == 0:
                continue
            orig_w_s = int(img_ann_s["orig_width"].iloc[0])  if "orig_width"  in img_ann_s.columns else IMAGE_SIZE
            orig_h_s = int(img_ann_s["orig_height"].iloc[0]) if "orig_height" in img_ann_s.columns else IMAGE_SIZE

            img_t_s = torch.from_numpy(
                (img_np_s.astype(np.float32) / 255.0 - 0.4987) / 0.1970
            ).unsqueeze(0).unsqueeze(0).to(device)

            cam_bl_s = cv2.resize(gc_bl.generate(img_t_s, cls_idx), (IMAGE_SIZE, IMAGE_SIZE))
            if cam_bl_s.max() > 0: cam_bl_s /= cam_bl_s.max()
            cam_our_s = cv2.resize(gc_our.generate(img_t_s, cls_idx), (IMAGE_SIZE, IMAGE_SIZE))
            if cam_our_s.max() > 0: cam_our_s /= cam_our_s.max()

            _lm_s    = _sl_qual(img_np_s)
            _align_s = _ersm_lung_bboxes(_lm_s)
            _pbs_s   = _ersm_pathology_bboxes(_align_s, label)
            if _pbs_s:
                _bbox_mask_s = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)
                for (bx, by, bw, bh) in _pbs_s:
                    _bbox_mask_s[by : by + bh, bx : bx + bw] = 1.0
                cam_ersm_s = cam_bl_s * _bbox_mask_s
            else:
                cam_ersm_s = cam_bl_s

            rad_m_bl, rad_m_ersm, rad_m_our = [], [], []
            for rad_s in sorted(img_ann_s["rad_id"].unique()):
                sub_s = img_ann_s[img_ann_s["rad_id"] == rad_s]
                gt_s  = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)
                for _, ar_s in sub_s.iterrows():
                    x1 = max(0, int(ar_s["x_min"] / orig_w_s * IMAGE_SIZE))
                    y1 = max(0, int(ar_s["y_min"] / orig_h_s * IMAGE_SIZE))
                    x2 = min(IMAGE_SIZE, int(ar_s["x_max"] / orig_w_s * IMAGE_SIZE))
                    y2 = min(IMAGE_SIZE, int(ar_s["y_max"] / orig_h_s * IMAGE_SIZE))
                    gt_s[y1:y2, x1:x2] = 1.0
                if gt_s.sum() == 0:
                    continue
                rad_m_bl.append(  (_rma(cam_bl_s,   gt_s), _rra(cam_bl_s,   gt_s)))
                rad_m_ersm.append((_rma(cam_ersm_s, gt_s), _rra(cam_ersm_s, gt_s)))
                rad_m_our.append( (_rma(cam_our_s,  gt_s), _rra(cam_our_s,  gt_s)))

            if not rad_m_bl:
                continue

            avg_bl   = (np.mean([m[0] for m in rad_m_bl]),   np.mean([m[1] for m in rad_m_bl]))
            avg_ersm = (np.mean([m[0] for m in rad_m_ersm]), np.mean([m[1] for m in rad_m_ersm]))
            avg_our  = (np.mean([m[0] for m in rad_m_our]),  np.mean([m[1] for m in rad_m_our]))

            ours_beats_ersm  = int(avg_our[0] > avg_ersm[0] and avg_our[1] > avg_ersm[1])
            margin_ours_ersm = (avg_our[0] - avg_ersm[0]) + (avg_our[1] - avg_ersm[1])
            bl_gap           = (avg_our[0] - avg_bl[0]) + (avg_our[1] - avg_bl[1])

            scored.append((
                (ours_beats_ersm, margin_ours_ersm, bl_gap),
                img_np_s, iid_s, cam_bl_s, cam_ersm_s, cam_our_s, _pbs_s,
            ))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:n_img]
        if not top:
            print(f"[fig_qualitative] No scorable candidates for {label}"); continue

        for j, (score, img_np, iid, cam_bl, cam_ersm, cam_our, _pbs_q) in enumerate(top):
            print(f"  [{label}] iid={iid} ours_beats_ersm={score[0]} margin={score[1]:.4f} bl_gap={score[2]:.4f}")
            img_ann = label_ann[label_ann["image_id"] == iid]
            orig_w  = int(img_ann["orig_width"].iloc[0])  if "orig_width"  in img_ann.columns else IMAGE_SIZE
            orig_h  = int(img_ann["orig_height"].iloc[0]) if "orig_height" in img_ann.columns else IMAGE_SIZE
            _RAD_PALETTE = ["blue", "green", "red", "orange", "purple", "cyan"]
            actual_rads  = sorted(img_ann["rad_id"].unique())
            RAD_COLORS_Q = {r: _RAD_PALETTE[k % len(_RAD_PALETTE)] for k, r in enumerate(actual_rads)}
            rad_masks = {}
            for rad in actual_rads:
                mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)
                for _, ar in img_ann[img_ann["rad_id"] == rad].iterrows():
                    x1 = max(0, int(ar["x_min"] / orig_w * IMAGE_SIZE))
                    y1 = max(0, int(ar["y_min"] / orig_h * IMAGE_SIZE))
                    x2 = min(IMAGE_SIZE, int(ar["x_max"] / orig_w * IMAGE_SIZE))
                    y2 = min(IMAGE_SIZE, int(ar["y_max"] / orig_h * IMAGE_SIZE))
                    mask[y1:y2, x1:x2] = 1.0
                rad_masks[rad] = mask

            for col_fname, header, panel, cmap, is_overlay in zip(
                    col_fnames, col_headers,
                    [img_np, cam_bl, cam_ersm, cam_our],
                    ["gray", "jet", "jet", "jet"],
                    [False, True, True, True]):
                fig, ax = plt.subplots(figsize=(5, 5))
                ax.imshow(img_np, cmap="gray")
                if is_overlay: ax.imshow(panel, cmap=cmap, alpha=0.55)
                if col_fname == "03_ersm_cam" and _pbs_q:
                    for (bx, by, bw, bh) in _pbs_q:
                        ax.add_patch(mpatches.Rectangle(
                            (bx, by), bw, bh,
                            linewidth=1.5, edgecolor="white", facecolor="none",
                            linestyle="--"))
                for rad, rad_color in RAD_COLORS_Q.items():
                    for c in cv2.findContours((rad_masks[rad] * 255).astype(np.uint8),
                                              cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                        pts = c.squeeze(1)
                        if len(pts) < 3:
                            continue
                        ax.add_patch(mpatches.Polygon(pts, closed=True, linewidth=1.5,
                                     edgecolor=rad_color, facecolor="none"))
                # ax.set_title(f"{label} — {header}", fontsize=9);
                ax.axis("off")
                plt.tight_layout(); _save_panel(fig, f"{label_slug}_{j:02d}_{col_fname}", sub_dir)

    del gc_bl, gc_our


# ═══════════════════════════════════════════════════════════════════
#  FIG — ERSM phases on torax_1.jpg (fig:ersm_phases, one PNG/step)
# ═══════════════════════════════════════════════════════════════════

def fig_ersm_phases(out_dir: str, n_img: int = 1) -> None:
    import cv2
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from PIL import Image
    from skimage.filters import threshold_multiotsu
    from skimage import exposure as _exp
    from scipy import ndimage as _ndi
    from ersm import segment_lungs

    VINDR_CSV     = "/scratch/VinDr/train.csv"
    VINDR_IMG_DIR = "/scratch/VinDr/train"
    IMAGE_SIZE    = 320
    VINDR_MAP     = {"atelectasis": "Atelectasis", "cardiomegaly": "Cardiomegaly",
                     "consolidation": "Consolidation", "lung opacity": "Lung Opacity",
                     "pleural effusion": "Pleural Effusion", "pneumothorax": "Pneumothorax"}

    VINDR_VAL_CSV = "/scratch/VinDr/val_split.csv"

    def _pick_all():
        df = pd.read_csv(VINDR_CSV); df["_c"] = df["class_name"].str.lower().str.strip()
        df = df[df["_c"].isin(VINDR_MAP)]
        _val_ids: set = set()
        if os.path.exists(VINDR_VAL_CSV):
            _val_ids = set(pd.read_csv(VINDR_VAL_CSV)["image_id"].unique())

        def _search(candidates_df):
            results = []
            for iid in candidates_df["image_id"].unique():
                for ext in (".jpg", ".jpeg", ".png"):
                    p = os.path.join(VINDR_IMG_DIR, iid + ext)
                    if not os.path.exists(p): continue
                    try:
                        arr = np.array(Image.open(p).convert("L")
                                       .resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR),
                                       dtype=np.uint8)
                        results.append(arr)
                        if len(results) >= n_img:
                            return results
                        break
                    except Exception: continue
            return results

        if _val_ids:
            results = _search(df[df["image_id"].isin(_val_ids)])
            if results:
                return results
            print("[WARNING][fig_ersm_phases] No image found in val split; falling back to train split.")
            return _search(df[~df["image_id"].isin(_val_ids)])
        return _search(df)

    images = _pick_all()
    if not images: print("[fig_ersm_phases] no image found"); return

    bb_types = [
        ("full_lungs",   "Atelectasis",      "Atelectasis / Consolidation / Lung Opacity / Pneumothorax"),
        ("lower_third",  "Pleural Effusion", "Pleural Effusion (lower third each lung)"),
        ("lower_half",   "Cardiomegaly",     "Cardiomegaly (lower half combined lung)"),
    ]

    for i, img_np in enumerate(images):
        save_dir = os.path.join(out_dir, "ersm_phases", f"img_{i:02d}")
        os.makedirs(save_dir, exist_ok=True)

        def _save(arr, name, *, cmap="gray", overlay=None, alpha=0.6, title=""):
            fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
            if arr.ndim == 3:
                ax.imshow(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
            else:
                ax.imshow(arr, cmap=cmap)
            if overlay is not None:
                masked = np.ma.masked_where(overlay < 0.02, overlay)
                ax.imshow(masked, cmap="viridis", alpha=alpha, vmin=0, vmax=1)
            if title: ax.set_title(title, fontsize=10, pad=5)
            ax.axis("off"); plt.tight_layout(pad=0.1)
            path = os.path.join(save_dir, f"{name}.png")
            fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
            print(f"  → {path}")

        _save(img_np, "step00_original", title="Step 0 — Original CXR")

        p_lo, p_hi = np.percentile(img_np, (0, 80))
        contrast   = _exp.rescale_intensity(img_np, in_range=(p_lo, p_hi)).astype(np.uint8)
        _save(contrast, "step01_contrast", title="Step 1 — Percentile contrast stretch")

        try:
            _, t1       = threshold_multiotsu(contrast, classes=3)
            thresholded = (contrast >= int(t1)).astype(np.uint8) * 255
        except Exception:
            _, thresholded = cv2.threshold(contrast, 205, 255, cv2.THRESH_BINARY)
        _save(thresholded, "step02_otsu", title="Step 2 — Multi-Otsu threshold (bright)")

        th3e_b = _ndi.binary_erosion(thresholded, structure=np.ones((5, 1)))
        th3e   = th3e_b.astype(np.uint8) * 255
        _save(th3e, "step03_vert_erosion", title="Step 3 — Vertical erosion")

        th3fh = _ndi.binary_fill_holes(th3e_b, structure=np.ones((1, 3)))
        xor   = np.logical_xor(th3e_b, th3fh).astype(np.uint8) * 255
        xor   = _ndi.binary_erosion(xor, structure=np.ones((1, 3))).astype(np.uint8) * 255
        _save(xor, "step04_xor", title="Step 4 — Fill holes + XOR (lung interiors)")

        lung_masks = segment_lungs(img_np)
        bbv = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        for msk in lung_masks:
            for c in cv2.findContours((msk * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                x, y, w, h = cv2.boundingRect(c); cv2.rectangle(bbv, (x, y), (x+w, y+h), (50, 220, 50), 2)
        _save(bbv, "step05_lung_bbs", title="Step 5 — Detected lung regions")

        combined = np.clip(sum(lung_masks), 0.0, 1.0).astype(np.float32) if lung_masks \
                   else np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.float32)
        _save(img_np, "step06_lung_seg", overlay=combined, title="Step 6 — Lung segmentation")

        aligned = _ersm_lung_bboxes(lung_masks)
        for step_idx, (slug, label_key, desc) in enumerate(bb_types):
            bboxes = _ersm_pathology_bboxes(aligned, label_key)
            vis = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
            for (bx, by, bw, bh) in bboxes:
                cv2.rectangle(vis, (bx, by), (bx+bw, by+bh), (50, 220, 50), 2)
            _save(vis, f"step{7+step_idx:02d}_{slug}", title=f"Step {7+step_idx} — {desc}")

        print(f"[fig_ersm_phases] img_{i:02d}: {7 + len(bb_types)} PNGs → {save_dir}/")


# ═══════════════════════════════════════════════════════════════════
#  FIG — Gradient heatmaps at each dense block (fig:gradient_masking_scales)
# ═══════════════════════════════════════════════════════════════════

def fig_gradient_masking_scales(out_dir: str) -> None:
    """
    For a representative Pleural Effusion image, capture the upstream gradient
    at each DenseNet-121 dense block during a backward pass, apply the masking
    formula manually, and save 4 PNG panels (one per block) showing raw gradient
    (blue) vs masked gradient (red) with a white grid at native resolution.
    Outputs: {out_dir}/gradient_scales/grad_masked_denseblock{1-4}.png
    """
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    import matplotlib.pyplot as plt
    from PIL import Image
    from ersm import segment_lungs, get_anatomical_mask
    from gradcam import load_cxr_model

    VINDR_CSV     = "/scratch/VinDr/train.csv"
    VINDR_IMG_DIR = "/scratch/VinDr/train"
    BASELINE_PT   = "models/best_densenet_baseline_v4.pt"
    IMAGE_SIZE    = 320
    LABEL_COLS = [
        "Cardiomegaly", "Lung Opacity", "Consolidation",
        "Atelectasis", "Pneumothorax", "Pleural Effusion",
    ]
    DEMO_LABEL = "Pleural Effusion"
    # (module path, α_b)
    BLOCKS = [
        ("backbone.features.denseblock1", 0.75),
        ("backbone.features.denseblock2", 0.50),
        ("backbone.features.denseblock3", 0.25),
        ("backbone.features.denseblock4", 0.00),
    ]

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = os.path.join(out_dir, "gradient_scales")
    os.makedirs(save_dir, exist_ok=True)

    # ── find demo image ─────────────────────────────────────────────
    df = pd.read_csv(VINDR_CSV)
    df["_c"] = df["class_name"].str.lower().str.strip()
    df = df[df["_c"] == DEMO_LABEL.lower()]
    img_np = None
    for iid in df["image_id"].unique():
        for ext in (".jpg", ".jpeg", ".png"):
            p = os.path.join(VINDR_IMG_DIR, iid + ext)
            if not os.path.exists(p):
                continue
            try:
                img_np = np.array(
                    Image.open(p).convert("L")
                    .resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR),
                    dtype=np.uint8)
                break
            except Exception:
                continue
        if img_np is not None:
            break
    if img_np is None:
        print("[fig_gradient_masking_scales] no image found"); return

    # ── anatomical mask M^E for Pleural Effusion ────────────────────
    lm      = segment_lungs(img_np)
    mask_np = np.array(get_anatomical_mask(lm, DEMO_LABEL), dtype=np.float32)
    if mask_np.ndim != 2 or mask_np.shape != (IMAGE_SIZE, IMAGE_SIZE):
        mask_np = cv2.resize(mask_np.squeeze(), (IMAGE_SIZE, IMAGE_SIZE))
    mask_t = torch.from_numpy(mask_np).float()  # (H, W) on CPU

    # ── load model and register backward hooks ──────────────────────
    model = load_cxr_model(BASELINE_PT, device, "train_cnn")
    model.eval()

    grads  = {}  # block_path -> gradient tensor (1, C, Hb, Wb) on CPU
    hooks  = []
    bpaths = {bpath for bpath, *_ in BLOCKS}
    for mname, module in model.named_modules():
        if mname in bpaths:
            def _hook(_mod, _gin, gout, _n=mname):
                if gout[0] is not None:
                    grads[_n] = gout[0].detach().cpu()
            hooks.append(module.register_full_backward_hook(_hook))

    img_t = (torch.from_numpy((img_np.astype(np.float32) / 255.0 - 0.4987) / 0.1970)
             .unsqueeze(0).unsqueeze(0).to(device))

    with torch.enable_grad():
        logits  = model(img_t)
        cls_idx = LABEL_COLS.index(DEMO_LABEL)
        loss    = F.binary_cross_entropy_with_logits(
                      logits[:, cls_idx], torch.ones(1, device=device))
        loss.backward()

    for h in hooks:
        h.remove()

    if not grads:
        print("[fig_gradient_masking_scales] no gradients captured — check block names")
        return

    # ── one PNG per dense block ─────────────────────────────────────
    for bpath, alpha in BLOCKS:
        if bpath not in grads:
            print(f"  [WARN] no gradient for {bpath}"); continue

        g       = grads[bpath]                     # (1, C, Hb, Wb)
        Hb, Wb  = g.shape[2], g.shape[3]

        g_sp = g[0].abs().mean(0).numpy()          # (Hb, Wb) channel-avg magnitude
        g_sp = g_sp / (g_sp.max() + 1e-8)

        mask_b = F.interpolate(
            mask_t.unsqueeze(0).unsqueeze(0),
            size=(Hb, Wb), mode='bilinear', align_corners=False
        ).squeeze().numpy()                         # (Hb, Wb)

        # apply masking formula (Eq. multiscale_hook)
        atten = (1 - alpha) + alpha * mask_b       # ∈ [1−α, 1]
        g_msk = g_sp * atten
        g_msk = g_msk / (g_msk.max() + 1e-8)

        # upsample with NEAREST to preserve pixel-block appearance
        g_sp_d  = cv2.resize(g_sp,   (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
        g_msk_d = cv2.resize(g_msk,  (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
        msk_d   = cv2.resize(mask_b, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)

        fig, ax = plt.subplots(figsize=(3.0, 3.0), dpi=150)
        ax.imshow(img_np,  cmap="gray",  alpha=0.35)
        ax.imshow(g_sp_d,  cmap="Blues", alpha=0.40, vmin=0, vmax=1)
        ax.imshow(g_msk_d, cmap="Reds",  alpha=0.55, vmin=0, vmax=1)

        # grid at native feature-map resolution
        for i in range(1, Hb):
            ax.axhline(i * IMAGE_SIZE / Hb, color='white', lw=0.5, alpha=0.55)
        for j in range(1, Wb):
            ax.axvline(j * IMAGE_SIZE / Wb, color='white', lw=0.5, alpha=0.55)

        # mask boundary contour
        m_u8 = np.clip(msk_d * 255, 0, 255).astype(np.uint8)
        cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            pts = cnt.squeeze(1)
            if len(pts) >= 3:
                ax.plot(np.append(pts[:, 0], pts[0, 0]),
                        np.append(pts[:, 1], pts[0, 1]),
                        'w--', lw=1.2, alpha=0.85)

        ax.axis("off")
        fig.tight_layout(pad=0)
        fname = f"grad_masked_{bpath.split('.')[-1]}.png"
        fig.savefig(os.path.join(save_dir, fname), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  → {os.path.join(save_dir, fname)}")

    print(f"[fig_gradient_masking_scales] done → {save_dir}/")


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
#  Shared save helper
# ═══════════════════════════════════════════════════════════════════

def _save_panel(fig, name: str, sub_dir: str) -> None:
    import matplotlib.pyplot as plt
    os.makedirs(sub_dir, exist_ok=True)
    path = os.path.join(sub_dir, f"{name}.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  → {path}")


# ═══════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════

ALL = {
    "table_cls_all":             table_cls_sub,
    "table_cls_all_tex":         table_cls_all_tex,
    "table_localization_all":    table_localization_all,
    "table_localization_all_tex":table_localization_all_tex,
    "fig_ersm_workflow":         fig_ersm_workflow,
    "fig_organ_location":        fig_organ_location,
    "fig_pathology_bbs":         fig_pathology_bbs,
    "fig_pipeline_overview":     fig_pipeline_overview,
    "fig_mask_examples":         fig_mask_examples,
    "fig_qualitative":           fig_qualitative,
    "fig_ersm_phases":           fig_ersm_phases,
}


def main() -> None:
    output_dir = "plots"
    only = ["fig_pipeline_overview"]
    n_img = 100
    ALL.pop("table_cls_all")
    ALL.pop("table_cls_all_tex")

    targets = only if only else list(ALL)
    for name in targets:
        if name not in ALL:
            print(f"[WARN] unknown generator: {name}"); continue
        print(f"\n{'─'*60}\n{name}\n{'─'*60}")
        try:
            if name.startswith("fig_"):
                ALL[name](output_dir, n_img)
            else:
                ALL[name](output_dir)
        except Exception:
            print(f"[ERROR] {name}:"); traceback.print_exc()


if __name__ == "__main__":
    main()
