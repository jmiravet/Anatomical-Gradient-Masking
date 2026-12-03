#!/usr/bin/env python3
"""
Evaluation of the models trained with this repository, as reported in the paper.

Three evaluations, one subcommand each:

  classification  Per-pathology and macro ROC-AUC / PR-AUC on the CheXpert
                  train and validation splits, for any number of checkpoints of
                  the same backbone (paper Tables 4, 6 and 10).
  localization    Grad-CAM localization on VinDr-CXR against the radiologist
                  bounding boxes: RMA, RRA and IoU at 0.10 / 0.25 / 0.50 for four
                  methods (Baseline Grad-CAM, ERSM mask, Baseline Grad-CAM with
                  ERSM post-hoc correction, and the Grad-CAM of the AGM model),
                  over all positive images and at AGM-model confidence >= 0.8
                  and >= 0.9 (Tables 7 and 8).
  perturbation    Occlusion sensitivity, deletion / insertion and artifact
                  perturbation on VinDr-CXR, DenseNet-121 Baseline vs. AGM
                  (Table 9).

Results are printed to stdout; --output also writes them to a JSON file.

Examples
--------
  python evaluate.py classification --backbone densenet \\
      --checkpoint Baseline=models/best_densenet_baseline_v4.pt \\
      --checkpoint EAGLE=models/best_densenet_enhanced_fullbackward_v4.pt

  python evaluate.py localization --backbone deit_tiny \\
      --baseline models/best_deit_tiny_baseline_v1.pt \\
      --agm      models/best_deit_tiny_enhanced_fullbackward_v1.pt

  python evaluate.py perturbation \\
      --baseline models/best_densenet_baseline_v4.pt \\
      --agm      models/best_densenet_enhanced_fullbackward_v4.pt

CheXpert paths come from CONFIG in train_cnn.py / train_vit.py. VinDr-CXR is a
held-out test set: images are read from VINDR_IMG_DIR and boxes from VINDR_CSV
(the official train.csv, one row per radiologist box). Edit both below to match
your copy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import zlib


# ═══════════════════════════════════════════════════════════════════
#  Configuration
# ═══════════════════════════════════════════════════════════════════

VINDR_CSV     = "/scratch/VinDr/train.csv"
VINDR_IMG_DIR = "/scratch/VinDr/train"

# Pixel statistics of VinDr-CXR, used to normalise its images.
VINDR_MEAN = 0.4987
VINDR_STD  = 0.1970

RADIOLOGISTS = ("R8", "R9", "R10")

LABEL_COLS = [
    "Cardiomegaly", "Lung Opacity", "Consolidation",
    "Atelectasis", "Pneumothorax", "Pleural Effusion",
]
VINDR_TO_CHEXPERT = {
    "atelectasis": "Atelectasis", "cardiomegaly": "Cardiomegaly",
    "consolidation": "Consolidation", "lung opacity": "Lung Opacity",
    "pleural effusion": "Pleural Effusion", "pneumothorax": "Pneumothorax",
}

# source: training module whose build_model / CONFIG the checkpoints use.
# The ViT input is fixed to 224x224 by its patch16 positional embeddings.
BACKBONES = {
    "densenet":  {"source": "train_cnn", "image_size": 320, "cam": "cnn"},
    "deit_tiny": {"source": "train_vit", "image_size": 224, "cam": "vit"},
}

# ── localization ──
LOC_METHODS = ["Grad-CAM (Baseline)", "ERSM mask", "Grad-CAM+ERSM", "Grad-CAM (AGM)"]
LOC_METRICS = ["rma", "rra", "iou10", "iou25", "iou50"]
# (name, confidence floor). The floor applies to the AGM model's probability for
# the pathology on that image, and selects the images for all four methods.
# None keeps every ground-truth positive.
LOC_GROUPS = [("all positives", None), ("confidence >= 0.8", 0.8), ("confidence >= 0.9", 0.9)]

# ── perturbation ──
XAI_GROUPS     = [("confidence >= 0.8", 0.8), ("confidence >= 0.9", 0.9)]
XAI_ALL_GROUPS = [("all positives", None)]
XAI_DEFAULT_MAX_IMAGES = 200   # per pathology, after the confidence filter
XAI_SEED = 0

# Occlusion: 48/16 tiles 320 px exactly (18x18 = 324 positions, 3x overlap).
XAI_OCC_PATCH  = 48
XAI_OCC_STRIDE = 16
XAI_OCC_BATCH  = 64
XAI_OCC_FILL   = "mean"          # "mean" (per-image) or a 0-255 int

XAI_DELINS_STEPS      = 32       # probability-curve samples, plus the endpoint
XAI_DELINS_BLUR_SIGMA = 15.0     # insertion starts from this blur

XAI_ART_SIZE      = 48           # side of the pasted square, px at 320
XAI_ART_VALUE     = 255          # radio-opaque, saturated white
XAI_ART_POSITIONS = 3            # random positions sampled outside, and inside
XAI_ART_DILATE    = 15           # lung mask dilation before "outside" is decided

# Metrics scored against the radiologist boxes use the two-level average (mean
# per radiologist, then across radiologists); the rest are one value per image.
XAI_GT_METRICS  = ["occ_rma", "occ_sel", "occ_drop_in", "occ_drop_out"]
XAI_IMG_METRICS = ["del_auc", "ins_auc", "art_dprob", "art_capture", "art_dprob_in", "p_clean"]


# ═══════════════════════════════════════════════════════════════════
#  Shared helpers
# ═══════════════════════════════════════════════════════════════════

def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_vindr_annotations():
    """VinDr-CXR boxes of the six target pathologies, with a chexpert_label column."""
    import pandas as pd
    ann = pd.read_csv(VINDR_CSV)
    ann["_cls"] = ann["class_name"].str.lower().str.strip()
    ann = ann[ann["_cls"].isin(VINDR_TO_CHEXPERT)].copy()
    ann["chexpert_label"] = ann["_cls"].map(VINDR_TO_CHEXPERT)
    return ann


def load_vindr_image(iid: str, size: int):
    """Grayscale uint8 (size, size) array, or None if the image cannot be read."""
    import numpy as np
    from PIL import Image

    for ext in (".jpg", ".jpeg", ".png", ".dicom", ".dcm"):
        p = os.path.join(VINDR_IMG_DIR, iid + ext)
        if not os.path.exists(p):
            continue
        try:
            if ext in (".dicom", ".dcm"):
                import pydicom
                arr = pydicom.dcmread(p).pixel_array.astype(np.float32)
                arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
                pil = Image.fromarray(arr.astype(np.uint8)).convert("L")
            else:
                pil = Image.open(p).convert("L")
        except Exception:
            continue
        return np.array(pil.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
    return None


def vindr_tensor(img_u8, device):
    """uint8 (H, W) or (B, H, W) -> normalised (B, 1, H, W) tensor on device."""
    import torch
    a = img_u8.astype("float32") / 255.0
    if a.ndim == 2:
        a = a[None]
    return torch.from_numpy((a - VINDR_MEAN) / VINDR_STD).unsqueeze(1).to(device)


def radiologist_masks(img_ann, size: int) -> dict:
    """One binary (size, size) box mask per radiologist with a non-empty box."""
    import numpy as np
    orig_w = int(img_ann["orig_width"].iloc[0])  if "orig_width"  in img_ann.columns else size
    orig_h = int(img_ann["orig_height"].iloc[0]) if "orig_height" in img_ann.columns else size
    out = {}
    for rad in RADIOLOGISTS:
        rows = img_ann[img_ann["rad_id"] == rad]
        if rows.empty:
            continue
        m = np.zeros((size, size), dtype=np.float32)
        for _, r in rows.iterrows():
            x1 = max(0,    int(r["x_min"] / orig_w * size))
            y1 = max(0,    int(r["y_min"] / orig_h * size))
            x2 = min(size, int(r["x_max"] / orig_w * size))
            y2 = min(size, int(r["y_max"] / orig_h * size))
            m[y1:y2, x1:x2] = 1.0
        if m.sum() > 0:
            out[rad] = m
    return out


def rma(cam, gt) -> float:
    """Relevance Mass Accuracy: fraction of the saliency mass inside the box."""
    t = float(cam.sum())
    return float((cam * gt).sum() / t) if t > 1e-8 else 0.0


def rra(cam, gt) -> float:
    """Relevance Rank Accuracy: fraction of the top-K salient pixels inside the box, K = box area."""
    import numpy as np
    k = int(gt.sum())
    if k == 0:
        return 0.0
    top_k = np.argsort(cam.flatten())[-k:]
    return float(gt.flatten()[top_k].sum() / k)


def iou_at(cam, gt, tau: float) -> float:
    """IoU between the saliency map binarised at tau and the box mask."""
    pred = (cam >= tau).astype("float32")
    tp = float((pred * gt).sum())
    fp = float((pred * (1 - gt)).sum())
    fn = float(((1 - pred) * gt).sum())
    return tp / (tp + fp + fn + 1e-8)


def build_cam(model, backbone: str):
    """Grad-CAM at the layer AGM trains against: denseblock4 or blocks[-1].norm1."""
    from gradcam import GradCAM, ViTGradCAM, get_num_prefix_tokens, get_patch_grid, get_target_layer
    if BACKBONES[backbone]["cam"] == "vit":
        return ViTGradCAM(model, get_target_layer(model, backbone),
                          get_patch_grid(model), get_num_prefix_tokens(model))
    return GradCAM(model, get_target_layer(model, backbone))


def cam_at(gc, img_t, cls_idx: int, size: int):
    """Grad-CAM upsampled to the input resolution and normalised by its maximum."""
    import cv2
    cam = cv2.resize(gc.generate(img_t, cls_idx), (size, size))
    m = cam.max()
    return cam / m if m > 0 else cam


def agm_scores(model, image_ids, size: int, device) -> dict:
    """Per-image sigmoid probabilities of a model, {iid: {pathology: p}}."""
    import torch
    from tqdm import tqdm
    scores = {}
    for iid in tqdm(sorted(image_ids), desc="Scoring", leave=False):
        img_np = load_vindr_image(iid, size)
        if img_np is None:
            continue
        with torch.no_grad():
            p = model(vindr_tensor(img_np, device)).sigmoid().float().cpu().numpy()[0]
        scores[iid] = {c: float(p[i]) for i, c in enumerate(LABEL_COLS)}
    return scores


def two_level_mean(df, cols) -> dict:
    """Mean per radiologist, then unweighted mean across radiologists."""
    agg = df.groupby("rad")[cols].mean().mean()
    return {c: float(agg[c]) for c in cols}


def _clean(o):
    """NaN -> None, recursively, so the result is valid JSON."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and math.isnan(o):
        return None
    return o


def _save(results: dict, path: str | None) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(results), f, indent=2)
    print(f"\nResults written to {path}")


def _fmt(v) -> str:
    return "  n/a " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"


# ═══════════════════════════════════════════════════════════════════
#  Classification (CheXpert)
# ═══════════════════════════════════════════════════════════════════

def run_classification(args) -> dict:
    """
    ROC-AUC and PR-AUC per pathology and macro average, without augmentation.

    Uses compute_multilabel_metrics from the training script, with the same
    label handling as training: on the train split uncertain labels are mapped
    with U-Ones / U-Zeros and excluded from that pathology's AUC; on the
    validation split (radiologist consensus) uncertain labels count as negative.
    All checkpoints are scored on the same batches in a single pass.
    """
    import importlib

    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import v2 as transforms
    from tqdm import tqdm
    from gradcam import load_cxr_model

    source = BACKBONES[args.backbone]["source"]
    # Only train_cnn / train_vit: the AGM scripts rewrite CONFIG at import time.
    train_mod = importlib.import_module(source)
    CONFIG = train_mod.CONFIG
    labels = CONFIG["label_cols"]
    device = _device()

    models = {}
    for name, path in args.checkpoint:
        meta = torch.load(path, map_location="cpu", weights_only=False)
        ckpt_labels = meta.get("label_cols")
        if ckpt_labels is not None and list(ckpt_labels) != list(labels):
            raise ValueError(f"[{name}] checkpoint label_cols {ckpt_labels} != {labels}")
        del meta
        models[name] = load_cxr_model(path, device, source)
        models[name].eval()
        print(f"[{name}] {path}")

    class _CheXpertDataset(Dataset):
        def __init__(self, df, transform):
            self.df, self.transform = df.reset_index(drop=True), transform
            self.mask_cols = [f"__mask_{c}" for c in labels]

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            image = self.transform(Image.open(row[CONFIG["image_col"]]).convert("L"))
            y = torch.from_numpy(row[labels].values.astype(np.float32))
            m = torch.from_numpy(row[self.mask_cols].values.astype(np.float32))
            return image, y, m

    eval_transforms = transforms.Compose([
        transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.449], std=[0.226]),
    ])

    def _prepare(csv_path: str, is_train: bool):
        df = pd.read_csv(csv_path).copy()
        df[CONFIG["image_col"]] = df[CONFIG["image_col"]].apply(
            lambda p: os.path.join(CONFIG["base_dir"], p))
        if "Frontal/Lateral" in df.columns:
            df = df[df["Frontal/Lateral"] == "Frontal"].copy()
        df = df.dropna(subset=labels, how="all").copy()
        if is_train:
            if "No Finding" in df.columns:
                df.loc[df["No Finding"] == 1.0, labels] = 0.0
            u_ones = set(CONFIG.get("u_ones_labels", []))
            for col in labels:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                # 1 = label known, 0 = uncertain -> excluded from that pathology's AUC
                df[f"__mask_{col}"] = ((df[col] != -1) & df[col].notna()).astype(np.float32)
                df[col] = df[col].replace(-1, 1 if col in u_ones else 0).fillna(0).astype(np.float32)
        else:
            for col in labels:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                df[f"__mask_{col}"] = 1.0
                df[col] = df[col].replace(-1, 0).fillna(0).astype(np.float32)
        return df.reset_index(drop=True)

    split_csv = {"train": (CONFIG["train_csv_path"], True), "val": (CONFIG["val_csv_path"], False)}
    loader_kwargs = dict(batch_size=CONFIG["batch_size"], num_workers=args.num_workers,
                         pin_memory=torch.cuda.is_available(), shuffle=False)

    results = {"backbone": args.backbone,
               "checkpoints": {n: p for n, p in args.checkpoint}, "splits": {}}
    for split in args.splits:
        csv_path, is_train = split_csv[split]
        loader = DataLoader(_CheXpertDataset(_prepare(csv_path, is_train), eval_transforms),
                            **loader_kwargs)

        logits = {name: [] for name in models}
        y_all, m_all = [], []
        with torch.no_grad():
            for images, y, m in tqdm(loader, desc=f"CheXpert {split}"):
                images = images.to(device, non_blocking=True)
                for name, model in models.items():
                    logits[name].append(model(images).float().cpu())
                y_all.append(y)
                m_all.append(m)
        y_true = torch.cat(y_all)
        masks = torch.cat(m_all).numpy()

        split_res = {}
        print(f"\n=== CheXpert {split} ({len(y_true)} images) ===")
        for name, chunks in logits.items():
            met = train_mod.compute_multilabel_metrics(
                y_true, torch.cat(chunks), labels, threshold=CONFIG["threshold"], masks=masks)
            split_res[name] = {
                "macro_roc_auc": met["macro_roc_auc"],
                "macro_pr_auc":  met["macro_pr_auc"],
                "per_label": {r["label"]: {k: r[k] for k in ("roc_auc", "pr_auc", "positives", "negatives")}
                              for r in met["per_label"]},
            }
            print(f"\n[{name}]")
            for lab, r in split_res[name]["per_label"].items():
                print(f"  {lab:18s} ROC-AUC {_fmt(r['roc_auc'])}  PR-AUC {_fmt(r['pr_auc'])}"
                      f"  (pos {r['positives']}, neg {r['negatives']})")
            print(f"  {'Macro avg.':18s} ROC-AUC {_fmt(met['macro_roc_auc'])}  PR-AUC {_fmt(met['macro_pr_auc'])}")
        results["splits"][split] = split_res
    return results


# ═══════════════════════════════════════════════════════════════════
#  Localization (VinDr-CXR)
# ═══════════════════════════════════════════════════════════════════

def run_localization(args) -> dict:
    """
    RMA, RRA and IoU@tau of four saliency maps against every radiologist box.

    Candidates are the ground-truth positives: every image a radiologist drew a
    box on for that pathology. The AGM model's probability only selects the
    subsets of the confidence groups, and all four methods are always scored on
    the same images. Each (image, radiologist) pair is one record; a group's
    value is the mean per radiologist, then the mean across radiologists.
    """
    import numpy as np
    import pandas as pd
    from tqdm import tqdm
    from ersm import apply_ersm, intersect_cam_with_mask
    from gradcam import load_cxr_model

    bb = BACKBONES[args.backbone]
    size, device = bb["image_size"], _device()

    ann = load_vindr_annotations()
    bl  = load_cxr_model(args.baseline, device, bb["source"])
    agm = load_cxr_model(args.agm,      device, bb["source"])
    gc_bl, gc_agm = build_cam(bl, args.backbone), build_cam(agm, args.backbone)
    print(f"[Baseline] {args.baseline}\n[AGM]      {args.agm}")

    scores = agm_scores(agm, ann["image_id"].unique(), size, device)

    records = []
    for label in LABEL_COLS:
        cls_idx = LABEL_COLS.index(label)
        label_ann = ann[ann["chexpert_label"] == label]
        ids = sorted(label_ann["image_id"].unique())
        for iid in tqdm(ids, desc=label):
            img_np = load_vindr_image(iid, size)
            if img_np is None:
                continue
            gts = radiologist_masks(label_ann[label_ann["image_id"] == iid], size)
            if not gts:
                continue
            img_t = vindr_tensor(img_np, device)

            cam_bl  = cam_at(gc_bl,  img_t, cls_idx, size)
            cam_agm = cam_at(gc_agm, img_t, cls_idx, size)

            # ERSM: the anatomical mask alone, and as a post-hoc correction of
            # the Baseline Grad-CAM.
            ersm_m = apply_ersm(img_np, label)
            if ersm_m is not None:
                cam_ersm = intersect_cam_with_mask(cam_bl, ersm_m)
                if cam_ersm is None:
                    cam_ersm = cam_bl
                elif cam_ersm.max() > 0:
                    cam_ersm = cam_ersm / cam_ersm.max()
                ersm_only = np.array(ersm_m, dtype=np.float32)
                if ersm_only.shape != (size, size):
                    import cv2
                    ersm_only = cv2.resize(ersm_only, (size, size))
            else:
                cam_ersm  = cam_bl
                ersm_only = np.zeros((size, size), np.float32)

            maps = dict(zip(LOC_METHODS, (cam_bl, ersm_only, cam_ersm, cam_agm)))
            prob = scores.get(iid, {}).get(label, 0.0)
            for rad, gt in gts.items():
                for method, cam in maps.items():
                    records.append({
                        "iid": iid, "pathology": label, "method": method, "rad": rad,
                        "prob_agm": prob,
                        "rma": rma(cam, gt), "rra": rra(cam, gt),
                        "iou10": iou_at(cam, gt, 0.10),
                        "iou25": iou_at(cam, gt, 0.25),
                        "iou50": iou_at(cam, gt, 0.50),
                    })
    del gc_bl, gc_agm
    df = pd.DataFrame(records)

    results = {"backbone": args.backbone, "baseline": args.baseline, "agm": args.agm,
               "image_size": size, "groups": {}}
    for gname, thr in LOC_GROUPS:
        sub_g = df if thr is None else df[df["prob_agm"] >= thr]
        print(f"\n=== {gname} ===")
        gres = {}
        for label in LABEL_COLS:
            sub_l = sub_g[sub_g["pathology"] == label]
            n_img = int(sub_l["iid"].nunique())
            print(f"\n{label} ({n_img} images)")
            gres[label] = {"n_images": n_img}
            for method in LOC_METHODS:
                sub = sub_l[sub_l["method"] == method]
                vals = (two_level_mean(sub, LOC_METRICS) if not sub.empty
                        else {m: float("nan") for m in LOC_METRICS})
                gres[label][method] = vals
                print(f"  {method:20s} " + "  ".join(f"{m.upper()} {_fmt(vals[m])}" for m in LOC_METRICS))
        results["groups"][gname] = gres
    return results


# ═══════════════════════════════════════════════════════════════════
#  Perturbation-based explainability (VinDr-CXR, DenseNet-121)
# ═══════════════════════════════════════════════════════════════════

def run_perturbation(args) -> dict:
    """
    Occlusion sensitivity (Zeiler & Fergus, 2014): a 48x48 occluder slides over
    the image and the drop in the target probability forms a saliency map that
    does not depend on Grad-CAM. RMA_occ scores it against the radiologist
    boxes; Sel contrasts the mean drop inside and outside the boxes, per unit
    of clean probability.

    Deletion / insertion (Petsiuk et al., 2018): pixels are removed (towards
    mid-grey) or restored (from a blurred copy) in decreasing order of each
    model's own Grad-CAM, and the probability curve is integrated.

    Artifact perturbation: a saturated 48x48 square is pasted at positions that
    miss the dilated lung segmentation. |dp| is the change in probability and
    Cap the extra Grad-CAM mass that moves onto the square. The same square
    pasted inside the lungs (art_dprob_in) is kept as a control.

    Images are ground-truth positives whose AGM-model probability passes the
    group's confidence floor; the same images are used for both models.
    """
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    from tqdm import tqdm
    from ersm import segment_lungs
    from gradcam import load_cxr_model

    SZ, device = BACKBONES["densenet"]["image_size"], _device()
    groups = XAI_ALL_GROUPS if args.all_positives else XAI_GROUPS
    if args.max_images is None:
        cap = None if args.all_positives else XAI_DEFAULT_MAX_IMAGES
    else:
        cap = args.max_images if args.max_images > 0 else None
    rng = np.random.default_rng(XAI_SEED)

    @torch.no_grad()
    def _probs(model, batch_t, cls_idx, chunk=XAI_OCC_BATCH):
        out = []
        for i in range(0, batch_t.shape[0], chunk):
            out.append(model(batch_t[i:i + chunk]).sigmoid()[:, cls_idx].float().cpu().numpy())
        return np.concatenate(out)

    def _occlusion_map(model, base_t, cls_idx, p_clean, fill_norm):
        """Pixel-level mean probability drop under the sliding occluder (signed)."""
        pos = list(range(0, SZ - XAI_OCC_PATCH + 1, XAI_OCC_STRIDE))
        if pos[-1] + XAI_OCC_PATCH < SZ:
            pos.append(SZ - XAI_OCC_PATCH)
        coords = [(y, x) for y in pos for x in pos]
        acc = np.zeros((SZ, SZ), np.float32)
        cnt = np.zeros((SZ, SZ), np.float32)
        for i in range(0, len(coords), XAI_OCC_BATCH):
            chunk = coords[i:i + XAI_OCC_BATCH]
            batch = base_t.repeat(len(chunk), 1, 1, 1).clone()
            for j, (y, x) in enumerate(chunk):
                batch[j, :, y:y + XAI_OCC_PATCH, x:x + XAI_OCC_PATCH] = fill_norm
            drops = p_clean - _probs(model, batch, cls_idx)
            for (y, x), d in zip(chunk, drops):
                acc[y:y + XAI_OCC_PATCH, x:x + XAI_OCC_PATCH] += d
                cnt[y:y + XAI_OCC_PATCH, x:x + XAI_OCC_PATCH] += 1.0
        return acc / np.maximum(cnt, 1.0)

    def _del_ins(model, base_t, blur_t, cls_idx, sal):
        """Deletion and insertion AUCs, both in [0, 1]."""
        n = SZ * SZ
        order = np.argsort(-sal.reshape(-1), kind="stable")
        keep = torch.zeros(XAI_DELINS_STEPS + 1, n, dtype=torch.bool)
        for s in range(1, XAI_DELINS_STEPS + 1):
            keep[s, order[:int(round(n * s / XAI_DELINS_STEPS))]] = True
        keep = keep.view(-1, 1, SZ, SZ).to(device)
        fill = torch.full_like(base_t, (0.5 - VINDR_MEAN) / VINDR_STD)
        p_del = _probs(model, torch.where(keep, fill,   base_t), cls_idx)
        p_ins = _probs(model, torch.where(keep, base_t, blur_t), cls_idx)

        def _auc(p):   # trapezoid over an evenly spaced curve on [0, 1]
            return float((p.sum() - 0.5 * (p[0] + p[-1])) / XAI_DELINS_STEPS)
        return _auc(p_del), _auc(p_ins)

    def _anatomy_mask(img_np):
        """Dilated union of the segmented lungs, or None if segmentation fails."""
        masks = segment_lungs(img_np)
        if not masks:
            return None
        union = np.maximum.reduce(masks)
        if union.max() <= 0:
            return None
        k = np.ones((XAI_ART_DILATE, XAI_ART_DILATE), np.uint8)
        return (cv2.dilate((union > 0.5).astype(np.uint8), k) > 0).astype(np.float32)

    def _artifact_positions(anat, local_rng):
        """Top-left corners of squares fully outside, and well inside, the anatomy."""
        S, area = XAI_ART_SIZE, float(XAI_ART_SIZE ** 2)
        integral = cv2.integral(anat.astype(np.float32))
        step = max(XAI_ART_SIZE // 4, 1)
        outs, ins = [], []
        for y in range(0, SZ - S + 1, step):
            for x in range(0, SZ - S + 1, step):
                cover = (integral[y + S, x + S] - integral[y, x + S]
                         - integral[y + S, x] + integral[y, x]) / area
                if cover <= 0.01:
                    outs.append((y, x))
                elif cover >= 0.90:
                    ins.append((y, x))

        def _pick(cands):
            if not cands:
                return []
            idx = local_rng.choice(len(cands), size=min(XAI_ART_POSITIONS, len(cands)), replace=False)
            return [cands[int(i)] for i in np.atleast_1d(idx)]
        return _pick(outs), _pick(ins)

    def _paste(img_np, y, x):
        out = img_np.copy()
        out[y:y + XAI_ART_SIZE, x:x + XAI_ART_SIZE] = XAI_ART_VALUE
        return out

    # ── models and image selection ──
    ann = load_vindr_annotations()
    models = {"Baseline": load_cxr_model(args.baseline, device, "train_cnn"),
              "AGM":      load_cxr_model(args.agm,      device, "train_cnn")}
    cams = {}
    for name, model in models.items():
        model.eval()
        cams[name] = build_cam(model, "densenet")
    print(f"[Baseline] {args.baseline}\n[AGM]      {args.agm}")

    floors = [t for _, t in groups if t is not None]
    thr_min = min(floors) if len(floors) == len(groups) else 0.0
    scores = agm_scores(models["AGM"], ann["image_id"].unique(), SZ, device)

    work = []
    for label in LABEL_COLS:
        ids = sorted(ann[ann["chexpert_label"] == label]["image_id"].unique())
        n_pos = len(ids)
        if thr_min > 0.0:
            ids = [i for i in ids if scores.get(i, {}).get(label, 0.0) >= thr_min]
        n_kept = len(ids)
        if cap is not None and len(ids) > cap:
            sel = rng.choice(len(ids), size=cap, replace=False)
            ids = [ids[int(i)] for i in sorted(sel)]
        work += [(label, LABEL_COLS.index(label), i, scores[i][label]) for i in ids]
        print(f"[{label}] {n_pos} positives, {n_kept} at confidence >= {thr_min}, {len(ids)} used")

    # ── per-image perturbations ──
    gt_records, img_records, n_no_anat = [], [], 0
    for label, cls_idx, iid, prob in tqdm(work, desc="Perturbing"):
        img_np = load_vindr_image(iid, SZ)
        if img_np is None:
            continue
        gts = radiologist_masks(
            ann[(ann["chexpert_label"] == label) & (ann["image_id"] == iid)], SZ)
        if not gts:
            continue
        base_t = vindr_tensor(img_np, device)
        blur_t = vindr_tensor(cv2.GaussianBlur(img_np, (0, 0), XAI_DELINS_BLUR_SIGMA), device)
        fill_u8 = float(img_np.mean()) if XAI_OCC_FILL == "mean" else float(XAI_OCC_FILL)
        fill_norm = (fill_u8 / 255.0 - VINDR_MEAN) / VINDR_STD

        anat = _anatomy_mask(img_np)
        if anat is None:
            n_no_anat += 1
            out_pos, in_pos = [], []
        else:
            seed = zlib.crc32(f"{iid}|{label}".encode())
            out_pos, in_pos = _artifact_positions(anat, np.random.default_rng(seed))

        for name, model in models.items():
            p_clean = float(_probs(model, base_t, cls_idx)[0])

            drop = _occlusion_map(model, base_t, cls_idx, p_clean, fill_norm)
            sal_occ = np.maximum(drop, 0.0)
            for rad, gt in gts.items():
                inside, outside = gt > 0.5, gt <= 0.5
                gt_records.append({
                    "pathology": label, "method": name, "iid": iid, "rad": rad, "prob_agm": prob,
                    "occ_rma": rma(sal_occ, gt),
                    "occ_sel": float(drop[inside].mean() - drop[outside].mean()) / max(p_clean, 1e-6),
                    "occ_drop_in":  float(drop[inside].mean()),
                    "occ_drop_out": float(drop[outside].mean()),
                })

            cam_clean = cam_at(cams[name], base_t, cls_idx, SZ)
            del_auc, ins_auc = _del_ins(model, base_t, blur_t, cls_idx, cam_clean)

            cam_tot = float(cam_clean.sum())
            d_out, capture, d_in = [], [], []
            for (y, x) in out_pos:
                art_t = vindr_tensor(_paste(img_np, y, x), device)
                d_out.append(abs(float(_probs(model, art_t, cls_idx)[0]) - p_clean))
                cam_art = cam_at(cams[name], art_t, cls_idx, SZ)
                a_tot = float(cam_art.sum())
                f_art = (float(cam_art[y:y + XAI_ART_SIZE, x:x + XAI_ART_SIZE].sum()) / a_tot
                         if a_tot > 1e-8 else 0.0)
                f_cln = (float(cam_clean[y:y + XAI_ART_SIZE, x:x + XAI_ART_SIZE].sum()) / cam_tot
                         if cam_tot > 1e-8 else 0.0)
                capture.append(f_art - f_cln)   # excess mass: a patch owns its area anyway
            for (y, x) in in_pos:
                p_in = float(_probs(model, vindr_tensor(_paste(img_np, y, x), device), cls_idx)[0])
                d_in.append(abs(p_in - p_clean))

            img_records.append({
                "pathology": label, "method": name, "iid": iid, "prob_agm": prob, "p_clean": p_clean,
                "del_auc": del_auc, "ins_auc": ins_auc,
                "art_dprob":    float(np.mean(d_out))   if d_out   else np.nan,
                "art_capture":  float(np.mean(capture)) if capture else np.nan,
                "art_dprob_in": float(np.mean(d_in))    if d_in    else np.nan,
            })
    del cams

    gt_df, img_df = pd.DataFrame(gt_records), pd.DataFrame(img_records)
    if gt_df.empty or img_df.empty:
        raise RuntimeError("no image passed the selection; nothing to aggregate")

    # ── aggregate per pathology, then macro average over pathologies ──
    results = {"baseline": args.baseline, "agm": args.agm, "max_images_per_pathology": cap,
               "n_lung_segmentation_failures": n_no_anat, "groups": {}}
    for gname, thr in groups:
        lo = -1.0 if thr is None else thr
        g_gt  = gt_df[gt_df["prob_agm"] >= lo]
        g_img = img_df[img_df["prob_agm"] >= lo]
        print(f"\n=== {gname} ===")
        gres = {}
        for label in LABEL_COLS + ["Macro avg."]:
            gres[label] = {}
            for name in models:
                if label == "Macro avg.":
                    per = [gres[l][name] for l in LABEL_COLS]
                    vals = {k: float(np.nanmean([p[k] for p in per]))
                            if any(not math.isnan(p[k]) for p in per) else float("nan")
                            for k in XAI_GT_METRICS + XAI_IMG_METRICS}
                    vals["n_images"] = int(sum(p["n_images"] for p in per))
                else:
                    s_gt  = g_gt[(g_gt["pathology"] == label) & (g_gt["method"] == name)]
                    s_img = g_img[(g_img["pathology"] == label) & (g_img["method"] == name)]
                    vals = (two_level_mean(s_gt, XAI_GT_METRICS) if not s_gt.empty
                            else {k: float("nan") for k in XAI_GT_METRICS})
                    vals.update({k: float(s_img[k].mean()) if not s_img.empty else float("nan")
                                 for k in XAI_IMG_METRICS})
                    vals["n_images"] = int(s_img["iid"].nunique())
                gres[label][name] = vals
            print(f"\n{label}")
            for name in models:
                v = gres[label][name]
                print(f"  {name:8s} (n={v['n_images']:4d})  RMA_occ {_fmt(v['occ_rma'])}  Sel {_fmt(v['occ_sel'])}"
                      f"  Del {_fmt(v['del_auc'])}  Ins {_fmt(v['ins_auc'])}"
                      f"  |dp| {_fmt(v['art_dprob'])}  Cap {_fmt(v['art_capture'])}")
        results["groups"][gname] = gres
    return results


# ═══════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════

def _named_checkpoint(s: str):
    if "=" not in s:
        raise argparse.ArgumentTypeError("expected NAME=PATH, e.g. Baseline=models/best_densenet_baseline_v4.pt")
    name, path = s.split("=", 1)
    return name, path


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate trained CXR models (classification, "
                                             "localization, perturbation-based explainability).")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("classification", help="ROC-AUC / PR-AUC on CheXpert")
    p.add_argument("--backbone", choices=list(BACKBONES), default="densenet")
    p.add_argument("--checkpoint", type=_named_checkpoint, action="append", required=True,
                   metavar="NAME=PATH", help="checkpoint to evaluate; repeat for several models")
    p.add_argument("--splits", nargs="+", choices=["train", "val"], default=["train", "val"])
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--output", help="optional JSON file for the results")

    p = sub.add_parser("localization", help="Grad-CAM localization on VinDr-CXR")
    p.add_argument("--backbone", choices=list(BACKBONES), default="densenet")
    p.add_argument("--baseline", required=True, help="checkpoint trained without AGM")
    p.add_argument("--agm", required=True, help="checkpoint trained with AGM")
    p.add_argument("--output", help="optional JSON file for the results")

    p = sub.add_parser("perturbation", help="perturbation-based explainability on VinDr-CXR (DenseNet-121)")
    p.add_argument("--baseline", required=True, help="DenseNet-121 checkpoint trained without AGM")
    p.add_argument("--agm", required=True, help="DenseNet-121 checkpoint trained with AGM")
    p.add_argument("--all-positives", action="store_true",
                   help="use every positive image instead of the confidence >= 0.8 / 0.9 subsets")
    p.add_argument("--max-images", type=int, default=None,
                   help=f"images per pathology (default {XAI_DEFAULT_MAX_IMAGES}, "
                        "or all with --all-positives; 0 = no limit)")
    p.add_argument("--output", help="optional JSON file for the results")

    args = ap.parse_args()
    run = {"classification": run_classification,
           "localization":   run_localization,
           "perturbation":   run_perturbation}[args.command]
    _save(run(args), args.output)


if __name__ == "__main__":
    main()
