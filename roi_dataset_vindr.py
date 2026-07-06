"""
Generates a per-pathology ERSM mask dataset for ALL VinDr-CXR images.

Reads the per-annotation CSVs produced by split_vindr.py, aggregates them
to one row per image, computes 3 ERSM masks per image (one per mask group),
and writes a new CSV ready for finetune_vindr_enhanced.py.

GT rules (mirroring finetune_vindr.py and generate_paper_outputs.py):
    n_rads == 0  → GT=0, __mask=1  (confirmed absent)
    n_rads == 1  → GT=0, __mask=0  (ambiguous — excluded from loss)
    n_rads >= 2  → GT=1, __mask=1  (confirmed present)

All images in the split CSV are included (even "No Finding" images that carry
useful all-negative signal), unlike finetune_vindr.py which skips them.

Output CSV columns:
    img_path              – full path to the image file
    mask_<group_key>      – path to float32 ERSM mask .npy  (H×W, values in [0,1])
    cov_<group_key>       – fraction of binarised-positive pixels (threshold 0.5)
    std_<group_key>       – std of float mask values
    <label_col>           – GT label (0.0 or 1.0)
    __mask_<label_col>    – loss certainty mask (1.0 = include, 0.0 = uncertain)

<group_key> is the mask group name with spaces replaced by underscores.
"""

import os
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from train_cnn import CONFIG
from ersm import apply_ersm
from utils import MASK_GROUPS


# ------------------------------------------------------------------ #
#  CONFIG                                                              #
# ------------------------------------------------------------------ #
VINDR_CONFIG = {
    "output_dir":       "/scratch/VinDr/rois_all",
    "output_train_csv": "/scratch/VinDr/rois_all/train.csv",
    "output_val_csv":   "/scratch/VinDr/rois_all/val.csv",
    "train_csv":        "/scratch/VinDr/train_split.csv",
    "val_csv":          "/scratch/VinDr/val_split.csv",
    "vindr_img_dir":    "/scratch/VinDr/train",
    "image_size":       320,
    "num_workers":      48,
    "seed":             42,
}

LABEL_COLS = CONFIG["label_cols"]   # ["Cardiomegaly", "Lung Opacity", ...]

VINDR_MAP = {
    "atelectasis":      "Atelectasis",
    "cardiomegaly":     "Cardiomegaly",
    "consolidation":    "Consolidation",
    "lung opacity":     "Lung Opacity",
    "pleural effusion": "Pleural Effusion",
    "pneumothorax":     "Pneumothorax",
}


# ------------------------------------------------------------------ #
#  Per-image DataFrame from raw VinDr CSV                             #
# ------------------------------------------------------------------ #
def build_vindr_df(csv_path: str, img_dir: str) -> pd.DataFrame:
    """
    Aggregate the per-annotation VinDr CSV to one row per image.

    All image_ids present in the CSV are included (pivot reindexed so that
    images with only "No Finding" appear as all-negative, not missing).
    Images whose file cannot be found on disk are silently dropped.
    """
    raw = pd.read_csv(csv_path)
    raw["_cls"] = raw["class_name"].str.lower().str.strip()
    ann = raw[raw["_cls"].isin(VINDR_MAP)].copy()
    ann["label"] = ann["_cls"].map(VINDR_MAP)

    rad_counts = (
        ann.groupby(["image_id", "label"])["rad_id"]
        .nunique()
        .reset_index(name="n_rads")
    )
    pivot = (
        rad_counts
        .pivot(index="image_id", columns="label", values="n_rads")
        .fillna(0)
        .reindex(columns=LABEL_COLS, fill_value=0)
    )
    # Include every image_id in the CSV, even those with no VINDR_MAP annotation
    all_iids = raw["image_id"].unique()
    pivot = pivot.reindex(all_iids, fill_value=0)

    records = []
    for iid, row in pivot.iterrows():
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
                rec[col]              = 1.0
                rec[f"__mask_{col}"]  = 1.0
            elif n == 1:
                rec[col]              = 0.0
                rec[f"__mask_{col}"]  = 0.0   # ambiguous — excluded from loss
            else:
                rec[col]              = 0.0
                rec[f"__mask_{col}"]  = 1.0
        records.append(rec)

    return pd.DataFrame(records).reset_index(drop=True)


# ------------------------------------------------------------------ #
#  Dataset generation                                                  #
# ------------------------------------------------------------------ #
def generate_per_pathology_dataset(
    input_csv_path:  str,
    output_csv_path: str,
) -> None:
    """
    For every VinDr image, compute one ERSM mask per mask group and save it.
    No quality filtering; all masks are stored (zeros when ERSM fails).
    """
    output_dir = VINDR_CONFIG["output_dir"]
    image_size = VINDR_CONFIG["image_size"]
    img_dir    = VINDR_CONFIG["vindr_img_dir"]

    os.makedirs(output_dir, exist_ok=True)

    df = build_vindr_df(input_csv_path, img_dir)
    print(f"Processing {len(df)} images from {input_csv_path}")

    records: List[dict]      = []
    ersm_none_counts: Dict[str, int] = {g: 0 for g in MASK_GROUPS}

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Computing ERSM masks"):
        img_path = row["img_path"]
        img_id   = str(row["image_id"])

        try:
            pil_img = Image.open(img_path).convert("L")
            img_np  = np.array(
                pil_img.resize((image_size, image_size), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        except Exception:
            continue

        record: dict = {"img_path": img_path}

        for group in MASK_GROUPS:
            group_key = group.replace(" ", "_")
            mask_path = os.path.join(output_dir, f"{img_id}_{group_key}_mask.npy")

            if not os.path.exists(mask_path):
                anat_mask = apply_ersm(img_np, group)
                if anat_mask is None:
                    ersm_none_counts[group] += 1
                    anat_mask = np.zeros((image_size, image_size), dtype=np.float32)
                np.save(mask_path, anat_mask.astype(np.float32))
            else:
                anat_mask = np.load(mask_path)

            binary = anat_mask >= 0.5
            record[f"mask_{group_key}"] = mask_path
            record[f"cov_{group_key}"]  = float(binary.mean())
            record[f"std_{group_key}"]  = float(anat_mask.std())

        for col in LABEL_COLS:
            record[col]             = row[col]
            record[f"__mask_{col}"] = row[f"__mask_{col}"]

        records.append(record)

    out_df = pd.DataFrame(records)
    out_df.to_csv(output_csv_path, index=False)

    print(f"\nDataset saved to {output_dir}")
    print(f"  {len(out_df)} images processed")

    if any(n > 0 for n in ersm_none_counts.values()):
        print("\napply_ersm returned None (saved as zeros):")
        for col, n in sorted(ersm_none_counts.items()):
            if n > 0:
                print(f"  {col}: {n}")

    print("\nCoverage stats (mean ± std) per mask group:")
    for group in MASK_GROUPS:
        group_key = group.replace(" ", "_")
        cov_col   = f"cov_{group_key}"
        if cov_col in out_df.columns:
            m      = out_df[cov_col].mean()
            s      = out_df[cov_col].std()
            n_zero = (out_df[cov_col] == 0.0).sum()
            print(f"  {group}: {m:.3f} ± {s:.3f}  (zeros: {n_zero})")

    print("\nLabel stats:")
    for col in LABEL_COLS:
        pos = int(out_df[col].sum())
        unc = int((out_df[f"__mask_{col}"] == 0.0).sum())
        neg = len(out_df) - pos - unc
        print(f"  {col}: {pos} pos, {neg} neg, {unc} uncertain")


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    generate_per_pathology_dataset(
        input_csv_path  = VINDR_CONFIG["train_csv"],
        output_csv_path = VINDR_CONFIG["output_train_csv"],
    )
    generate_per_pathology_dataset(
        input_csv_path  = VINDR_CONFIG["val_csv"],
        output_csv_path = VINDR_CONFIG["output_val_csv"],
    )
