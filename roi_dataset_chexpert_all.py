"""
Generates a per-pathology ERSM mask dataset for ALL frontal CheXpert images.

Unlike the previous union-mask version, this script:
  - Processes ALL frontal images regardless of pathology labels.
  - Computes one ERSM mask per pathology per image (N masks per image).
  - Saves every mask without quality filtering; coverage and std statistics
    are stored in the CSV so downstream consumers can apply their own thresholds.
  - If apply_ersm returns None the mask is stored as all-zeros (cov=0, std=0).

Output CSV columns:
    img_path            – original image path (absolute; no copy made)
    mask_<col_key>      – path to float32 ERSM mask .npy  (H×W, values in [0, 1])
    cov_<col_key>       – fraction of binarised-positive pixels (threshold 0.5)
    std_<col_key>       – std of float mask values
    <label_col_0> ...   – original CheXpert labels (numeric, -1 preserved)

<col_key> is the pathology name with spaces replaced by underscores.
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
CONFIG.update({
    "output_dir":       "/scratch/CheXpert-v1.0/rois_all",
    "output_train_csv": "/scratch/CheXpert-v1.0/rois_all/train.csv",
    "output_val_csv":   "/scratch/CheXpert-v1.0/rois_all/val.csv",
    "seed":             42,
    "num_workers":      48,
})


# ------------------------------------------------------------------ #
#  Dataset generation                                                  #
# ------------------------------------------------------------------ #
def generate_per_pathology_dataset(
    input_csv_path:  str,
    output_csv_path: str,
) -> None:
    """
    For every frontal image, compute one ERSM mask per pathology and save it.
    No quality filtering is applied; all masks are kept.
    """
    output_dir = CONFIG["output_dir"]
    image_size = CONFIG["image_size"]
    label_cols = CONFIG["label_cols"]

    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(input_csv_path).copy()
    df["Path"] = df["Path"].apply(lambda p: os.path.join(CONFIG["base_dir"], p))
    if "Frontal/Lateral" in df.columns:
        df = df[df["Frontal/Lateral"] == "Frontal"].copy()
    df = df.reset_index(drop=True)

    for col in label_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    records: List[dict] = []
    ersm_none_counts: Dict[str, int] = {g: 0 for g in MASK_GROUPS}

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Computing per-pathology ERSM masks"):
        img_path = row["Path"]
        if not os.path.exists(img_path):
            continue

        rel    = os.path.relpath(img_path, CONFIG["base_dir"])
        img_id = os.path.splitext(rel)[0].replace(os.sep, "_")

        try:
            pil_img = Image.open(img_path).convert("L")
            img_np  = np.array(
                pil_img.resize((image_size, image_size), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        except Exception:
            continue

        record: dict = {"img_path": img_path}

        # Compute 3 distinct ERSM masks (one per mask group) instead of 6.
        # Pathologies that share a mask geometry reuse the same file.
        for group in MASK_GROUPS:
            group_key = group.replace(" ", "_")
            mask_path = os.path.join(output_dir, f"{img_id}_{group_key}_mask.npy")

            if not os.path.exists(mask_path):
                # apply_ersm dispatches on the group name; "Lung" falls into
                # the else-branch of get_anatomical_mask → full lung union.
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

        for col in label_cols:
            record[col] = row.get(col, np.nan)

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

    # Coverage stats summary
    print("\nCoverage stats (mean ± std) per mask group:")
    for group in MASK_GROUPS:
        group_key = group.replace(" ", "_")
        cov_col   = f"cov_{group_key}"
        if cov_col in out_df.columns:
            m      = out_df[cov_col].mean()
            s      = out_df[cov_col].std()
            n_zero = (out_df[cov_col] == 0.0).sum()
            print(f"  {group}: {m:.3f} ± {s:.3f}  (zeros: {n_zero})")


# ------------------------------------------------------------------ #
#  Entry point                                                         #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    generate_per_pathology_dataset(
        input_csv_path  = CONFIG["train_csv_path"],
        output_csv_path = CONFIG["output_train_csv"],
    )
    generate_per_pathology_dataset(
        input_csv_path  = CONFIG["val_csv_path"],
        output_csv_path = CONFIG["output_val_csv"],
    )
