"""
split_vindr.py – Split VinDr train.csv into train_split.csv and val_split.csv.

Splitting unit: image (no image appears in both splits).
Strategy: multi-label iterative stratification (Sechidis et al. 2011) so each
pathology is represented in roughly the same proportion in both splits.

A label is considered positive for an image when >= 2 radiologists annotated it
(same rule used throughout the rest of the pipeline).

Usage:
    python split_vindr.py
    python split_vindr.py --csv /scratch/VinDr/train.csv --val_frac 0.2 --seed 42

Outputs (same directory as the input CSV):
    train_split.csv   – original rows for training images
    val_split.csv     – original rows for validation images
"""

import argparse
import os

import numpy as np
import pandas as pd

VINDR_MAP = {
    "atelectasis":      "Atelectasis",
    "cardiomegaly":     "Cardiomegaly",
    "consolidation":    "Consolidation",
    "lung opacity":     "Lung Opacity",
    "pleural effusion": "Pleural Effusion",
    "pneumothorax":     "Pneumothorax",
}
LABEL_COLS = sorted(set(VINDR_MAP.values()))


def build_image_label_matrix(raw: pd.DataFrame):
    """
    Returns (image_ids, Y) where Y is a binary int8 matrix (n_images, n_labels).
    Entry Y[i, j] = 1 iff >= 2 radiologists annotated label j for image i.
    All image_ids present in raw are included (even those with no annotations).
    """
    raw = raw.copy()
    raw["_cls"] = raw["class_name"].str.lower().str.strip()
    ann = raw[raw["_cls"].isin(VINDR_MAP)].copy()
    ann["label"] = ann["_cls"].map(VINDR_MAP)

    rad_counts = (
        ann.groupby(["image_id", "label"])["rad_id"]
        .nunique()
        .reset_index(name="n_rads")
    )
    pivot = (
        rad_counts.pivot(index="image_id", columns="label", values="n_rads")
        .fillna(0)
        .reindex(columns=LABEL_COLS, fill_value=0)
    )
    # Include all image_ids (some have no annotated pathologies)
    all_iids = raw["image_id"].unique()
    pivot = pivot.reindex(all_iids, fill_value=0)

    image_ids = pivot.index.tolist()
    Y = (pivot.values >= 2).astype(np.int8)
    return image_ids, Y


def iterative_stratification(image_ids, Y, val_frac: float, seed: int):
    """
    Sechidis et al. (2011) iterative stratification for multi-label data.

    Y: binary int8 matrix (n_images, n_labels)
    Returns (train_ids, val_ids)
    """
    rng = np.random.default_rng(seed)
    n, k = len(image_ids), Y.shape[1]

    desired_val   = np.round(Y.sum(axis=0) * val_frac).astype(int)
    desired_train = Y.sum(axis=0).astype(int) - desired_val

    assignments = np.full(n, -1, dtype=int)  # 0 = train, 1 = val
    unassigned  = list(range(n))
    Y_work      = Y.astype(float).copy()

    while unassigned:
        counts  = Y_work[unassigned].sum(axis=0)
        nonzero = np.nonzero(counts)[0]

        if len(nonzero) == 0:
            # Remaining images carry no labels → distribute proportionally
            n_rem      = len(unassigned)
            n_val_done = int((assignments == 1).sum())
            n_val_need = max(0, int(round(n * val_frac)) - n_val_done)
            perm = rng.permutation(n_rem)
            for k_idx, list_pos in enumerate(perm):
                assignments[unassigned[list_pos]] = 1 if k_idx < n_val_need else 0
            break

        rarest     = nonzero[np.argmin(counts[nonzero])]
        candidates = [i for i in unassigned if Y_work[i, rarest] > 0]

        for ci in candidates:
            dv = int(desired_val[rarest])
            dt = int(desired_train[rarest])
            if dv > dt:
                sub = 1
            elif dt > dv:
                sub = 0
            else:
                sub = int(rng.integers(0, 2))

            assignments[ci] = sub
            unassigned.remove(ci)

            for j in range(k):
                if Y_work[ci, j] > 0:
                    if sub == 1:
                        desired_val[j]   = max(0, desired_val[j]   - 1)
                    else:
                        desired_train[j] = max(0, desired_train[j] - 1)

        Y_work[:, rarest] = 0.0

    train_ids = [image_ids[i] for i in range(n) if assignments[i] != 1]
    val_ids   = [image_ids[i] for i in range(n) if assignments[i] == 1]
    return train_ids, val_ids


def print_split_stats(train_ids, val_ids, Y, image_ids):
    id_to_idx = {iid: i for i, iid in enumerate(image_ids)}
    train_idx = [id_to_idx[iid] for iid in train_ids]
    val_idx   = [id_to_idx[iid] for iid in val_ids]
    Y_train   = Y[train_idx]
    Y_val     = Y[val_idx]

    print(f"\n{'='*60}")
    print(f"Split summary  (total {len(image_ids)} images)")
    print(f"  Train: {len(train_ids)}   Val: {len(val_ids)}")
    print(f"  Val fraction: {len(val_ids)/len(image_ids)*100:.1f}%")
    print(f"\n{'Label':<22} {'Train+':>8} {'Val+':>6} {'Val%':>6}")
    print("-" * 46)
    for j, label in enumerate(LABEL_COLS):
        nt = int(Y_train[:, j].sum())
        nv = int(Y_val[:, j].sum())
        pct = nv / (nt + nv) * 100 if (nt + nv) > 0 else 0.0
        print(f"  {label:<20} {nt:>8} {nv:>6} {pct:>5.1f}%")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",      default="/scratch/VinDr/train.csv")
    parser.add_argument("--val_frac", type=float, default=0.20)
    parser.add_argument("--seed",     type=int,   default=42)
    args = parser.parse_args()

    print(f"Reading {args.csv} ...")
    raw = pd.read_csv(args.csv)

    image_ids, Y = build_image_label_matrix(raw)
    print(f"Total images: {len(image_ids)}")

    train_ids, val_ids = iterative_stratification(image_ids, Y, args.val_frac, args.seed)
    print_split_stats(train_ids, val_ids, Y, image_ids)

    out_dir = os.path.dirname(os.path.abspath(args.csv))
    train_ids_set = set(train_ids)
    val_ids_set   = set(val_ids)

    train_csv = raw[raw["image_id"].isin(train_ids_set)].reset_index(drop=True)
    val_csv   = raw[raw["image_id"].isin(val_ids_set)].reset_index(drop=True)

    train_path = os.path.join(out_dir, "train_split.csv")
    val_path   = os.path.join(out_dir, "val_split.csv")
    train_csv.to_csv(train_path, index=False)
    val_csv.to_csv(val_path, index=False)
    print(f"Wrote {train_path}  ({len(train_csv)} rows)")
    print(f"Wrote {val_path}  ({len(val_csv)} rows)")


if __name__ == "__main__":
    main()
