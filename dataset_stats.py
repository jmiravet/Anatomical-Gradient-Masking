"""
srun -p P2 -w C03 --cpus-per-task=8 --mem=32G python dataset_stats.py

Imprime estadísticas descriptivas de los datasets usados en train_cnn.py y
finetune_vindr.py: número total de muestras, dimensiones de las imágenes,
número de pacientes/estudios únicos, y muestras por cada una de las 6
patologías analizadas (Cardiomegaly, Lung Opacity, Consolidation,
Atelectasis, Pneumothorax, Pleural Effusion).

Los resultados se muestran por terminal y, además, se guardan en el fichero
de texto indicado por --output (por defecto dataset_data.txt).

No construye DataLoaders ni carga ningún modelo: solo lee los CSV y, por
defecto, abre TODAS las imágenes de cada split (train y val) directamente
desde disco para reportar sus dimensiones reales (usa --sample-size si el
dataset es muy grande y quieres una pasada más rápida). Reutiliza el mismo
filtrado y las mismas reglas de etiquetado que build_train_val_loaders()
(train_cnn.py) y build_vindr_df() (finetune_vindr.py), para que las cifras
coincidan con las que se usan realmente en entrenamiento.
"""

import argparse
import contextlib
import io
import os
import re
from collections import Counter
from typing import List, Optional

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from train_cnn import CONFIG
from finetune_vindr import FT_CONFIG, build_vindr_df, LABEL_COLS

PATIENT_RE = re.compile(r"(patient\d+)")

_out_file = None  # set in main(); when set, log() also writes to this file


def log(msg: str = "") -> None:
    print(msg)
    if _out_file is not None:
        print(msg, file=_out_file)


def image_dims(paths: List[str], sample_size: Optional[int] = None, seed: int = 0):
    """Abre imágenes y cuenta sus dimensiones. Si sample_size es None (o >= al
    total), procesa todas las imágenes; si no, toma una muestra aleatoria."""
    paths = list(paths)
    if sample_size is not None and 0 < sample_size < len(paths):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(paths), size=sample_size, replace=False)
        paths = [paths[i] for i in idx]

    dims = Counter()
    failed = 0
    for p in tqdm(paths, desc="  leyendo imágenes", unit="img"):
        try:
            with Image.open(p) as img:
                dims[img.size] += 1  # (width, height)
        except Exception:
            failed += 1
    return dims, failed, len(paths)


def print_header(title: str) -> None:
    log("\n" + "=" * 70)
    log(title)
    log("=" * 70)


def print_dims(dims: Counter, failed: int, n_checked: int) -> None:
    log(f"  Dimensiones de imagen ({n_checked} imágenes leídas, {failed} fallidas al abrir):")
    if not dims:
        log("    (sin datos)")
        return
    for (w, h), count in dims.most_common():
        log(f"    {w}x{h}: {count}")


def print_pathology_counts(df: pd.DataFrame, label_cols: List[str], mask_prefix: Optional[str] = "__mask_") -> None:
    for col in label_cols:
        pos = int((df[col] == 1).sum())
        mask_col = f"{mask_prefix}{col}" if mask_prefix else None
        if mask_prefix and mask_col in df.columns:
            uncertain = int((df[mask_col] == 0).sum())
            neg = len(df) - pos - uncertain
            log(f"  {col:<20s}: {pos:>7d} pos | {neg:>7d} neg | {uncertain:>6d} uncertain")
        else:
            neg = len(df) - pos
            log(f"  {col:<20s}: {pos:>7d} pos | {neg:>7d} neg")


def describe_chexpert_split(name: str, csv_path: str, sample_size: Optional[int]) -> None:
    print_header(f"CheXpert — {name}")

    if not os.path.exists(csv_path):
        log(f"  [WARN] CSV no encontrado: {csv_path}")
        return

    df = pd.read_csv(csv_path).copy()
    missing = [c for c in CONFIG["label_cols"] if c not in df.columns]
    if missing:
        log(f"  [WARN] Columnas de label ausentes: {missing}")
        return
    if CONFIG["image_col"] not in df.columns:
        log(f"  [WARN] Columna '{CONFIG['image_col']}' ausente")
        return

    df[CONFIG["image_col"]] = df[CONFIG["image_col"]].apply(
        lambda p: os.path.join(CONFIG["base_dir"], p)
    )

    if "Frontal/Lateral" in df.columns:
        df = df[df["Frontal/Lateral"] == "Frontal"].copy()

    df = df.dropna(subset=CONFIG["label_cols"], how="all").copy()

    is_train = name == "train"
    if is_train and "No Finding" in df.columns:
        no_finding_mask = df["No Finding"] == 1.0
        df.loc[no_finding_mask, CONFIG["label_cols"]] = 0.0

    u_ones = set(CONFIG.get("u_ones_labels", []))
    for col in CONFIG["label_cols"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        mask_col = f"__mask_{col}"
        if is_train:
            df[mask_col] = ((df[col] != -1) & df[col].notna()).astype(np.float32)
            df[col] = df[col].replace(-1, 1 if col in u_ones else 0)
        else:
            df[mask_col] = 1.0
            df[col] = df[col].replace(-1, 0)
        df[col] = df[col].fillna(0).astype(np.float32)
    df = df.reset_index(drop=True)

    patients = df[CONFIG["image_col"]].apply(
        lambda p: (PATIENT_RE.search(p).group(1) if PATIENT_RE.search(p) else None)
    )
    n_patients = patients.nunique(dropna=True)

    log(f"  Total muestras (imágenes): {len(df)}")
    log(f"  Pacientes únicos:          {n_patients}")

    dims, failed, n_sampled = image_dims(df[CONFIG["image_col"]].tolist(), sample_size)
    print_dims(dims, failed, n_sampled)

    log("  Muestras por patología:")
    print_pathology_counts(df, CONFIG["label_cols"], mask_prefix="__mask_")


def describe_vindr_split(name: str, csv_path: str, img_dir: str, sample_size: Optional[int]) -> None:
    print_header(f"VinDr-CXR — {name}")

    if not os.path.exists(csv_path):
        log(f"  [WARN] CSV no encontrado: {csv_path}")
        return

    with contextlib.redirect_stdout(io.StringIO()):
        df = build_vindr_df(csv_path, img_dir)

    n_patients = df["image_id"].nunique()

    log(f"  Total muestras (imágenes): {len(df)}")
    log(f"  Pacientes/estudios únicos: {n_patients}  (VinDr-CXR: 1 imagen == 1 estudio)")

    dims, failed, n_sampled = image_dims(df["img_path"].tolist(), sample_size)
    print_dims(dims, failed, n_sampled)

    log("  Muestras por patología:")
    print_pathology_counts(df, LABEL_COLS, mask_prefix="__mask_")


def main() -> None:
    global _out_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-size", type=int, default=None,
        help="Nº de imágenes a abrir por split para estimar dimensiones. "
             "Por defecto se abren TODAS las imágenes del split.",
    )
    parser.add_argument(
        "--output", type=str, default="dataset_data.txt",
        help="Fichero de texto donde se guardan los resultados (por defecto dataset_data.txt).",
    )
    args = parser.parse_args()

    with open(args.output, "w", encoding="utf-8") as f:
        _out_file = f

        describe_chexpert_split("train", CONFIG["train_csv_path"], args.sample_size)
        describe_chexpert_split("valid", CONFIG["val_csv_path"], args.sample_size)

        describe_vindr_split("train", FT_CONFIG["train_csv"], FT_CONFIG["vindr_img_dir"], args.sample_size)
        describe_vindr_split("val", FT_CONFIG["val_csv"], FT_CONFIG["vindr_img_dir"], args.sample_size)

    print(f"\nResultados guardados en: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
