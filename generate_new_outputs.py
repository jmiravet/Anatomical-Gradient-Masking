#!/usr/bin/env python3
"""
Generate the tables of the NEW experiments (the ones not covered by
generate_paper_outputs.py, which is left untouched).

Each generator is fully self-contained (imports + paths inside), same
convention as generate_paper_outputs.py.

Usage:
    srun -p P2 -w c03 --ntasks=1 --gpus=1 --cpus-per-task=12 --mem=64G \
         python generate_ablation_outputs.py --only table_cls_ablation table_cls_ablation_tex

    python generate_new_outputs.py                            # only DEFAULT (see below)
    python generate_ablation_outputs.py --out_dir plots       # default out dir

Generators:
    table_cls_ablation      - Per-pathology + macro ROC-AUC and PR-AUC on
                              CheXpert Train/Val for three models:
                                BL       baseline CNN            (train_cnn.py)
                                Ours     anatomical gradient mask (train_cnn_agm.py)
                                Ablation random binary backward mask
                                         (train_cnn_random_mask.py)
    table_cls_ablation_tex  - LaTeX render of the CSV above
    table_batch_timing      - Wall-clock cost of ONE training batch, broken down
                              into forward / backward / optimiser, with the
                              backward split into each of its passes, for:
                                BL       one backward, no masking
                                AGM-full one FULL backward per mask group
                                         (the previous AGM implementation)
                                Ours     grouped backwards truncated at the cut
                                         + one shared backward (current)
    table_batch_timing_tex  - LaTeX render of the timing CSV
    table_explainability    - Perturbation-based explainability on the same
                              VinDr images as table_localization_all
                              (generate_paper_outputs.py), for BL and Ours:
                                occlusion sensitivity  (Zeiler & Fergus 2014)
                                deletion / insertion   (Petsiuk et al. 2018)
                                artifact perturbation  (invariance to a
                                                        radio-opaque marker
                                                        pasted outside the lungs)
    table_explainability_tex - LaTeX render of that CSV
    vindr_eval_counts       - Per backbone (DenseNet-121, DeiT-Tiny), threshold
                              (0.8, 0.9) and pathology, number of VinDr-CXR
                              (image, pathology) pairs in the localisation
                              evaluation: Baseline prob >= threshold and a
                              radiologist box (vindr_eval_counts.json)
    table_bootstrap         - Bootstrap 95% confidence intervals for every
                              per-pathology and macro ROC-AUC / PR-AUC on the
                              202-image CheXpert val split, plus a PAIRED
                              bootstrap test of Ours - BL (same resample scores
                              both models), Holm-adjusted across pathologies.
                              Caches the per-image predictions, so re-running
                              with other settings needs no GPU.
    table_bootstrap_tex     - LaTeX render, one table per metric
    table_localization_allpos - table_localization_all from
                              generate_paper_outputs.py (RMA, RRA,
                              IoU@.10/.25/.50 per pathology and method,
                              two-level radiologist average, no
                              intervals) plus a third column group over
                              EVERY ground-truth positive, not just the
                              confidence-filtered ones
    table_localization_allpos_vit - the same for DeiT-Tiny
    table_localization_bootstrap - Same bootstrap analysis applied to the
                              VinDr localisation metrics (RMA, RRA,
                              IoU@.10/.25/.50) of table_localization_all,
                              for its four methods at both confidence
                              thresholds. Clustered by image, since the
                              three radiologists annotate the same
                              radiograph. Caches the per-record metrics.
    table_localization_bootstrap_tex - LaTeX render, one table per threshold
    system_info             - Execution environment of the node: OS, Python,
                              PyTorch / CUDA / cuDNN, NVIDIA driver, GPUs, CPU,
                              RAM, SLURM allocation and package versions
                              (system_info.json + system_info.txt)

The three models are evaluated in a SINGLE pass over each split (one image
decode, three forward passes), which is what makes adding a third method cheap.
Metrics come from train_cnn.compute_multilabel_metrics, the same function that
produced the published table, with the same no-augmentation eval transform and
the same uncertainty masking (uncertain train labels are excluded per pathology),
so the BL and Ours columns are directly comparable with table_cls_all.csv.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import traceback


# ═══════════════════════════════════════════════════════════════════
#  Checkpoints
# ═══════════════════════════════════════════════════════════════════

MODELS = {
    # name        exact path                                          fallback glob
    "BL":       ("models/last_densenet_baseline_v4.pt",               ""),
    "Ours":     ("models/best_densenet_enhanced_fullbackward_v4.pt",  ""),
    "Ablation": ("models/last_densenet_random_mask_v4.pt",            ""),
}

# Order of the method columns in the CSV and in the LaTeX table.
METHOD_ORDER = ["BL", "Ours", "Ablation"]

# Set to an int to evaluate on a random subsample of the CheXpert train split
# (debugging only; the paper numbers use the full split).
MAX_TRAIN_IMAGES: int | None = None


# ═══════════════════════════════════════════════════════════════════
#  Batch-timing benchmark (table_batch_timing)
# ═══════════════════════════════════════════════════════════════════

# No checkpoint is needed: the timing depends on tensor shapes and on the
# backward schedule, not on the learned weights, so the batch is synthetic and
# the script runs without the CheXpert CSVs.
TIMING_MODEL:      "str | None" = None   # None -> CONFIG["model_name"]
TIMING_IMAGE_SIZE: "int | None" = None   # None -> CONFIG["image_size"]
# Kept small so the benchmark fits on any GPU. The RATIO between methods is
# essentially batch-size independent; set this to CONFIG["batch_size"] (128) to
# report the absolute cost at training scale — that needs ~8x more GPU memory.
TIMING_BATCH_SIZE: int = 16
TIMING_ITERS:      int = 20              # measured iterations
TIMING_WARMUP:     int = 5               # untimed iterations (cuDNN autotuning)

TIMING_METHOD_ORDER = ["BL", "AGM-full", "Ours"]
TIMING_METHOD_DESC = {
    "BL":       "single backward, no gradient masking",
    "AGM-full": "one full backward per mask group (previous implementation)",
    "Ours":     "grouped backwards truncated at the cut + one shared backward",
}


def _resolve_ckpt(name: str, path: str, pattern: str) -> str:
    """Exact path if it exists, else the most recent checkpoint matching the glob."""
    if os.path.exists(path):
        return path
    matches = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    if not matches:
        raise FileNotFoundError(
            f"[{name}] no checkpoint at {path} and nothing matching {pattern!r}. "
            "Train the model first or edit MODELS at the top of this file."
        )
    print(f"[{name}] {path} not found -> using most recent match: {matches[0]}")
    return matches[0]


# ═══════════════════════════════════════════════════════════════════
#  TABLE - CheXpert Train/Val classification, BL vs Ours vs Ablation
# ═══════════════════════════════════════════════════════════════════

def table_cls_ablation(out_dir: str) -> None:
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import v2 as transforms
    from tqdm import tqdm
    from gradcam import load_cxr_model
    # train_cnn only: importing train_cnn_agm or train_cnn_random_mask would
    # rewrite CONFIG["train_csv_path"] to the ROI CSV at import time.
    from train_cnn import CONFIG, compute_multilabel_metrics

    LABEL_COLS = CONFIG["label_cols"]
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------ #
    #  Models                                                             #
    # ------------------------------------------------------------------ #
    models: dict = {}
    provenance: dict = {}
    for name in METHOD_ORDER:
        path, pattern = MODELS[name]
        ckpt_path = _resolve_ckpt(name, path, pattern)

        meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_labels = meta.get("label_cols")
        if ckpt_labels is not None and list(ckpt_labels) != list(LABEL_COLS):
            raise ValueError(
                f"[{name}] checkpoint label_cols {ckpt_labels} != CONFIG label_cols "
                f"{LABEL_COLS}; the columns of the table would not line up."
            )
        provenance[name] = {
            "checkpoint":   ckpt_path,
            "run_name":     meta.get("run_name") or meta.get("config", {}).get("run_name"),
            "model_name":   meta.get("model_name") or meta.get("config", {}).get("model_name"),
            "epoch":        meta.get("epoch"),
            "best_val_auc": meta.get("best_val_auc"),
        }
        del meta

        models[name] = load_cxr_model(ckpt_path, device, "train_cnn")
        models[name].eval()
        print(f"[{name}] {ckpt_path} | {provenance[name]}")

    # ------------------------------------------------------------------ #
    #  CheXpert eval loaders (no augmentation)                            #
    # ------------------------------------------------------------------ #
    class _CheXpertDataset(Dataset):
        def __init__(self, df, transform):
            self.df         = df.reset_index(drop=True)
            self.transform  = transform
            self.label_cols = LABEL_COLS
            self.mask_cols  = [f"__mask_{c}" for c in LABEL_COLS]

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row    = self.df.iloc[idx]
            image  = self.transform(Image.open(row[CONFIG["image_col"]]).convert("L"))
            labels = torch.from_numpy(row[self.label_cols].values.astype(np.float32))
            mask   = torch.from_numpy(row[self.mask_cols].values.astype(np.float32))
            return image, labels, mask

    eval_transforms = transforms.Compose([
        transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.449], std=[0.226]),
    ])

    def _prepare(csv_path: str, is_train: bool) -> "pd.DataFrame":
        df = pd.read_csv(csv_path).copy()
        df[CONFIG["image_col"]] = df[CONFIG["image_col"]].apply(
            lambda p: os.path.join(CONFIG["base_dir"], p)
        )
        if "Frontal/Lateral" in df.columns:
            df = df[df["Frontal/Lateral"] == "Frontal"].copy()
        df = df.dropna(subset=LABEL_COLS, how="all").copy()

        if is_train:
            if "No Finding" in df.columns:
                df.loc[df["No Finding"] == 1.0, LABEL_COLS] = 0.0
            u_ones = set(CONFIG.get("u_ones_labels", []))
            for col in LABEL_COLS:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                # 1 = label known, 0 = uncertain -> excluded from that pathology's AUC
                df[f"__mask_{col}"] = ((df[col] != -1) & df[col].notna()).astype(np.float32)
                df[col] = df[col].replace(-1, 1 if col in u_ones else 0).fillna(0).astype(np.float32)
        else:
            for col in LABEL_COLS:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                df[f"__mask_{col}"] = 1.0
                df[col] = df[col].replace(-1, 0).fillna(0).astype(np.float32)
        return df.reset_index(drop=True)

    train_df = _prepare(CONFIG["train_csv_path"], is_train=True)
    valid_df = _prepare(CONFIG["val_csv_path"],   is_train=False)

    if MAX_TRAIN_IMAGES is not None and len(train_df) > MAX_TRAIN_IMAGES:
        train_df = train_df.sample(
            n=MAX_TRAIN_IMAGES, random_state=CONFIG["seed"]
        ).reset_index(drop=True)
        print(f"[warn] train split subsampled to {MAX_TRAIN_IMAGES} images")

    loader_kwargs = dict(
        batch_size=CONFIG["batch_size"], num_workers=CONFIG["num_workers"],
        pin_memory=torch.cuda.is_available(), shuffle=False,
    )
    loaders = {
        "CheXpert_Train": DataLoader(_CheXpertDataset(train_df, eval_transforms), **loader_kwargs),
        "CheXpert_Val":   DataLoader(_CheXpertDataset(valid_df, eval_transforms), **loader_kwargs),
    }

    # ------------------------------------------------------------------ #
    #  One pass per split, all three models scored on the same batches    #
    # ------------------------------------------------------------------ #
    def _evaluate_all(loader, split: str) -> dict:
        logits = {name: [] for name in models}
        labels_all, masks_all = [], []

        with torch.no_grad():
            for images, labels, mask in tqdm(loader, desc=split):
                images = images.to(device, non_blocking=True)
                for name, model in models.items():
                    logits[name].append(model(images).float().cpu())
                labels_all.append(labels)
                masks_all.append(mask)

        y_true = torch.cat(labels_all)
        masks  = torch.cat(masks_all).numpy()
        return {
            name: compute_multilabel_metrics(
                y_true, torch.cat(chunks), LABEL_COLS,
                threshold=CONFIG["threshold"], masks=masks,
            )
            for name, chunks in logits.items()
        }

    metrics = {split: _evaluate_all(loader, split) for split, loader in loaders.items()}

    # ------------------------------------------------------------------ #
    #  CSV                                                                #
    # ------------------------------------------------------------------ #
    def _fmt(v) -> str:
        return "nan" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{v:.4f}"

    def _per_label(m, col, key):
        return next(r for r in m["per_label"] if r["label"] == col)[key]

    rows = []
    for col in LABEL_COLS:
        row = {"Pathology": col}
        for split in loaders:
            for metric, key in (("ROC", "roc_auc"), ("PR", "pr_auc")):
                for name in METHOD_ORDER:
                    row[f"{split}_{metric}_{name}"] = _fmt(_per_label(metrics[split][name], col, key))
        for split in loaders:
            row[f"{split}_pos"] = _per_label(metrics[split][METHOD_ORDER[0]], col, "positives")
            row[f"{split}_neg"] = _per_label(metrics[split][METHOD_ORDER[0]], col, "negatives")
        rows.append(row)

    macro = {"Pathology": "Macro avg."}
    for split in loaders:
        for metric, key in (("ROC", "macro_roc_auc"), ("PR", "macro_pr_auc")):
            for name in METHOD_ORDER:
                macro[f"{split}_{metric}_{name}"] = _fmt(metrics[split][name][key])
    for split in loaders:
        macro[f"{split}_pos"] = sum(r[f"{split}_pos"] for r in rows)
        macro[f"{split}_neg"] = sum(r[f"{split}_neg"] for r in rows)
    rows.append(macro)

    result = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "table_cls_ablation.csv")
    result.to_csv(csv_path, index=False)

    with open(os.path.join(out_dir, "table_cls_ablation_models.json"), "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)

    print(result.to_string(index=False))
    print(f"[table_cls_ablation] -> {csv_path}")


# ═══════════════════════════════════════════════════════════════════
#  TABLE (TEX) - LaTeX render of table_cls_ablation.csv
# ═══════════════════════════════════════════════════════════════════

def table_cls_ablation_tex(out_dir: str) -> None:
    import math
    import pandas as pd

    CSV_PATH = os.path.join(out_dir, "table_cls_ablation.csv")
    TEX_PATH = os.path.join(out_dir, "table_cls_ablation.tex")

    PATHOLOGY_ORDER = [
        "Atelectasis", "Cardiomegaly", "Consolidation",
        "Lung Opacity", "Pleural Effusion", "Pneumothorax",
    ]
    SPLITS  = [("CheXpert_Train", "CheXpert Train"), ("CheXpert_Val", "CheXpert Val")]
    METRICS = [("ROC", "ROC-AUC"), ("PR", "PR-AUC")]

    df = pd.read_csv(CSV_PATH).set_index("Pathology")
    n_methods = len(METHOD_ORDER)

    def _val(row, col):
        try:
            v = float(row[col])
            return None if math.isnan(v) else v
        except (ValueError, TypeError, KeyError):
            return None

    def _group_cells(row, split, metric):
        """One metric group: the three methods, best of them in bold."""
        vals = {m: _val(row, f"{split}_{metric}_{m}") for m in METHOD_ORDER}
        present = [v for v in vals.values() if v is not None]
        best = max(present) if present else None
        cells = []
        for m in METHOD_ORDER:
            v = vals[m]
            if v is None:
                cells.append("---")
            elif best is not None and abs(v - best) < 1e-9:
                cells.append(f"\\textbf{{{v * 100:.1f}\\%}}")
            else:
                cells.append(f"{v * 100:.1f}\\%")
        return cells

    def _row_tex(row):
        cells = []
        for split, _ in SPLITS:
            for metric, _ in METRICS:
                cells.extend(_group_cells(row, split, metric))
        return " & ".join(cells)

    n_cols = len(SPLITS) * len(METRICS) * n_methods
    L = [r"\begin{tabular}{l" + "c" * n_cols + "}", r"\toprule"]

    # Split header
    span = len(METRICS) * n_methods
    L.append(
        " & ".join([""] + [f"\\multicolumn{{{span}}}{{c}}{{\\textbf{{{h}}}}}" for _, h in SPLITS])
        + r" \\"
    )
    L.append("".join(
        f"\\cmidrule(lr){{{2 + i * span}-{1 + (i + 1) * span}}}" for i in range(len(SPLITS))
    ))

    # Metric header
    metric_cells = []
    for _ in SPLITS:
        for _, h in METRICS:
            metric_cells.append(f"\\multicolumn{{{n_methods}}}{{c}}{{\\textbf{{{h}}}}}")
    L.append(" & ".join([""] + metric_cells) + r" \\")
    L.append("".join(
        f"\\cmidrule(lr){{{2 + i * n_methods}-{1 + (i + 1) * n_methods}}}"
        for i in range(len(SPLITS) * len(METRICS))
    ))

    # Method header
    L.append(
        " & ".join([r"\textbf{Pathology}"] + METHOD_ORDER * (len(SPLITS) * len(METRICS)))
        + r" \\"
    )
    L.append(r"\midrule")

    for path in PATHOLOGY_ORDER:
        if path in df.index:
            L.append(f"{path} & {_row_tex(df.loc[path])} \\\\")

    if "Macro avg." in df.index:
        L.append(r"\midrule")
        L.append(r"\textbf{Macro avg.} & " + _row_tex(df.loc["Macro avg."]) + r" \\")

    L += [r"\bottomrule", r"\end{tabular}"]

    os.makedirs(out_dir, exist_ok=True)
    with open(TEX_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[table_cls_ablation_tex] -> {TEX_PATH}")


# ═══════════════════════════════════════════════════════════════════
#  TABLE - Cost of one training batch, broken down by phase
# ═══════════════════════════════════════════════════════════════════

def table_batch_timing(out_dir: str) -> None:
    """
    Time ONE training batch for the three backward schedules and write the
    per-phase breakdown to table_batch_timing.csv.

    Phases, per method:
        forward          the single forward pass (identical in all three)
        backward, group  one pass per ERSM mask group. It carries that group's
                         mask preparation (bilinear resize of the ERSM mask to
                         each block resolution) and its BCE, so the row is the
                         full cost of handling that group.
        backward, shared BL: its one unmasked backward. Ours: the single pass
                         that carries the summed gradient through everything
                         below the cut. AGM-full has none — that is the point.
        optimiser        clip_grad_norm_ + optimizer.step()

    Timing uses CUDA events recorded in-stream, so each phase is measured as
    real GPU time without stalling the pipeline between phases; the wall-clock
    time of the whole synchronised step is stored alongside as a cross-check.

    The batch is synthetic (only tensor shapes affect the timing), so no
    checkpoint and no CSV are needed. See the TIMING_* constants at the top of
    this file for model, batch size and iteration counts.
    """
    import time

    import numpy as np
    import pandas as pd
    import torch
    from train_cnn import CONFIG, build_model, set_seed

    # train_cnn_agm rewrites the shared CONFIG at import time. Snapshot it and
    # put it back afterwards so a later generator in the same process still
    # sees the plain-CNN paths. gradient_mask_weight is the one key we keep:
    # it is added by that import, nothing else reads it, and keeping it makes a
    # second call work even though the module import is cached.
    _config_backup = dict(CONFIG)
    try:
        from agm_backward import (
            GraphCut, block_mask_weight, build_mask_groups, cut_at_module_output,
            group_bce, register_block_mask_hooks, resolve_cut_index,
        )
        from train_cnn_agm import get_all_block_layers

        model_name = TIMING_MODEL      or CONFIG["model_name"]
        image_size = TIMING_IMAGE_SIZE or CONFIG["image_size"]
        gm_weights = CONFIG["gradient_mask_weight"]
        label_cols = CONFIG["label_cols"]
        B, SZ      = TIMING_BATCH_SIZE, image_size

        device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_cuda = device.type == "cuda"
        set_seed(CONFIG["seed"])

        CONFIG["image_size"] = image_size
        model = build_model(model_name, device)
        model.train()
        block_layers = get_all_block_layers(model, model_name)
        n_blocks     = len(block_layers)
        i_cut        = resolve_cut_index(n_blocks, gm_weights)
        groups       = build_mask_groups(label_cols)

        # ---------------- synthetic batch ---------------- #
        n_labels = len(label_cols)
        g = torch.Generator().manual_seed(CONFIG["seed"])
        images        = torch.randn(B, 1, SZ, SZ, generator=g).to(device)
        labels        = torch.randint(0, 2, (B, n_labels), generator=g).float().to(device)
        label_mask    = (torch.rand(B, n_labels, generator=g) > 0.1).float().to(device)
        spatial_masks = (torch.rand(B, 3, SZ, SZ, generator=g) > 0.5).float().to(device)
        pos_weight    = torch.rand(n_labels, generator=g).add(1.0).to(device)
        smoothing     = 0.1

        optimizer = torch.optim.AdamW(
            [
                {"params": model.backbone_parameters(), "lr": 1e-5, "weight_decay": 0.0},
                {"params": model.head_parameters(),     "lr": 1e-4,
                 "weight_decay": CONFIG["weight_decay"]},
            ],
            betas=(0.95, 0.95),
        )

        # ---------------- phase timer ---------------- #
        class _PhaseTimer:
            """Timestamps at phase boundaries; durations in milliseconds."""

            def __init__(self):
                self.names, self.stamps = [], []

            def mark(self, name):
                self.stamps.append(
                    torch.cuda.Event(enable_timing=True) if use_cuda else time.perf_counter()
                )
                if use_cuda:
                    self.stamps[-1].record()
                self.names.append(name)

            def durations(self):
                if use_cuda:
                    torch.cuda.synchronize()
                out = {}
                for i in range(1, len(self.stamps)):
                    d = (self.stamps[i - 1].elapsed_time(self.stamps[i]) if use_cuda
                         else (self.stamps[i] - self.stamps[i - 1]) * 1000.0)
                    out[self.names[i]] = out.get(self.names[i], 0.0) + d
                return out

        # ---------------- the three training steps ---------------- #
        def _capture_hooks(feat_maps):
            hooks = []
            for i, layer in enumerate(block_layers):
                def _make(idx_):
                    def _h(*args):
                        feat_maps[idx_] = args[2]
                    return _h
                hooks.append(layer.register_forward_hook(_make(i)))
            return hooks

        def _finish(timer):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            timer.mark("optim")

        def step_bl(timer):
            """train_cnn.py: one forward, one backward over the summed BCE."""
            timer.mark("start")
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            timer.mark("forward")
            loss = None
            for k in range(n_labels):
                l_k = group_bce(logits, labels, label_mask, [k], pos_weight, smoothing)
                loss = l_k if loss is None else loss + l_k
            loss.backward()
            timer.mark("bwd_shared")
            _finish(timer)

        def step_agm_full(timer):
            """Previous AGM: one FULL backward per mask group."""
            timer.mark("start")
            optimizer.zero_grad(set_to_none=True)
            feat_maps = [None] * n_blocks
            hooks = _capture_hooks(feat_maps)
            logits = model(images)
            for h in hooks:
                h.remove()
            timer.mark("forward")
            for gi, info in enumerate(groups):
                bwd = register_block_mask_hooks(
                    feat_maps, spatial_masks, info["mask_ch"], gm_weights, first_block=0,
                )
                group_bce(logits, labels, label_mask, info["ks"], pos_weight,
                          smoothing).backward(retain_graph=gi != len(groups) - 1)
                for h in bwd:
                    h.remove()
                timer.mark(f"bwd_g{gi}")
            _finish(timer)

        def step_ours(timer):
            """Current AGM: grouped backwards truncated at the cut + shared pass."""
            timer.mark("start")
            optimizer.zero_grad(set_to_none=True)
            feat_maps = [None] * n_blocks
            cut = GraphCut()
            hooks = []
            if i_cut is not None:
                hooks.append(cut_at_module_output(block_layers[i_cut], cut))
            hooks += _capture_hooks(feat_maps)
            logits = model(images)
            for h in hooks:
                h.remove()
            timer.mark("forward")
            for gi, info in enumerate(groups):
                bwd = register_block_mask_hooks(
                    feat_maps, spatial_masks, info["mask_ch"], gm_weights,
                    first_block=0 if i_cut is None else i_cut,
                )
                group_bce(logits, labels, label_mask, info["ks"], pos_weight,
                          smoothing).backward(retain_graph=gi != len(groups) - 1)
                for h in bwd:
                    h.remove()
                timer.mark(f"bwd_g{gi}")
            cut.backward()
            timer.mark("bwd_shared")
            _finish(timer)

        steps = {"BL": step_bl, "AGM-full": step_agm_full, "Ours": step_ours}

        # ---------------- measure ---------------- #
        print(f"device {device} | model {model_name} | input {B}x1x{SZ}x{SZ} | "
              f"{TIMING_WARMUP} warmup + {TIMING_ITERS} measured iterations")
        print("block mask weights: "
              + ", ".join(f"{i}:{block_mask_weight(i, n_blocks, gm_weights):.2f}"
                          for i in range(n_blocks)))
        print(f"cut: {'none' if i_cut is None else f'block {i_cut} of {n_blocks}'}")

        stats, walls, peaks = {}, {}, {}
        for name in TIMING_METHOD_ORDER:
            fn = steps[name]
            for _ in range(TIMING_WARMUP):
                fn(_PhaseTimer())
            if use_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)
            runs, wall = [], []
            for _ in range(TIMING_ITERS):
                t = _PhaseTimer()
                t0 = time.perf_counter()
                fn(t)
                if use_cuda:
                    torch.cuda.synchronize()
                wall.append((time.perf_counter() - t0) * 1000.0)
                runs.append(t.durations())
            keys = runs[0].keys()
            stats[name] = {k: (float(np.mean([r[k] for r in runs])),
                               float(np.std([r[k] for r in runs]))) for k in keys}
            walls[name] = (float(np.mean(wall)), float(np.std(wall)))
            peaks[name] = (torch.cuda.max_memory_allocated(device) / 2 ** 20
                           if use_cuda else float("nan"))
            print(f"  {name:<9s} {sum(m for m, _ in stats[name].values()):8.2f} ms/batch")

        # ---------------- tidy CSV ---------------- #
        # Order is the stacking order of the figure; -1 marks an aggregate row
        # that must not be plotted (it would double-count its components).
        n_groups = len(groups)
        rows = []
        for name in TIMING_METHOD_ORDER:
            st, total = stats[name], sum(m for m, _ in stats[name].values())

            def _add(order, phase, kind, key):
                if key not in st:
                    return 0.0
                mean, std = st[key]
                rows.append({
                    "Method": name, "Order": order, "Phase": phase, "Kind": kind,
                    "Mean_ms": round(mean, 4), "Std_ms": round(std, 4),
                    "Share_pct": round(100.0 * mean / total, 2),
                })
                return mean

            _add(0, "Forward", "forward", "forward")
            bwd = 0.0
            for gi, info in enumerate(groups):
                bwd += _add(1 + gi, f"Backward, group {info['name']}",
                            "backward_group", f"bwd_g{gi}")
            bwd += _add(1 + n_groups, "Backward, full-network pass",
                        "backward_shared", "bwd_shared")
            rows.append({
                "Method": name, "Order": -1, "Phase": "Backward, total",
                "Kind": "backward_total", "Mean_ms": round(bwd, 4), "Std_ms": "",
                "Share_pct": round(100.0 * bwd / total, 2),
            })
            _add(2 + n_groups, "Optimiser", "optim", "optim")
            rows.append({
                "Method": name, "Order": -1, "Phase": "Total (GPU phases)",
                "Kind": "total", "Mean_ms": round(total, 4),
                "Std_ms": round(walls[name][1], 4), "Share_pct": 100.0,
            })

        result = pd.DataFrame(rows)
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, "table_batch_timing.csv")
        result.to_csv(csv_path, index=False)

        meta = {
            "device":         str(device),
            "device_name":    torch.cuda.get_device_name(device) if use_cuda else "cpu",
            "model":          model_name,
            "input":          [B, 1, SZ, SZ],
            "batch_size":     B,
            "image_size":     SZ,
            "iterations":     TIMING_ITERS,
            "warmup":         TIMING_WARMUP,
            "label_cols":     list(label_cols),
            "mask_groups":    [gr["name"] for gr in groups],
            "gradient_mask_weight": list(gm_weights),
            "block_weights":  [block_mask_weight(i, n_blocks, gm_weights)
                               for i in range(n_blocks)],
            "cut_block_index": i_cut,
            "n_blocks":        n_blocks,
            "methods":         {k: TIMING_METHOD_DESC[k] for k in TIMING_METHOD_ORDER},
            "wall_clock_ms":   {k: {"mean": v[0], "std": v[1]} for k, v in walls.items()},
            "peak_mem_MiB":    peaks,
            "note": ("Synthetic batch: timing depends on tensor shapes and on the "
                     "backward schedule, not on the learned weights. Each group row "
                     "includes that group's mask preparation and BCE."),
        }
        with open(os.path.join(out_dir, "table_batch_timing_meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print(result.to_string(index=False))
        print(f"[table_batch_timing] -> {csv_path}")

    finally:
        _keep = CONFIG.get("gradient_mask_weight")
        CONFIG.clear()
        CONFIG.update(_config_backup)
        if _keep is not None:
            CONFIG["gradient_mask_weight"] = _keep


# ═══════════════════════════════════════════════════════════════════
#  TABLE (TEX) - LaTeX render of table_batch_timing.csv
# ═══════════════════════════════════════════════════════════════════

def table_batch_timing_tex(out_dir: str) -> None:
    import json as _json

    import pandas as pd

    CSV_PATH  = os.path.join(out_dir, "table_batch_timing.csv")
    META_PATH = os.path.join(out_dir, "table_batch_timing_meta.json")
    TEX_PATH  = os.path.join(out_dir, "table_batch_timing.tex")

    df = pd.read_csv(CSV_PATH)
    meta = {}
    if os.path.exists(META_PATH):
        with open(META_PATH, encoding="utf-8") as f:
            meta = _json.load(f)

    methods = [m for m in TIMING_METHOD_ORDER if m in set(df["Method"])]

    def _ms(phase: str, method: str):
        sel = df[(df["Phase"] == phase) & (df["Method"] == method)]
        return None if sel.empty else float(sel["Mean_ms"].iloc[0])

    def _cell(v, bold=False):
        if v is None:
            return "---"
        txt = f"{v:.1f}"
        return f"\\textbf{{{txt}}}" if bold else txt

    def _row(label, phase, bold_best=False, indent=False):
        vals = [_ms(phase, m) for m in methods]
        present = [v for v in vals if v is not None]
        best = min(present) if (bold_best and present) else None
        name = f"\\quad {label}" if indent else label
        cells = [_cell(v, best is not None and v is not None and abs(v - best) < 1e-9)
                 for v in vals]
        return f"{name} & " + " & ".join(cells) + r" \\"

    # Phase rows, in the order the CSV declares (Order >= 0), plus the aggregates.
    plotted = (df[df["Order"] >= 0]
               .sort_values("Order")
               .drop_duplicates("Phase")[["Phase", "Kind"]]
               .values.tolist())
    group_phases  = [p for p, k in plotted if k == "backward_group"]
    shared_phases = [p for p, k in plotted if k == "backward_shared"]

    L = [
        f"% Cost of one training batch. {meta.get('device_name', 'GPU')}, "
        f"{meta.get('model', '?')}, batch {meta.get('batch_size', '?')} at "
        f"{meta.get('image_size', '?')}x{meta.get('image_size', '?')}, mean of "
        f"{meta.get('iterations', '?')} iterations after {meta.get('warmup', '?')} "
        "warmup steps. All values in milliseconds.",
        r"\begin{tabular}{l" + "r" * len(methods) + "}",
        r"\toprule",
        " & ".join([r"\textbf{Phase (ms)}"] + [f"\\textbf{{{m}}}" for m in methods]) + r" \\",
        r"\midrule",
        _row("Forward", "Forward"),
        r"\midrule",
    ]
    L.append(f"\\multicolumn{{{1 + len(methods)}}}{{l}}{{\\textit{{Backward}}}} \\\\")
    L += [_row("group " + p.replace("Backward, group ", ""), p, indent=True)
          for p in group_phases]
    L += [_row(p.replace("Backward, ", ""), p, indent=True) for p in shared_phases]
    L += [
        f"\\cmidrule(lr){{1-{1 + len(methods)}}}",
        _row(r"\textbf{total}", "Backward, total", bold_best=True, indent=True),
        r"\midrule",
        _row("Optimiser", "Optimiser"),
        r"\midrule",
        _row(r"\textbf{Total}", "Total (GPU phases)", bold_best=True),
    ]

    # Speed-up against the previous implementation (or the slowest method, if
    # AGM-full was not measured in this run).
    totals = {m: _ms("Total (GPU phases)", m) for m in methods}
    ref_name = "AGM-full" if totals.get("AGM-full") else max(totals, key=lambda m: totals[m])
    ref = totals[ref_name]
    speed = [f"{ref / totals[m]:.2f}$\\times$" if totals[m] else "---" for m in methods]
    best_i = max(range(len(methods)), key=lambda i: ref / (totals[methods[i]] or 1e9))
    speed[best_i] = f"\\textbf{{{speed[best_i]}}}"
    L.append(f"Speed-up vs.\\ {ref_name} & " + " & ".join(speed) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]

    os.makedirs(out_dir, exist_ok=True)
    with open(TEX_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[table_batch_timing_tex] -> {TEX_PATH}")


# ═══════════════════════════════════════════════════════════════════
#  Perturbation-based explainability (table_explainability)
# ═══════════════════════════════════════════════════════════════════
#
#  table_localization_all in generate_paper_outputs.py asks "does the
#  explanation land where the radiologist drew the box?".  Everything below
#  asks the complementary question — "does the region the explanation points
#  at actually drive the prediction, and can something outside the anatomy
#  hijack it?" — by re-scoring perturbed inputs.
#
#  Three families, on the same VinDr images, at the same confidence
#  thresholds, aggregated the same way:
#
#    Occlusion sensitivity  (Zeiler & Fergus, ECCV 2014)
#        Slide an occluding patch over the image and record the drop in the
#        target probability.  The resulting map is a saliency map that owes
#        nothing to Grad-CAM, so scoring it against the radiologist boxes
#        (RMA_occ) answers the reviewer who suspects the localisation gains
#        of table_localization_all are a Grad-CAM artefact.  Sel_occ
#        contrasts the mean drop inside the boxes with the mean drop
#        outside them, per unit of clean probability.
#
#    Deletion / Insertion   (Petsiuk et al., BMVC 2018)
#        Remove (resp. restore) pixels in decreasing saliency order and
#        integrate the probability curve.  These measure the FAITHFULNESS
#        of a saliency map to a model, so they need a ranking: each model
#        is scored on its OWN Grad-CAM.  The number is therefore a property
#        of the (model, Grad-CAM) pair — which is exactly the BL vs EAGLE
#        comparison, but it is not a Grad-CAM-free measurement, unlike the
#        other two families.
#
#    Artifact perturbation
#        Paste a bright radio-opaque rectangle (laterality marker / support
#        device surrogate) at a position that does NOT overlap the segmented
#        lungs, and measure how far the prediction moves (|dp|) and how much
#        Grad-CAM mass migrates onto it (Cap).  A model whose gradients were
#        confined to the anatomy during training should be close to
#        invariant, so both are lower-is-better.  The same artefact pasted
#        INSIDE the anatomy is recorded as well (art_dprob_in, CSV only):
#        it is the control that separates "grounded in the anatomy" from
#        "insensitive to everything".
#
#  Only two rows per pathology.  Every metric here re-scores a perturbed
#  image, so it is a property of a MODEL; "ERSM mask" and "Grad-CAM+ERSM",
#  the other two rows of table_localization_all, are post-hoc maps with no
#  model of their own and nothing to perturb.

# NOTE: table_localization_all (generate_paper_outputs.py:496) loads the AGM
# model from ..._v4_enhanced.pt while every other generator, this file
# included, uses ..._v4.pt.  This table is meant to sit next to the
# localisation one, so it points at the same checkpoint that table used —
# switch to MODELS["Ours"] if the two are in fact the same weights.
# "Ours" is the AGM / enhanced-fullbackward model. It is also what decides
# which images every VinDr analysis runs on: its per-image probability is the
# confidence filter, and all four localisation methods are then scored on
# exactly the images it selected.
#
# ..._v4_enhanced.pt is the checkpoint table_localization_all
# (generate_paper_outputs.py) used, so the bootstrap sits next to the published
# localisation table. Note this is NOT the checkpoint the classification side
# uses -- MODELS["Ours"] at the top of this file points at ..._v4.pt, and the
# two give different numbers (they differ by ~4 points of Pneumothorax ROC-AUC
# on CheXpert val). Reconcile them before submitting.
#
# The fallback globs are deliberately empty: a missing checkpoint must raise
# rather than quietly resolve to whatever else matches, which is how the model
# driving this filter could previously change between runs unnoticed.
XAI_MODELS = {
    "BL":   ("models/last_densenet_baseline_v4.pt",                        ""),
    "Ours": ("models/best_densenet_enhanced_fullbackward_v4.pt",  ""),
}
XAI_METHOD_ORDER = ["BL", "Ours"]

# Same split, resolution, radiologists, pixel normalisation and confidence
# thresholds as table_localization_all, so both tables describe the same rows.
XAI_VINDR_CSV     = "/scratch/VinDr/train.csv"
XAI_VINDR_IMG_DIR = "/scratch/VinDr/train"
XAI_IMAGE_SIZE    = 320
XAI_VINDR_MEAN    = 0.4987
XAI_VINDR_STD     = 0.1970
XAI_RADIOLOGISTS  = ("R8", "R9", "R10")
XAI_THRESHOLDS    = (0.8, 0.9)

# Column groups, same shape as BOOTLOC_GROUPS: CSV key, label, confidence
# floor, with None meaning "every positive case of that pathology, unfiltered".
# table_explainability keeps the two confidence groups the paper reports;
# table_explainability_all answers the complementary question -- what the same
# perturbation metrics look like over ALL positives, before the filter removes
# the images the model happens to be unsure about. Reading only the confident
# subset flatters every method equally, but it also hides whatever happens on
# the hard cases, which is where a grounded model should show its advantage.
XAI_GROUPS     = [("thr8", r"Confidence $\geq 0.8$", 0.8),
                  ("thr9", r"Confidence $\geq 0.9$", 0.9)]
XAI_ALL_GROUPS = [("all",  r"All positives",          None)]

# None = every ground-truth positive, which is what this table is for. The
# cost is real: ~5000 (image, pathology) pairs across the six pathologies, and
# occlusion alone is ~324 forward passes per pair per model, so budget one to
# two hours on a GPU. Set this to an int to work on a seeded random sample
# while developing -- that is a subsample of the positives, still never a
# confidence filter.
XAI_ALL_MAX_IMAGES_PER_PATHOLOGY: "int | None" = None

XAI_LABEL_COLS = [
    "Cardiomegaly", "Lung Opacity", "Consolidation",
    "Atelectasis", "Pneumothorax", "Pleural Effusion",
]
XAI_VINDR_MAP = {
    "atelectasis": "Atelectasis", "cardiomegaly": "Cardiomegaly",
    "consolidation": "Consolidation", "lung opacity": "Lung Opacity",
    "pleural effusion": "Pleural Effusion", "pneumothorax": "Pneumothorax",
}

# Occlusion dominates the runtime: one forward per patch position, per image,
# per pathology, per model.  48/16 tiles 320px exactly (18x18 = 324 positions)
# with 3x overlap, so the accumulated map is smooth without a finer stride.
XAI_OCC_PATCH  = 48
XAI_OCC_STRIDE = 16
XAI_OCC_BATCH  = 64
# Grey rather than black: an all-black square is itself an out-of-distribution
# artefact and would inflate the drop everywhere, including outside the lungs.
XAI_OCC_FILL   = "mean"          # "mean" (per-image) or a 0-255 int

XAI_DELINS_STEPS      = 32       # probability-curve samples, plus the endpoint
XAI_DELINS_BLUR_SIGMA = 15.0     # insertion starts from this blur (RISE default-ish)

XAI_ART_SIZE      = 48           # side of the pasted rectangle, px at 320
XAI_ART_VALUE     = 255          # radio-opaque -> saturated white
XAI_ART_POSITIONS = 3            # random positions sampled outside, and inside
XAI_ART_DILATE    = 15           # lung mask dilation before "outside" is decided

# Cap on (image, pathology) pairs actually perturbed, per pathology, after the
# confidence filter.  None = every eligible image.  The cap is what keeps the
# occlusion sweep to well under an hour; set to None for the final numbers.
XAI_MAX_IMAGES_PER_PATHOLOGY: "int | None" = 200
XAI_SEED = 0

# key, LaTeX header, higher_is_better, column group.  Single source of truth
# for the CSV column order, the bolding direction and the LaTeX header.
XAI_METRICS = [
    ("occ_rma",     r"RMA $\uparrow$",          True,  "Occlusion sensitivity"),
    ("occ_sel",     r"Sel $\uparrow$",          True,  "Occlusion sensitivity"),
    ("del_auc",     r"Del $\downarrow$",        False, "Deletion / Insertion"),
    ("ins_auc",     r"Ins $\uparrow$",          True,  "Deletion / Insertion"),
    ("art_dprob",   r"$|\Delta p|$ $\downarrow$", False, "Artifact perturbation"),
    ("art_capture", r"Cap $\downarrow$",        False, "Artifact perturbation"),
]
# Metrics scored against the radiologist boxes get the two-level average of
# table_localization_all (mean per radiologist, then mean across them); the
# rest are one value per image and are averaged over images directly.
XAI_GT_METRICS = ("occ_rma", "occ_sel")
# Diagnostics kept in the CSV but out of the LaTeX table.
XAI_EXTRA_METRICS = ("art_dprob_in", "occ_drop_in", "occ_drop_out", "p_clean")


def _explainability_table(out_dir: str, prof: dict) -> None:
    """
    Occlusion sensitivity, deletion/insertion and artifact perturbation for
    BL and Ours on the VinDr images that carry radiologist boxes, aggregated
    over each column group in prof["groups"].

    Writes table_explainability.csv (one row per pathology x model, plus a
    macro average, with every metric at both confidence thresholds) and
    table_explainability_meta.json (checkpoints and all XAI_* settings).
    """
    import cv2
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from tqdm import tqdm
    from ersm import segment_lungs
    from gradcam import GradCAM, get_target_layer, load_cxr_model

    SZ     = XAI_IMAGE_SIZE
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng    = np.random.default_rng(XAI_SEED)

    # ── localization metrics (identical to table_localization_all) ──
    def _rma(cam, gt):
        t = float(cam.sum())
        return float((cam * gt).sum() / t) if t > 1e-8 else 0.0

    # ── image / annotation IO (identical to table_localization_all) ──
    def _load_np(iid):
        for ext in (".jpg", ".jpeg", ".png", ".dicom", ".dcm"):
            p = os.path.join(XAI_VINDR_IMG_DIR, iid + ext)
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
            return np.array(pil.resize((SZ, SZ), Image.Resampling.BILINEAR), dtype=np.uint8)
        return None

    def _gt_mask(ann_rows, orig_w, orig_h):
        m = np.zeros((SZ, SZ), dtype=np.float32)
        for _, r in ann_rows.iterrows():
            x1 = max(0,  int(r["x_min"] / orig_w * SZ))
            y1 = max(0,  int(r["y_min"] / orig_h * SZ))
            x2 = min(SZ, int(r["x_max"] / orig_w * SZ))
            y2 = min(SZ, int(r["y_max"] / orig_h * SZ))
            m[y1:y2, x1:x2] = 1.0
        return m

    def _norm(arr_u8: "np.ndarray") -> "torch.Tensor":
        """uint8 (H, W) or (B, H, W) -> normalised (B, 1, H, W) on device."""
        a = arr_u8.astype(np.float32) / 255.0
        if a.ndim == 2:
            a = a[None]
        t = torch.from_numpy((a - XAI_VINDR_MEAN) / XAI_VINDR_STD)
        return t.unsqueeze(1).to(device)

    @torch.no_grad()
    def _probs(model, batch_t, cls_idx, chunk=XAI_OCC_BATCH):
        out = []
        for i in range(0, batch_t.shape[0], chunk):
            out.append(model(batch_t[i:i + chunk]).sigmoid()[:, cls_idx].float().cpu().numpy())
        return np.concatenate(out)

    # ── occlusion sensitivity ───────────────────────────────────────
    def _occlusion_map(model, base_t, cls_idx, p_clean, fill_norm):
        """
        Pixel-level mean probability drop under a sliding occluder.

        base_t is the clean normalised (1, 1, SZ, SZ) tensor; fill_norm is the
        occluder value in normalised units.  Returns the raw (signed) drop map:
        positive where hiding the region costs the model confidence.
        """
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

    # ── deletion / insertion ────────────────────────────────────────
    def _del_ins(model, base_t, blur_t, cls_idx, sal):
        """
        AUC of the probability curve while pixels are removed (deletion, from
        the clean image towards the grey baseline) and restored (insertion,
        from the blurred image towards the clean one) in decreasing order of
        `sal`.  Both curves are sampled at XAI_DELINS_STEPS + 1 points and
        integrated over the fraction of pixels touched, so both live in [0, 1].
        """
        n     = SZ * SZ
        order = np.argsort(-sal.reshape(-1), kind="stable")
        keep  = torch.zeros(XAI_DELINS_STEPS + 1, n, dtype=torch.bool)
        for s in range(1, XAI_DELINS_STEPS + 1):
            keep[s, order[:int(round(n * s / XAI_DELINS_STEPS))]] = True
        keep = keep.view(-1, 1, SZ, SZ).to(device)

        fill = torch.full_like(base_t, (0.5 - XAI_VINDR_MEAN) / XAI_VINDR_STD)
        del_batch = torch.where(keep, fill,   base_t)   # remove the top pixels
        ins_batch = torch.where(keep, base_t, blur_t)   # restore the top pixels

        p_del = _probs(model, del_batch, cls_idx)
        p_ins = _probs(model, ins_batch, cls_idx)
        # Trapezoid over an evenly spaced curve spanning [0, 1]; spelled out
        # rather than np.trapz, which NumPy 2 removed (renamed np.trapezoid).
        def _auc(p):
            return float((p.sum() - 0.5 * (p[0] + p[-1])) / XAI_DELINS_STEPS)
        return _auc(p_del), _auc(p_ins)

    # ── artifact perturbation ───────────────────────────────────────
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
        """
        Top-left corners for an XAI_ART_SIZE square that misses the anatomy
        entirely (outside) and one that sits well inside it (inside).
        """
        S    = XAI_ART_SIZE
        area = float(S * S)
        integral = cv2.integral(anat.astype(np.float32))     # (SZ+1, SZ+1)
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
            idx = local_rng.choice(len(cands), size=min(XAI_ART_POSITIONS, len(cands)),
                                   replace=False)
            return [cands[int(i)] for i in np.atleast_1d(idx)]

        return _pick(outs), _pick(ins)

    def _paste(img_np, y, x):
        out = img_np.copy()
        out[y:y + XAI_ART_SIZE, x:x + XAI_ART_SIZE] = XAI_ART_VALUE
        return out

    def _cam_320(gc, img_t, cls_idx):
        cam = cv2.resize(gc.generate(img_t, cls_idx), (SZ, SZ))
        m = cam.max()
        return cam / m if m > 0 else cam

    # ------------------------------------------------------------------ #
    #  Annotations, models                                                #
    # ------------------------------------------------------------------ #
    ann_df = pd.read_csv(XAI_VINDR_CSV)
    ann_df["_cls"] = ann_df["class_name"].str.lower().str.strip()
    ann_df = ann_df[ann_df["_cls"].isin(XAI_VINDR_MAP)].copy()
    ann_df["chexpert_label"] = ann_df["_cls"].map(XAI_VINDR_MAP)

    models, cams, provenance = {}, {}, {}
    for name in XAI_METHOD_ORDER:
        path, pattern = XAI_MODELS[name]
        ckpt_path = _resolve_ckpt(name, path, pattern)
        meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        provenance[name] = {
            "checkpoint": ckpt_path,
            "run_name":   meta.get("run_name") or meta.get("config", {}).get("run_name"),
            "model_name": meta.get("model_name") or meta.get("config", {}).get("model_name"),
            "epoch":      meta.get("epoch"),
        }
        del meta
        models[name] = load_cxr_model(ckpt_path, device, "train_cnn")
        models[name].eval()
        cams[name] = GradCAM(models[name], get_target_layer(models[name], "densenet"))
        print(f"[{name}] {ckpt_path} | {provenance[name]}")

    # ------------------------------------------------------------------ #
    #  Confidence filter — same convention as table_localization_all:     #
    #  the Ours model's probability selects the images, so both rows are  #
    #  computed on exactly the same subset.                               #
    # ------------------------------------------------------------------ #
    print("Precomputing Ours model scores for threshold filtering...")
    groups    = prof["groups"]
    cap       = prof["cap"]
    _floors   = [t for _, _, t in groups if t is not None]
    thr_min   = (min(_floors) if len(_floors) == len(groups) else 0.0)
    our_model = models["Ours"]
    our_scores = {}
    for iid in tqdm(sorted(ann_df["image_id"].unique()), desc="Scores", leave=False):
        img_np = _load_np(iid)
        if img_np is None:
            continue
        with torch.no_grad():
            p = our_model(_norm(img_np)).sigmoid().float().cpu().numpy()[0]
        our_scores[iid] = {c: float(p[i]) for i, c in enumerate(XAI_LABEL_COLS)}

    work = []          # (label, cls_idx, iid, prob_our)
    for label in XAI_LABEL_COLS:
        cls_idx = XAI_LABEL_COLS.index(label)
        # Ground-truth positives, as in _localization_records: a radiologist
        # box for this pathology is what makes an image a candidate, not the
        # network's own prediction.
        ids = sorted(ann_df[ann_df["chexpert_label"] == label]["image_id"].unique())
        n_positive = len(ids)
        if thr_min > 0.0:
            ids = [i for i in ids
                   if our_scores.get(i, {}).get(label, 0.0) >= thr_min]
        if cap is not None and len(ids) > cap:
            sel = rng.choice(len(ids), size=cap, replace=False)
            ids = [ids[int(i)] for i in sorted(sel)]
            print(f"[{label}] subsampled to {len(ids)} of the "
                  f"{n_positive} positives (random sample, seed {XAI_SEED})")
        work += [(label, cls_idx, i, our_scores[i][label]) for i in ids]
        print(f"[{label}] {n_positive} ground-truth positive images"
              + (f" -> {len(ids)} kept at confidence >= {thr_min}"
                 if thr_min > 0.0 else f" -> {len(ids)} used"))

    # ------------------------------------------------------------------ #
    #  Per-image perturbations                                            #
    # ------------------------------------------------------------------ #
    gt_records, img_records, n_no_anat = [], [], 0

    for label, cls_idx, iid, prob_our in tqdm(work, desc="Perturbing"):
        img_np = _load_np(iid)
        if img_np is None:
            continue
        base_t = _norm(img_np)
        blur_t = _norm(cv2.GaussianBlur(img_np, (0, 0), XAI_DELINS_BLUR_SIGMA))
        fill_u8 = (float(img_np.mean()) if XAI_OCC_FILL == "mean" else float(XAI_OCC_FILL))
        fill_norm = (fill_u8 / 255.0 - XAI_VINDR_MEAN) / XAI_VINDR_STD

        anat = _anatomy_mask(img_np)
        if anat is None:
            n_no_anat += 1
            out_pos, in_pos = [], []
        else:
            out_pos, in_pos = _artifact_positions(
                anat, np.random.default_rng(abs(hash((iid, label))) % (2 ** 32))
            )

        # radiologist ground truth, one mask per radiologist
        img_ann = ann_df[(ann_df["chexpert_label"] == label) & (ann_df["image_id"] == iid)]
        orig_w = int(img_ann["orig_width"].iloc[0])  if "orig_width"  in img_ann.columns else SZ
        orig_h = int(img_ann["orig_height"].iloc[0]) if "orig_height" in img_ann.columns else SZ
        gts = {}
        for rad in XAI_RADIOLOGISTS:
            sub = img_ann[img_ann["rad_id"] == rad]
            if len(sub) == 0:
                continue
            gt = _gt_mask(sub, orig_w, orig_h)
            if gt.sum() > 0:
                gts[rad] = gt
        if not gts:
            continue

        for name in XAI_METHOD_ORDER:
            model = models[name]
            p_clean = float(_probs(model, base_t, cls_idx)[0])

            # -- occlusion sensitivity -------------------------------- #
            drop = _occlusion_map(model, base_t, cls_idx, p_clean, fill_norm)
            sal_occ = np.maximum(drop, 0.0)
            for rad, gt in gts.items():
                inside, outside = gt > 0.5, gt <= 0.5
                gt_records.append({
                    "pathology": label, "method": name, "iid": iid, "rad": rad,
                    "prob_our": prob_our,
                    "occ_rma":  _rma(sal_occ, gt),
                    "occ_sel":  float(drop[inside].mean() - drop[outside].mean())
                                / max(p_clean, 1e-6),
                    "occ_drop_in":  float(drop[inside].mean()),
                    "occ_drop_out": float(drop[outside].mean()),
                })

            # -- deletion / insertion, on this model's own Grad-CAM ---- #
            cam_clean = _cam_320(cams[name], base_t, cls_idx)
            del_auc, ins_auc = _del_ins(model, base_t, blur_t, cls_idx, cam_clean)

            # -- artifact perturbation --------------------------------- #
            cam_tot = float(cam_clean.sum())
            d_out, cap, d_in = [], [], []
            for (y, x) in out_pos:
                art_np = _paste(img_np, y, x)
                art_t  = _norm(art_np)
                d_out.append(abs(float(_probs(model, art_t, cls_idx)[0]) - p_clean))
                cam_art = _cam_320(cams[name], art_t, cls_idx)
                a_tot   = float(cam_art.sum())
                f_art   = (float(cam_art[y:y + XAI_ART_SIZE, x:x + XAI_ART_SIZE].sum()) / a_tot
                           if a_tot > 1e-8 else 0.0)
                f_cln   = (float(cam_clean[y:y + XAI_ART_SIZE, x:x + XAI_ART_SIZE].sum()) / cam_tot
                           if cam_tot > 1e-8 else 0.0)
                cap.append(f_art - f_cln)          # excess mass, not raw mass:
                                                   # a patch owns its area anyway
            for (y, x) in in_pos:
                d_in.append(abs(float(_probs(model, _norm(_paste(img_np, y, x)), cls_idx)[0])
                                - p_clean))

            img_records.append({
                "pathology": label, "method": name, "iid": iid,
                "prob_our": prob_our, "p_clean": p_clean,
                "del_auc": del_auc, "ins_auc": ins_auc,
                "art_dprob":    float(np.mean(d_out)) if d_out else np.nan,
                "art_capture":  float(np.mean(cap))   if cap   else np.nan,
                "art_dprob_in": float(np.mean(d_in))  if d_in  else np.nan,
            })

    del cams

    gt_df  = pd.DataFrame(gt_records)
    img_df = pd.DataFrame(img_records)
    if gt_df.empty or img_df.empty:
        raise RuntimeError("no image passed the confidence filter; nothing to aggregate")

    # ------------------------------------------------------------------ #
    #  Aggregate                                                          #
    #  GT-dependent metrics: mean per radiologist, then across            #
    #  radiologists (as in table_localization_all).  The rest: one value  #
    #  per image, averaged over images.                                   #
    # ------------------------------------------------------------------ #
    gt_cols  = list(XAI_GT_METRICS) + ["occ_drop_in", "occ_drop_out"]
    img_cols = ["del_auc", "ins_auc", "art_dprob", "art_capture", "art_dprob_in", "p_clean"]
    all_keys = [k for k, _, _, _ in XAI_METRICS] + list(XAI_EXTRA_METRICS)

    def _cell(label, method, thr, key):
        if key in gt_cols:
            sub = gt_df[(gt_df["pathology"] == label) & (gt_df["method"] == method)
                        & (gt_df["prob_our"] >= thr)]
            if sub.empty:
                return np.nan
            return float(sub.groupby("rad")[key].mean().mean())
        sub = img_df[(img_df["pathology"] == label) & (img_df["method"] == method)
                     & (img_df["prob_our"] >= thr)]
        return np.nan if sub.empty else float(sub[key].mean())

    rows = []
    for label in XAI_LABEL_COLS:
        for method in XAI_METHOD_ORDER:
            row = {"Pathology": label, "Method": method}
            for tkey, _glabel, thr in groups:
                lo = -1.0 if thr is None else thr
                sub = img_df[(img_df["pathology"] == label) & (img_df["method"] == method)
                             & (img_df["prob_our"] >= lo)]
                row[f"{tkey}_n"] = int(sub["iid"].nunique())
                for key in all_keys:
                    v = _cell(label, method, lo, key)
                    row[f"{tkey}_{key}"] = "—" if np.isnan(v) else f"{v:.4f}"
            rows.append(row)

    # Macro average over pathologies, computed on the numeric cells above so it
    # weighs every pathology equally (not every image).
    frame = pd.DataFrame(rows)
    for method in XAI_METHOD_ORDER:
        macro = {"Pathology": "Macro avg.", "Method": method}
        sel = frame[frame["Method"] == method]
        for tkey, _glabel, _thr in groups:
            macro[f"{tkey}_n"] = int(sel[f"{tkey}_n"].sum())
            for key in all_keys:
                vals = pd.to_numeric(sel[f"{tkey}_{key}"], errors="coerce").dropna()
                macro[f"{tkey}_{key}"] = "—" if vals.empty else f"{vals.mean():.4f}"
        rows.append(macro)

    result = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{prof['stem']}.csv")
    result.to_csv(csv_path, index=False)
    gt_df.to_csv(os.path.join(out_dir, f"{prof['stem']}_raw_gt.csv"), index=False)
    img_df.to_csv(os.path.join(out_dir, f"{prof['stem']}_raw_img.csv"), index=False)

    meta = {
        "models":          provenance,
        "device":          str(device),
        "vindr_csv":       XAI_VINDR_CSV,
        "image_size":      SZ,
        "groups":          [{"key": k, "label": l,
                            "confidence_floor": ("all positive cases, "
                                                 "no filter" if t is None
                                                 else t)}
                           for k, l, t in groups],
        "radiologists":    list(XAI_RADIOLOGISTS),
        "confidence_filter": "Ours model probability on the same image "
                             "(same convention as table_localization_all)",
        "n_image_pathology_pairs": int(img_df["iid"].count() // len(XAI_METHOD_ORDER)),
        "n_lung_segmentation_failures": n_no_anat,
        "occlusion":  {"patch": XAI_OCC_PATCH, "stride": XAI_OCC_STRIDE,
                       "fill": XAI_OCC_FILL},
        "deletion_insertion": {"steps": XAI_DELINS_STEPS,
                               "blur_sigma": XAI_DELINS_BLUR_SIGMA,
                               "saliency": "each model's own Grad-CAM at denseblock4",
                               "deletion_baseline": "mid-grey (0.5)"},
        "artifact":   {"size": XAI_ART_SIZE, "value": XAI_ART_VALUE,
                       "positions_per_image": XAI_ART_POSITIONS,
                       "lung_dilation": XAI_ART_DILATE},
        "max_images_per_pathology": cap,
        "seed": XAI_SEED,
        "note": ("Occlusion and artifact metrics use forward passes only. "
                 "Deletion/insertion rank pixels by each model's own Grad-CAM, "
                 "so they measure the faithfulness of that (model, Grad-CAM) "
                 "pair, not a Grad-CAM-free property of the model."),
    }
    with open(os.path.join(out_dir, f"{prof['stem']}_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(result.to_string(index=False))
    print(f"[{prof['stem']}] -> {csv_path}")


# ═══════════════════════════════════════════════════════════════════
#  TABLE (TEX) - LaTeX render of table_explainability.csv
# ═══════════════════════════════════════════════════════════════════

# Which column group the LaTeX table shows comes from the profile's
# "tex_group"; every group stays in the CSV. Rendering one keeps the table to
# six metric columns.


def _explainability_tex(out_dir: str, prof: dict) -> None:
    import math

    import pandas as pd

    CSV_PATH = os.path.join(out_dir, f"{prof['stem']}.csv")
    TEX_PATH = os.path.join(out_dir, f"{prof['stem']}.tex")

    PATHOLOGY_ORDER = [
        "Atelectasis", "Cardiomegaly", "Consolidation",
        "Lung Opacity", "Pleural Effusion", "Pneumothorax",
    ]
    tkey, glabel, _thr = prof["tex_group"]
    df = pd.read_csv(CSV_PATH)

    def _val(row, key):
        try:
            v = float(row[f"{tkey}_{key}"])
            return None if math.isnan(v) else v
        except (ValueError, TypeError, KeyError):
            return None

    def _cell(v, bold):
        if v is None:
            return "---"
        pct = v * 100
        if abs(pct) < 0.05:      # would print as "-0.0%", which reads as a bug
            pct = 0.0
        txt = f"{pct:.1f}\\%"
        return f"\\textbf{{{txt}}}" if bold else txt

    def _block(sub):
        """One pathology: the metric cells for every method, winner in bold."""
        best = {}
        for key, _, higher, _ in XAI_METRICS:
            vals = {m: _val(sub.loc[m], key) for m in XAI_METHOD_ORDER if m in sub.index}
            vals = {m: v for m, v in vals.items() if v is not None}
            if not vals:
                best[key] = set()
                continue
            tgt = (max if higher else min)(vals.values())
            best[key] = {m for m, v in vals.items() if abs(v - tgt) < 1e-9}
        return {
            m: [_cell(_val(sub.loc[m], key), m in best[key])
                for key, _, _, _ in XAI_METRICS]
            for m in XAI_METHOD_ORDER if m in sub.index
        }

    # Column groups, in the order XAI_METRICS declares them.
    groups: list = []
    for _, _, _, grp in XAI_METRICS:
        if not groups or groups[-1][0] != grp:
            groups.append([grp, 0])
        groups[-1][1] += 1

    n_metrics = len(XAI_METRICS)
    L = [
        f"% Perturbation-based explainability on VinDr-CXR, {glabel}. "
        f"Occlusion sensitivity and artifact "
        f"perturbation use forward passes only; deletion/insertion rank "
        f"pixels by each model's own Grad-CAM.",
        r"\begin{tabular}{ll" + "c" * n_metrics + "}",
        r"\toprule",
    ]

    # Two leading empty cells: the group header spans neither Pathology nor
    # Model, so the metric groups start at column 3.
    head, rules, col = ["", ""], [], 3
    for grp, span in groups:
        head.append(f"\\multicolumn{{{span}}}{{c}}{{\\textbf{{{grp}}}}}")
        rules.append(f"\\cmidrule(lr){{{col}-{col + span - 1}}}")
        col += span
    L.append(" & ".join(head) + r" \\")
    L.append("".join(rules))
    L.append(" & ".join([r"\textbf{Pathology} & \textbf{Model}"]
                        + [f"\\textbf{{{h}}}" for _, h, _, _ in XAI_METRICS]) + r" \\")
    L.append(r"\midrule")

    n_rows = len(XAI_METHOD_ORDER)
    for path in PATHOLOGY_ORDER:
        sub = df[df["Pathology"] == path].set_index("Method")
        if sub.empty:
            continue
        cells = _block(sub)
        for i, method in enumerate(XAI_METHOD_ORDER):
            if method not in cells:
                continue
            lead = f"\\multirow{{{n_rows}}}{{*}}{{{path}}}" if i == 0 else ""
            L.append(f"{lead} & {method:<6} & " + " & ".join(cells[method]) + r" \\")
        L.append(r"\midrule")

    macro = df[df["Pathology"] == "Macro avg."].set_index("Method")
    if not macro.empty:
        cells = _block(macro)
        for i, method in enumerate(XAI_METHOD_ORDER):
            if method not in cells:
                continue
            lead = (f"\\multirow{{{n_rows}}}{{*}}{{\\textbf{{Macro avg.}}}}"
                    if i == 0 else "")
            L.append(f"{lead} & {method:<6} & " + " & ".join(cells[method]) + r" \\")
        L.append(r"\midrule")

    if L[-1] == r"\midrule":
        L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")

    os.makedirs(out_dir, exist_ok=True)
    with open(TEX_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[{prof['stem']}_tex] -> {TEX_PATH}")


XAI_PROFILES = {
    "filtered": {
        "groups":    XAI_GROUPS,
        "cap":       XAI_MAX_IMAGES_PER_PATHOLOGY,
        "stem":      "table_explainability",
        "tex_group": XAI_GROUPS[0],
    },
    "all": {
        "groups":    XAI_ALL_GROUPS,
        "cap":       XAI_ALL_MAX_IMAGES_PER_PATHOLOGY,
        "stem":      "table_explainability_all",
        "tex_group": XAI_ALL_GROUPS[0],
    },
}


def table_explainability(out_dir: str) -> None:
    """Perturbation metrics on the confidence-filtered VinDr images."""
    _explainability_table(out_dir, XAI_PROFILES["filtered"])


def table_explainability_tex(out_dir: str) -> None:
    """LaTeX render of table_explainability.csv."""
    _explainability_tex(out_dir, XAI_PROFILES["filtered"])


def table_explainability_all(out_dir: str) -> None:
    """
    The same perturbation metrics -- occlusion sensitivity, deletion/insertion,
    artifact perturbation -- over EVERY positive case of each pathology, with
    no confidence filter at all.

    table_explainability keeps only images the AGM model scores above 0.8,
    which is the right subset for comparing against radiologist boxes but says
    nothing about the cases the model finds hard. This table covers all of
    them, so the two read together separate "better explanations where the
    model is already sure" from "better explanations generally".

    Positive here means a radiologist drew a box for that pathology, the same
    definition of positive the localisation tables use.
    """
    _explainability_table(out_dir, XAI_PROFILES["all"])


def table_explainability_all_tex(out_dir: str) -> None:
    """LaTeX render of table_explainability_all.csv."""
    _explainability_tex(out_dir, XAI_PROFILES["all"])



# ═══════════════════════════════════════════════════════════════════
#  VinDr-CXR localisation: number of evaluated (image, pathology) pairs
# ═══════════════════════════════════════════════════════════════════

# Same data, radiologists, resolutions and normalisation as
# table_localization_all / table_localization_all_vit (generate_paper_outputs.py),
# but the confidence filter uses the BASELINE model of each backbone.
COUNT_BACKBONES = {
    # name          checkpoint                                 loader module  image size
    "densenet121": ("models/best_densenet_enhanced_fullbackward_v4.pt",     "train_cnn",   320),
    "deit_tiny":   ("models/best_deit_tiny_enhanced_fullbackward_v1.pt",    "train_vit",   224),
}


def vindr_eval_counts(out_dir: str) -> None:
    """
    For each backbone, confidence threshold and pathology, the number of
    (image, pathology) pairs that enter the VinDr-CXR localisation evaluation:
    the Baseline predicts the pathology with probability >= threshold AND at
    least one of the radiologists R8/R9/R10 drew a non-empty box for it (the
    same "gt.sum() > 0" test as table_localization_all, at the backbone's
    resolution).  One number per cell, since the four methods share the set.

    Writes vindr_eval_counts.json:
        {"eval_counts":  {backbone: {"0.8": {pathology: n}, "0.9": {...}}},
         "n_annotated":  {backbone: {pathology: n}}}   # before the threshold
    """
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from tqdm import tqdm
    from gradcam import load_cxr_model

    def _load_pil(iid):
        for ext in (".jpg", ".jpeg", ".png", ".dicom", ".dcm"):
            p = os.path.join(XAI_VINDR_IMG_DIR, iid + ext)
            if not os.path.exists(p):
                continue
            try:
                if ext in (".dicom", ".dcm"):
                    import pydicom
                    arr = pydicom.dcmread(p).pixel_array.astype(np.float32)
                    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
                    return Image.fromarray(arr.astype(np.uint8)).convert("L")
                return Image.open(p).convert("L")
            except Exception:
                continue
        return None

    def _has_box(ann_rows, orig_w, orig_h, sz):
        """True if the boxes, rescaled as in _gt_mask, cover at least one pixel."""
        for _, r in ann_rows.iterrows():
            x1 = max(0, int(r["x_min"] / orig_w * sz))
            y1 = max(0, int(r["y_min"] / orig_h * sz))
            x2 = min(sz, int(r["x_max"] / orig_w * sz))
            y2 = min(sz, int(r["y_max"] / orig_h * sz))
            if x2 > x1 and y2 > y1:
                return True
        return False

    ann_df = pd.read_csv(XAI_VINDR_CSV)
    ann_df["_cls"] = ann_df["class_name"].str.lower().str.strip()
    ann_df = ann_df[ann_df["_cls"].isin(XAI_VINDR_MAP)].copy()
    ann_df["chexpert_label"] = ann_df["_cls"].map(XAI_VINDR_MAP)
    ann_df = ann_df[ann_df["rad_id"].isin(XAI_RADIOLOGISTS)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for bb, (ckpt, module, _sz) in COUNT_BACKBONES.items():
        print(f"  {bb}: {ckpt}")
        models[bb] = load_cxr_model(ckpt, device, module).eval()

    # Candidate pairs per backbone: (iid, label) with a non-empty box at that
    # backbone's resolution for at least one radiologist.
    candidates = {bb: set() for bb in COUNT_BACKBONES}
    for (iid, label), g in ann_df.groupby(["image_id", "chexpert_label"]):
        orig_w = int(g["orig_width"].iloc[0])  if "orig_width"  in g.columns else None
        orig_h = int(g["orig_height"].iloc[0]) if "orig_height" in g.columns else None
        for bb, (_c, _m, sz) in COUNT_BACKBONES.items():
            if _has_box(g, orig_w or sz, orig_h or sz, sz):
                candidates[bb].add((iid, label))

    # Baseline probabilities: one decode per image, one forward per backbone.
    probs = {bb: {} for bb in COUNT_BACKBONES}
    n_missing = 0
    for iid in tqdm(sorted(ann_df["image_id"].unique()), desc="Baseline scores"):
        pil = _load_pil(iid)
        if pil is None:
            n_missing += 1
            continue
        for bb, (_c, _m, sz) in COUNT_BACKBONES.items():
            img_np = np.array(pil.resize((sz, sz), Image.Resampling.BILINEAR), dtype=np.uint8)
            img_t = torch.from_numpy((img_np.astype(np.float32) / 255.0 - XAI_VINDR_MEAN)
                                     / XAI_VINDR_STD).unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                p = models[bb](img_t).sigmoid().cpu().numpy()[0]
            probs[bb][iid] = {col: float(p[i]) for i, col in enumerate(XAI_LABEL_COLS)}

    eval_counts, n_annotated = {}, {}
    for bb in COUNT_BACKBONES:
        pairs = [(iid, lab) for iid, lab in candidates[bb] if iid in probs[bb]]
        n_annotated[bb] = {lab: sum(1 for _, l in pairs if l == lab) for lab in XAI_LABEL_COLS}
        eval_counts[bb] = {
            str(thr): {lab: sum(1 for iid, l in pairs
                                if l == lab and probs[bb][iid][lab] >= thr)
                       for lab in XAI_LABEL_COLS}
            for thr in XAI_THRESHOLDS
        }

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "vindr_eval_counts.json")
    with open(path, "w") as f:
        json.dump({"eval_counts": eval_counts, "n_annotated": n_annotated,
                   "filter": "baseline probability >= threshold",
                   "radiologists": list(XAI_RADIOLOGISTS),
                   "checkpoints": {bb: c for bb, (c, _m, _s) in COUNT_BACKBONES.items()},
                   "unreadable_images": n_missing}, f, indent=2)

    for bb in COUNT_BACKBONES:
        rows = {"annotated": n_annotated[bb]}
        rows.update({f">= {t}": eval_counts[bb][t] for t in eval_counts[bb]})
        tbl = pd.DataFrame(rows)
        tbl.loc["Total"] = tbl.sum()
        print(f"\n{bb}\n{tbl.to_string()}")
    if n_missing:
        print(f"\n[WARN] {n_missing} VinDr images could not be read")
    print(f"\n[vindr_eval_counts] -> {path}")


# ═══════════════════════════════════════════════════════════════════
#  Execution environment (hardware / software versions)
# ═══════════════════════════════════════════════════════════════════

# Packages whose version is reported (distribution names for importlib.metadata).
ENV_PACKAGES = [
    "torch", "torchvision", "numpy", "scipy", "pandas", "scikit-learn",
    "scikit-image", "opencv-python", "opencv-python-headless", "pillow",
    "matplotlib", "pydicom", "tqdm",
]


def system_info(out_dir: str) -> None:
    """
    Execution details of the node the script runs on, for the "Implementation
    details" of the paper: OS, Python, PyTorch / CUDA / cuDNN versions, NVIDIA
    driver, every visible GPU (name, memory, compute capability), CPU model and
    core counts (total and allocated to this job), RAM, SLURM allocation and
    versions of the relevant packages.

    Writes system_info.json (full) and system_info.txt (human readable).
    """
    import datetime
    import platform
    import socket
    import subprocess
    import sys
    from importlib import metadata

    def _run(cmd: list[str]) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=30).stdout.strip()
        except Exception:
            return ""

    info: dict = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "hostname":  socket.gethostname(),
    }

    # ── OS / Python ──────────────────────────────────────────────
    os_name = platform.platform()
    if os.path.exists("/etc/os-release"):
        with open("/etc/os-release") as f:
            rel = dict(l.rstrip().split("=", 1) for l in f if "=" in l)
        os_name = rel.get("PRETTY_NAME", os_name).strip('"')
    info["os"] = {"distribution": os_name, "kernel": platform.release(),
                  "arch": platform.machine()}
    info["python"] = {"version": platform.python_version(),
                      "implementation": platform.python_implementation(),
                      "executable": sys.executable}

    # ── CPU ──────────────────────────────────────────────────────
    cpu_model, sockets, phys = platform.processor(), set(), set()
    if os.path.exists("/proc/cpuinfo"):
        cur_phys = "0"
        with open("/proc/cpuinfo") as f:
            for line in f:
                k, _, v = line.partition(":")
                k, v = k.strip(), v.strip()
                if k == "model name":
                    cpu_model = v
                elif k == "physical id":
                    cur_phys = v; sockets.add(v)
                elif k == "core id":
                    phys.add((cur_phys, v))
    try:
        allocated = len(os.sched_getaffinity(0))
    except AttributeError:
        allocated = os.cpu_count()
    info["cpu"] = {
        "model":            cpu_model,
        "sockets":          len(sockets) or None,
        "physical_cores":   len(phys) or None,
        "logical_cores":    os.cpu_count(),
        "allocated_cores":  allocated,
    }

    # ── RAM ──────────────────────────────────────────────────────
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo") as f:
            mem = {l.split(":")[0]: int(l.split()[1]) for l in f}
        info["ram_gb"] = {"total": round(mem["MemTotal"] / 2**20, 1),
                          "available": round(mem.get("MemAvailable", 0) / 2**20, 1)}

    # ── SLURM allocation ─────────────────────────────────────────
    info["slurm"] = {k: v for k, v in sorted(os.environ.items())
                     if k in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION",
                              "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK",
                              "SLURM_MEM_PER_NODE", "SLURM_JOB_GPUS",
                              "SLURM_GPUS_ON_NODE", "CUDA_VISIBLE_DEVICES")}

    # ── PyTorch / CUDA / GPUs ────────────────────────────────────
    try:
        import torch
        cuda = torch.cuda.is_available()
        tinfo = {
            "torch":            torch.__version__,
            "cuda_available":   cuda,
            "cuda_build":       torch.version.cuda,
            "cudnn":            torch.backends.cudnn.version(),
            "cudnn_enabled":    torch.backends.cudnn.enabled,
            "tf32_matmul":      torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn":       torch.backends.cudnn.allow_tf32,
            "num_threads":      torch.get_num_threads(),
            "gpus":             [],
        }
        if cuda:
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                tinfo["gpus"].append({
                    "index":              i,
                    "name":               p.name,
                    "memory_gb":          round(p.total_memory / 2**30, 1),
                    "compute_capability": f"{p.major}.{p.minor}",
                    "multiprocessors":    p.multi_processor_count,
                })
        info["torch"] = tinfo
    except ImportError:
        info["torch"] = None

    # nvidia-smi: driver version and the CUDA version the driver supports.
    smi = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    smi_hdr = _run(["nvidia-smi"])
    drv_cuda = ""
    for line in smi_hdr.splitlines():
        if "CUDA Version" in line:
            drv_cuda = line.split("CUDA Version:")[1].split("|")[0].strip()
            break
    info["nvidia"] = {"driver": smi.splitlines()[0] if smi else None,
                      "driver_cuda": drv_cuda or None,
                      "nvcc": (_run(["nvcc", "--version"]).splitlines() or [None])[-1]}

    # ── Packages ─────────────────────────────────────────────────
    pkgs = {}
    for name in ENV_PACKAGES:
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    info["packages"] = pkgs

    # ── Write ────────────────────────────────────────────────────
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "system_info.json")
    with open(json_path, "w") as f:
        json.dump(info, f, indent=2)

    t, c = info["torch"] or {}, info["cpu"]
    lines = [
        f"Host           : {info['hostname']}   ({info['timestamp']})",
        f"OS             : {info['os']['distribution']}  "
        f"(kernel {info['os']['kernel']}, {info['os']['arch']})",
        f"Python         : {info['python']['version']}  ({info['python']['executable']})",
        f"CPU            : {c['model']}",
        f"  cores        : {c['sockets']} socket(s), {c['physical_cores']} physical, "
        f"{c['logical_cores']} logical, {c['allocated_cores']} allocated to this job",
        f"RAM            : {info.get('ram_gb', {}).get('total')} GB total, "
        f"{info.get('ram_gb', {}).get('available')} GB available",
        f"PyTorch        : {t.get('torch')}",
        f"CUDA (torch)   : {t.get('cuda_build')}   available={t.get('cuda_available')}",
        f"cuDNN          : {t.get('cudnn')}",
        f"NVIDIA driver  : {info['nvidia']['driver']}  "
        f"(supports CUDA {info['nvidia']['driver_cuda']})",
        f"nvcc           : {info['nvidia']['nvcc']}",
        f"TF32           : matmul={t.get('tf32_matmul')}  cudnn={t.get('tf32_cudnn')}",
        f"Torch threads  : {t.get('num_threads')}",
        f"GPUs           : {len(t.get('gpus', []))}",
    ]
    for g in t.get("gpus", []):
        lines.append(f"  [{g['index']}] {g['name']}  {g['memory_gb']} GB  "
                     f"CC {g['compute_capability']}  {g['multiprocessors']} SMs")
    if info["slurm"]:
        lines.append("SLURM          :")
        lines += [f"  {k} = {v}" for k, v in info["slurm"].items()]
    lines.append("Packages       :")
    lines += [f"  {k:<24} {v}" for k, v in pkgs.items()]
    text = "\n".join(lines)

    txt_path = os.path.join(out_dir, "system_info.txt")
    with open(txt_path, "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\n[system_info] -> {json_path}, {txt_path}")


# ═══════════════════════════════════════════════════════════════════
#  Bootstrap confidence intervals + paired bootstrap test
# ═══════════════════════════════════════════════════════════════════
#
#  Reviewer 1 (comment 3) and reviewer 2 (comment 4): every number in
#  table_cls_ablation is a bare point estimate on a 202-image validation
#  split, and some pathologies carry a handful of positives.  A ROC-AUC read
#  off 7 positives and 195 negatives is almost all sampling noise, and
#  nothing in the table says so.
#
#  What is computed here, all of it from the saved per-image predictions and
#  none of it requiring a retrain:
#
#    1. A bootstrap confidence interval for every (pathology, metric, model)
#       cell.  Resample the 202 validation IMAGES with replacement B times,
#       recompute the metric on each resample, and read the interval off the
#       spread of those B values.  The width is the honest answer to "how
#       much of this number is the sample you happened to get?".
#
#    2. A PAIRED bootstrap test of Ours - BL.  The same resample scores both
#       models before the difference is taken, so the image-to-image noise
#       that dominates each model's own interval cancels out.  This is why
#       two heavily overlapping per-model CIs can still sit on a difference
#       that is clearly non-zero: comparing the two intervals by eye is the
#       wrong test, and the paired interval is the right one.
#
#  Resampling is at the IMAGE level and unstratified — draw 202 images with
#  replacement, exactly the sentence the reviewer wrote.  That keeps the
#  variability in the number of positives (which is most of the story when
#  there are 7 of them) inside the interval instead of conditioning it away,
#  and it lets one single resample serve every pathology, both metrics and
#  every model, which is what makes the paired test and the macro row
#  coherent with the per-pathology rows.  A stratified bootstrap (fix the
#  positive count, resample within each class) would give a narrower
#  interval and could not be shared across pathologies, since each one has
#  its own strata.  The price is that a resample can occasionally contain no
#  positive at all for a rare pathology; those replicates are dropped and
#  counted in `n_valid` / `dropped` so the loss is visible.
#
#  Two interval flavours are written to the CSV:
#    percentile  the empirical 2.5th/97.5th centile of the B values.  No
#                assumptions, and what most CXR papers report.
#    BCa         bias-corrected and accelerated (Efron).  Better when the
#                bootstrap distribution is skewed, which it very much is for
#                an AUC sitting near 1 with few positives.  Needs a
#                leave-one-image-out jackknife, which is cheap here.
#  BOOT_TEX_CI picks which one the LaTeX table shows.

# Which split to bootstrap.  The reviewer's 202 images are CheXpert Val;
# "CheXpert_Train" also works but the intervals there are uninterestingly
# tight and the run costs a full pass over the train split.
BOOT_SPLIT = "CheXpert_Val"

BOOT_N     = 10000    # bootstrap replicates; 10k keeps the 2.5% centile stable
BOOT_ALPHA = 0.05     # -> 95% intervals
BOOT_SEED  = 0

# Differences to test, as (A, B) meaning A - B.  Both must be in METHOD_ORDER.
# The LaTeX table renders BOOT_PAIRS[0]; the rest live in the CSV only, so
# reorder this list to change which comparison the table shows.
BOOT_PAIRS = [("Ours", "BL"), ("Ours", "Ablation")]

# Two LaTeX renderings are produced from the one CSV, because the paper has
# two classification tables and they want different columns:
#   table_bootstrap_{roc,pr}.tex           the main comparison, BL vs Ours
#   table_bootstrap_ablation_{roc,pr}.tex  the ablation, all three models, with
#                                          the difference against the random-mask
#                                          model instead of against the baseline
# Nothing is recomputed for the second one; every model in METHOD_ORDER and
# every pair in BOOT_PAIRS is already in table_bootstrap.csv.
BOOT_TEX_METHODS          = ["BL", "Ours"]
BOOT_TEX_ABLATION_METHODS = ["BL", "Ours", "Ablation"]
BOOT_TEX_ABLATION_PAIR    = ("Ours", "Ablation")
BOOT_TEX_CI               = "percentile"      # "percentile" or "bca"

# Per-image predictions are cached here.  The forward passes are the only
# part that needs a GPU; once this file exists, re-running with a different
# BOOT_N / BOOT_ALPHA / BOOT_PAIRS is a few seconds of CPU.  Delete it (or
# point MODELS at other checkpoints, which invalidates it automatically) to
# force a recompute.
BOOT_CACHE = "table_bootstrap_preds.npz"

BOOT_METRICS = [("ROC-AUC", "roc"), ("PR-AUC", "pr")]


# ═══════════════════════════════════════════════════════════════════
#  Backbone profiles
# ═══════════════════════════════════════════════════════════════════
#
#  The bootstrap machinery is backbone-agnostic: it operates on a cached array
#  of per-image scores, so the only things that change between DenseNet and
#  DeiT are which checkpoints to load, how to load them, and at what
#  resolution. A profile carries exactly those, and the generators registered
#  in ALL are thin wrappers that pick one.
#
#  The "densenet" profile reproduces what table_bootstrap did before profiles
#  existed, so plots/table_bootstrap.csv is unaffected by this indirection.

VIT_MODELS = {
    "BL":   ("models/best_deit_tiny_baseline_v1.pt",               ""),
    "Ours": ("models/best_deit_tiny_enhanced_fullbackward_v1.pt",  ""),
}
# No ViT ablation: the random-mask model was only ever trained on the CNN.
VIT_METHOD_ORDER = ["BL", "Ours"]

BOOT_PROFILES = {
    "densenet": {
        "label":       "DenseNet-121",
        "models":      MODELS,
        "order":       METHOD_ORDER,
        "source":      "train_cnn",
        "config":      "train_cnn",
        "cache":       BOOT_CACHE,
        "pairs":       BOOT_PAIRS,
        "stem":        "table_bootstrap",
        "tex_methods": BOOT_TEX_METHODS,
        "ablation":    (BOOT_TEX_ABLATION_METHODS, BOOT_TEX_ABLATION_PAIR),
    },
    "deit": {
        "label":       "DeiT-Tiny",
        "models":      VIT_MODELS,
        "order":       VIT_METHOD_ORDER,
        "source":      "train_vit",
        # train_vit, never train_vit_agm: the latter rewrites the shared CONFIG
        # at import time (see the note at the top of gradcam.py). Both write the
        # same checkpoint format, so one loader reads either.
        "config":      "train_vit",
        "cache":       "table_bootstrap_vit_preds.npz",
        "pairs":       [("Ours", "BL")],
        "stem":        "table_bootstrap_vit",
        "tex_methods": ["BL", "Ours"],
        "ablation":    None,
    },
}


def _bootstrap_predictions(out_dir: str, prof: dict) -> dict:
    """
    Per-image scores of every model in prof['order'] on BOOT_SPLIT.

    Returns {"y_true": (N, C), "scores": {name: (N, C)}, "label_cols", ...}.
    Reads the cache when it was produced from the same checkpoints, otherwise
    runs one pass over the split and writes it.

    The split is prepared exactly as table_cls_ablation prepares it — frontal
    only, rows with no label at all dropped, uncertain (-1) mapped to 0 on a
    validation split.  The code is repeated rather than shared because every
    generator in this file is self-contained on purpose; if you change one,
    change the other.
    """
    import numpy as np
    import torch

    cache_path = os.path.join(out_dir, prof["cache"])

    # A missing checkpoint must not abort a run that only wants to redo the
    # statistics from the cache, so resolution failures are deferred: they are
    # fatal only if the predictions actually have to be recomputed.
    resolved, resolve_error = {}, None
    for name in prof["order"]:
        path, pattern = prof["models"][name]
        try:
            resolved[name] = _resolve_ckpt(name, path, pattern)
        except FileNotFoundError as exc:
            resolve_error = exc
            break

    if resolve_error is not None and os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        if str(z["split"]) == BOOT_SPLIT:
            print(f"[bootstrap] {resolve_error}\n[bootstrap] checkpoints are "
                  f"unavailable but {cache_path} exists; reusing it without "
                  "verifying that it came from them")
            return {
                "y_true":     z["y_true"],
                "scores":     {n: z[f"score_{n}"] for n in prof["order"]},
                "label_cols": [str(c) for c in z["label_cols"]],
                "paths":      [str(p) for p in z["paths"]],
                "provenance": dict(z["provenance"].item()),
                "split":      BOOT_SPLIT,
            }
    if resolve_error is not None:
        raise resolve_error

    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        cached_ckpts = dict(z["checkpoints"].item())
        if cached_ckpts == resolved and str(z["split"]) == BOOT_SPLIT:
            print(f"[bootstrap] reusing cached predictions: {cache_path}")
            return {
                "y_true":     z["y_true"],
                "scores":     {n: z[f"score_{n}"] for n in prof["order"]},
                "label_cols": [str(c) for c in z["label_cols"]],
                "paths":      [str(p) for p in z["paths"]],
                "provenance": dict(z["provenance"].item()),
                "split":      BOOT_SPLIT,
            }
        print(f"[bootstrap] cache {cache_path} is stale (different checkpoints "
              "or split); recomputing")

    import pandas as pd
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision.transforms import v2 as transforms
    from tqdm import tqdm
    from gradcam import load_cxr_model
    import importlib
    CONFIG = importlib.import_module(prof["config"]).CONFIG

    LABEL_COLS = CONFIG["label_cols"]
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models, provenance = {}, {}
    for name in prof["order"]:
        ckpt_path = resolved[name]
        meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_labels = meta.get("label_cols")
        if ckpt_labels is not None and list(ckpt_labels) != list(LABEL_COLS):
            raise ValueError(
                f"[{name}] checkpoint label_cols {ckpt_labels} != CONFIG "
                f"label_cols {LABEL_COLS}; the columns would not line up."
            )
        provenance[name] = {
            "checkpoint": ckpt_path,
            "run_name":   meta.get("run_name") or meta.get("config", {}).get("run_name"),
            "model_name": meta.get("model_name") or meta.get("config", {}).get("model_name"),
            "epoch":      meta.get("epoch"),
        }
        del meta
        models[name] = load_cxr_model(ckpt_path, device, prof["source"])
        models[name].eval()
        print(f"[{name}] {ckpt_path} | {provenance[name]}")

    csv_path = (CONFIG["val_csv_path"] if BOOT_SPLIT == "CheXpert_Val"
                else CONFIG["train_csv_path"])
    is_train = BOOT_SPLIT != "CheXpert_Val"

    df = pd.read_csv(csv_path).copy()
    df[CONFIG["image_col"]] = df[CONFIG["image_col"]].apply(
        lambda p: os.path.join(CONFIG["base_dir"], p)
    )
    if "Frontal/Lateral" in df.columns:
        df = df[df["Frontal/Lateral"] == "Frontal"].copy()
    df = df.dropna(subset=LABEL_COLS, how="all").copy()
    if is_train and "No Finding" in df.columns:
        df.loc[df["No Finding"] == 1.0, LABEL_COLS] = 0.0
    u_ones = set(CONFIG.get("u_ones_labels", []))
    for col in LABEL_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if is_train:
            df[col] = df[col].replace(-1, 1 if col in u_ones else 0)
        else:
            df[col] = df[col].replace(-1, 0)
        df[col] = df[col].fillna(0).astype(np.float32)
    df = df.reset_index(drop=True)
    print(f"[bootstrap] {BOOT_SPLIT}: {len(df)} images")

    eval_transforms = transforms.Compose([
        transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.449], std=[0.226]),
    ])

    class _DS(Dataset):
        def __len__(self):
            return len(df)

        def __getitem__(self, i):
            row = df.iloc[i]
            img = eval_transforms(Image.open(row[CONFIG["image_col"]]).convert("L"))
            return img, torch.from_numpy(row[LABEL_COLS].values.astype(np.float32))

    loader = DataLoader(
        _DS(), batch_size=CONFIG["batch_size"], num_workers=CONFIG["num_workers"],
        pin_memory=torch.cuda.is_available(), shuffle=False,
    )

    scores = {n: [] for n in prof["order"]}
    y_all = []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc=BOOT_SPLIT):
            images = images.to(device, non_blocking=True)
            for name, model in models.items():
                scores[name].append(model(images).sigmoid().float().cpu().numpy())
            y_all.append(labels.numpy())

    out = {
        "y_true":     np.concatenate(y_all).astype(np.float32),
        "scores":     {n: np.concatenate(v).astype(np.float32) for n, v in scores.items()},
        "label_cols": list(LABEL_COLS),
        "paths":      df[CONFIG["image_col"]].tolist(),
        "provenance": provenance,
        "split":      BOOT_SPLIT,
    }

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        cache_path,
        y_true=out["y_true"], label_cols=np.array(out["label_cols"], dtype=object),
        paths=np.array(out["paths"], dtype=object), split=BOOT_SPLIT,
        checkpoints=np.array(resolved, dtype=object),
        provenance=np.array(provenance, dtype=object),
        **{f"score_{n}": v for n, v in out["scores"].items()},
    )
    print(f"[bootstrap] predictions cached -> {cache_path}")
    return out


def _bootstrap_table(out_dir: str, prof: dict) -> None:
    """
    Bootstrap CIs per (pathology, metric, model) and a paired bootstrap test
    for each pair in prof["pairs"], on the BOOT_SPLIT predictions.

    Writes table_bootstrap.csv (one row per pathology x metric) and
    table_bootstrap_meta.json.  See the block comment above for the method.
    """
    import numpy as np
    import pandas as pd
    from scipy.stats import norm
    from sklearn.metrics import average_precision_score, roc_auc_score

    data       = _bootstrap_predictions(out_dir, prof)
    y_true     = data["y_true"]
    scores     = data["scores"]
    LABEL_COLS = data["label_cols"]
    N, C       = y_true.shape
    B          = BOOT_N

    metric_fn = {"roc": roc_auc_score, "pr": average_precision_score}

    # One resample matrix, shared by every pathology, metric and model: that
    # sharing is what makes the paired differences and the macro row coherent.
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, N, size=(B, N))
    print(f"[bootstrap] {B} resamples of {N} images, seed {BOOT_SEED}")

    # ---------------------------------------------------------------- #
    #  Replicate curves: boot[mkey][model][k] = (B,) with NaN where the  #
    #  resample lost one of the two classes for pathology k.             #
    # ---------------------------------------------------------------- #
    boot  = {m: {n: np.full((C, B), np.nan) for n in prof["order"]} for _, m in BOOT_METRICS}
    jack  = {m: {n: np.full((C, N), np.nan) for n in prof["order"]} for _, m in BOOT_METRICS}
    point = {m: {n: np.full(C, np.nan)      for n in prof["order"]} for _, m in BOOT_METRICS}
    valid = np.zeros((C, B), dtype=bool)

    for k in range(C):
        yt_b = y_true[idx, k]                       # (B, N)
        pos  = yt_b.sum(axis=1)
        valid[k] = (pos > 0) & (pos < N)
        n_ok = int(valid[k].sum())
        print(f"  [{LABEL_COLS[k]}] positives={int(y_true[:, k].sum())} "
              f"| usable replicates {n_ok}/{B}")

        for name in prof["order"]:
            ys    = scores[name][:, k]
            ys_b  = ys[idx]
            for _, mkey in BOOT_METRICS:
                fn = metric_fn[mkey]
                if len(np.unique(y_true[:, k])) >= 2:
                    point[mkey][name][k] = float(fn(y_true[:, k], ys))
                col = boot[mkey][name][k]
                for b in np.flatnonzero(valid[k]):
                    col[b] = fn(yt_b[b], ys_b[b])
                # leave-one-image-out jackknife, for the BCa acceleration
                jr = jack[mkey][name][k]
                for i in range(N):
                    m_i = np.arange(N) != i
                    yi  = y_true[m_i, k]
                    if len(np.unique(yi)) >= 2:
                        jr[i] = fn(yi, ys[m_i])

    # ---------------------------------------------------------------- #
    #  Macro average: same replicate, mean over the pathologies that     #
    #  survived it.  Computed from the curves above, so it inherits the  #
    #  correlation between pathologies that share the same images.       #
    # ---------------------------------------------------------------- #
    def _macro(arr2d):               # (C, X) -> (X,), NaN-aware
        with np.errstate(invalid="ignore"):
            return np.nanmean(arr2d, axis=0)

    # ---------------------------------------------------------------- #
    #  Interval machinery                                                #
    # ---------------------------------------------------------------- #
    lo_q, hi_q = 100 * BOOT_ALPHA / 2, 100 * (1 - BOOT_ALPHA / 2)

    def _percentile_ci(reps):
        r = reps[np.isfinite(reps)]
        if r.size == 0:
            return np.nan, np.nan
        return float(np.percentile(r, lo_q)), float(np.percentile(r, hi_q))

    def _bca_ci(reps, theta_hat, jack_vals):
        """
        Efron's BCa.  z0 corrects the median bias of the bootstrap
        distribution, `a` its skew, estimated from the leave-one-out
        jackknife.  Falls back to the percentile interval whenever either
        correction is undefined (all replicates on one side of the estimate,
        or a degenerate jackknife) — which does happen for an AUC pinned
        near 1.0.
        """
        r = reps[np.isfinite(reps)]
        j = jack_vals[np.isfinite(jack_vals)]
        if r.size == 0 or j.size < 3 or not np.isfinite(theta_hat):
            return _percentile_ci(reps)
        prop = float((r < theta_hat).mean())
        if prop <= 0.0 or prop >= 1.0:
            return _percentile_ci(reps)
        z0 = norm.ppf(prop)
        d  = j.mean() - j
        denom = 6.0 * (float((d ** 2).sum()) ** 1.5)
        if denom <= 0:
            return _percentile_ci(reps)
        a = float((d ** 3).sum()) / denom
        out = []
        for z in (norm.ppf(BOOT_ALPHA / 2), norm.ppf(1 - BOOT_ALPHA / 2)):
            adj = z0 + (z0 + z) / (1.0 - a * (z0 + z))
            if not np.isfinite(adj):
                return _percentile_ci(reps)
            out.append(float(np.percentile(r, 100.0 * norm.cdf(adj))))
        return out[0], out[1]

    def _paired(rep_a, rep_b, obs_a, obs_b):
        """
        Paired difference A - B.  Only replicates where both models were
        scorable enter, which here is the same set for both since validity
        depends on the labels alone.

        The p-value inverts the percentile interval:
            p = 2 * min( P(d* <= 0), P(d* >= 0) )
        with the usual (1 + count)/(B + 1) correction so it can never be
        exactly 0 — with B replicates nothing smaller than 1/(B+1) is
        resolvable, and reporting "p = 0" would claim otherwise.
        """
        d = rep_a - rep_b
        d = d[np.isfinite(d)]
        if d.size == 0:
            return dict(delta=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=0)
        nb = d.size
        p_lo = (1 + int((d <= 0).sum())) / (nb + 1)
        p_hi = (1 + int((d >= 0).sum())) / (nb + 1)
        return dict(
            delta=float(obs_a - obs_b),
            lo=float(np.percentile(d, lo_q)),
            hi=float(np.percentile(d, hi_q)),
            p=float(min(1.0, 2.0 * min(p_lo, p_hi))),
            n=nb,
        )

    def _holm(pvals):
        """Holm step-down adjustment, NaNs passed through untouched."""
        p   = np.asarray(pvals, dtype=float)
        ok  = np.flatnonzero(np.isfinite(p))
        adj = np.full(p.shape, np.nan)
        m   = ok.size
        if m == 0:
            return adj
        order   = ok[np.argsort(p[ok])]
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, (m - rank) * p[i])
            adj[i]  = min(running, 1.0)
        return adj

    # ---------------------------------------------------------------- #
    #  Rows                                                              #
    # ---------------------------------------------------------------- #
    entries = [(LABEL_COLS[k], k) for k in range(C)] + [("Macro avg.", None)]
    rows = []

    for metric_name, mkey in BOOT_METRICS:
        # collect first so Holm can be applied over the 6 pathologies
        block = []
        for label, k in entries:
            if k is None:
                reps  = {n: _macro(boot[mkey][n])      for n in prof["order"]}
                jacks = {n: _macro(jack[mkey][n])      for n in prof["order"]}
                obs   = {n: float(np.nanmean(point[mkey][n])) for n in prof["order"]}
                n_pos = int(y_true.sum())
                n_neg = int(y_true.size - n_pos)
                n_val = int(valid.any(axis=0).sum())
            else:
                reps  = {n: boot[mkey][n][k]  for n in prof["order"]}
                jacks = {n: jack[mkey][n][k]  for n in prof["order"]}
                obs   = {n: float(point[mkey][n][k]) for n in prof["order"]}
                n_pos = int(y_true[:, k].sum())
                n_neg = int(N - n_pos)
                n_val = int(valid[k].sum())

            row = {
                "Pathology": label, "Metric": metric_name,
                "N": N, "Pos": n_pos, "Neg": n_neg,
                "n_valid": n_val, "dropped": B - n_val,
            }
            for n in prof["order"]:
                p_lo, p_hi = _percentile_ci(reps[n])
                b_lo, b_hi = _bca_ci(reps[n], obs[n], jacks[n])
                finite = reps[n][np.isfinite(reps[n])]
                row[f"{n}"]        = obs[n]
                row[f"{n}_lo"]     = p_lo
                row[f"{n}_hi"]     = p_hi
                row[f"{n}_bca_lo"] = b_lo
                row[f"{n}_bca_hi"] = b_hi
                row[f"{n}_se"]     = float(finite.std(ddof=1)) if finite.size > 1 else np.nan
            for a, b in prof["pairs"]:
                st = _paired(reps[a], reps[b], obs[a], obs[b])
                tag = f"d_{a}_minus_{b}"
                row[tag]           = st["delta"]
                row[f"{tag}_lo"]   = st["lo"]
                row[f"{tag}_hi"]   = st["hi"]
                row[f"{tag}_p"]    = st["p"]
            block.append(row)

        # Holm over the C pathologies only; the macro row is an aggregate of
        # those same hypotheses, not a seventh one, so it is left uncorrected.
        for a, b in prof["pairs"]:
            tag  = f"d_{a}_minus_{b}"
            padj = _holm([r[f"{tag}_p"] for r in block[:C]])
            for r, v in zip(block[:C], padj):
                r[f"{tag}_p_holm"] = float(v)
            block[C][f"{tag}_p_holm"] = np.nan
        rows += block

    result = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{prof['stem']}.csv")
    result.to_csv(csv_path, index=False, float_format="%.6f")

    meta = {
        "split":         BOOT_SPLIT,
        "n_images":      int(N),
        "label_cols":    LABEL_COLS,
        "models":        data["provenance"],
        "replicates":    B,
        "alpha":         BOOT_ALPHA,
        "seed":          BOOT_SEED,
        "resampling":    "image level, unstratified, with replacement; one "
                         "shared resample matrix across pathologies, metrics "
                         "and models",
        "intervals":     "percentile and BCa (bias-corrected and accelerated, "
                         "leave-one-image-out jackknife for the acceleration)",
        "paired_test":   "difference of the two models on the SAME resample; "
                         "p = 2*min(P(d<=0), P(d>=0)) with the (1+count)/(B+1) "
                         "correction, i.e. the percentile interval inverted",
        "multiplicity":  f"Holm across the {C} pathologies, within each "
                         "(metric, pair); the macro row is left uncorrected",
        "pairs":         [f"{a} - {b}" for a, b in prof["pairs"]],
        "backbone":      prof["label"],
        "predictions":   os.path.join(out_dir, prof["cache"]),
        "positives":     {LABEL_COLS[k]: int(y_true[:, k].sum()) for k in range(C)},
        "dropped_replicates": {
            LABEL_COLS[k]: int(B - valid[k].sum()) for k in range(C)
        },
        "note": ("Everything here comes from the cached per-image predictions: "
                 "no retraining, and no GPU once the cache exists. Multiple "
                 "training seeds are a separate question that this cannot "
                 "answer -- these intervals cover sampling of the evaluation "
                 "set, not of the training run."),
    }
    with open(os.path.join(out_dir, f"{prof['stem']}_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    show = ["Pathology", "Metric", "Pos"]
    for n in prof["tex_methods"]:
        show += [n, f"{n}_lo", f"{n}_hi"]
    for a, b in prof["pairs"]:
        show += [f"d_{a}_minus_{b}", f"d_{a}_minus_{b}_p", f"d_{a}_minus_{b}_p_holm"]
    print(result[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"[{prof['stem']}] -> {csv_path}")


# ═══════════════════════════════════════════════════════════════════
#  TABLE (TEX) - LaTeX render of table_bootstrap.csv
# ═══════════════════════════════════════════════════════════════════

def _bootstrap_tex(out_dir: str, prof: dict) -> None:
    """
    Both tables rendered from one CSV, each holding BOTH metrics:

        <stem>.tex           prof["tex_methods"], difference prof["pairs"][0]
                             (Ours - BL)
        <stem>_ablation.tex  prof["ablation"], difference against the
                             random-mask model -- DenseNet only, the ViT
                             profile has no ablation and skips it

    ROC-AUC and PR-AUC are stacked as row blocks inside the single tabular;
    see _write for why they are not column bands.

    The ablation is classification only -- there is no localisation counterpart
    for it, since the random-mask model was never scored on VinDr boxes.
    """
    import math

    import pandas as pd

    CSV_PATH = os.path.join(out_dir, f"{prof['stem']}.csv")
    df = pd.read_csv(CSV_PATH)

    PATHOLOGY_ORDER = [
        "Atelectasis", "Cardiomegaly", "Consolidation",
        "Lung Opacity", "Pleural Effusion", "Pneumothorax",
    ]
    suffix = {"percentile": ("_lo", "_hi"), "bca": ("_bca_lo", "_bca_hi")}[BOOT_TEX_CI]

    def _num(row, col):
        try:
            v = float(row[col])
            return None if math.isnan(v) else v
        except (ValueError, TypeError, KeyError):
            return None

    def _est(row, name):
        """Point estimate with its interval underneath, both as percentages."""
        v  = _num(row, name)
        lo = _num(row, f"{name}{suffix[0]}")
        hi = _num(row, f"{name}{suffix[1]}")
        if v is None:
            return "---"
        if lo is None or hi is None:
            return f"{v * 100:.1f}"
        return (f"{v * 100:.1f} {{\\scriptsize [{lo * 100:.1f}, {hi * 100:.1f}]}}")

    def _delta(row, tag):
        """Difference in percentage points, with its interval."""
        v  = _num(row, tag)
        lo = _num(row, f"{tag}_lo")
        hi = _num(row, f"{tag}_hi")
        if v is None:
            return "---"
        body = f"{v * 100:+.1f}"
        if lo is not None and hi is not None:
            body += f" {{\\scriptsize [{lo * 100:+.1f}, {hi * 100:+.1f}]}}"
        # An interval clear of zero is the claim the reviewer asked for;
        # bolding it is the only emphasis in the table.
        if lo is not None and hi is not None and (lo > 0 or hi < 0):
            body = f"\\textbf{{{body}}}"
        return body

    def _p(row, col):
        v = _num(row, col)
        if v is None:
            return "---"
        # Smallest value the two-sided formula can return is 2/(B+1), reached
        # when no replicate crossed zero. That is an upper bound on p, not an
        # estimate of it, so it is reported as one.
        # Compared at the CSV's own 6-decimal precision: the stored value can
        # sit a rounding step above the exact floor and would otherwise be
        # printed as if it were a resolvable estimate.
        floor = 2.0 / (BOOT_N + 1)
        txt = (f"$<${floor:.4f}" if round(v, 6) <= round(floor, 6)
               else f"{v:.4f}")
        return f"\\textbf{{{txt}}}" if v < BOOT_ALPHA else txt

    def _write(methods, pair, stem, note):
        """
        One table per rendering, both metrics in it.

        ROC-AUC and PR-AUC are stacked as row blocks rather than spread across
        column bands: with an interval inside every estimate cell, banding two
        metrics would mean 12 columns here and 14 in the ablation table, which
        no page fits. Stacking keeps the column count as it was and still
        yields a single tabular.
        """
        a, b = pair
        tag  = f"d_{a}_minus_{b}"
        if f"{tag}_p" not in df.columns:
            print(f"[{prof['stem']}_tex] {stem}: '{a} - {b}' is missing from "
                  f"{os.path.basename(CSV_PATH)} -- the profile's pairs did not "
                  "contain it when that CSV was written. Re-run the bootstrap "
                  "(it reuses the prediction cache, so it costs seconds). "
                  "Skipped.")
            return
        missing = [m for m in methods if m not in df.columns]
        if missing:
            print(f"[{prof['stem']}_tex] {stem}: no columns for {missing}. "
                  "Skipped.")
            return

        n_methods = len(methods)
        n_cols    = 2 + n_methods + 3          # pathology, positives, ..., p, p_Holm
        ci_label  = "BCa" if BOOT_TEX_CI == "bca" else "percentile"
        n_images  = int(df["N"].iloc[0])

        L = [
            f"% {' and '.join(m for m, _ in BOOT_METRICS)} for {prof['label']} "
            f"on {BOOT_SPLIT} with {int(BOOT_ALPHA * 100)}% bootstrap confidence "
            f"intervals ({ci_label}, {BOOT_N} resamples of the {n_images} "
            f"images, image level, unstratified). Delta is {a} - {b} in "
            f"percentage points on the SAME resample (paired); its p-value "
            f"inverts the percentile interval and is Holm-adjusted across the "
            f"{len(PATHOLOGY_ORDER)} pathologies.{note}",
            r"\begin{tabular}{lr" + "c" * (n_methods + 1) + "rr}",
            r"\toprule",
            " & ".join(
                [r"\textbf{Pathology}", r"\textbf{Pos.}"]
                + [f"\\textbf{{{m}}}" for m in methods]
                + [f"\\textbf{{$\\Delta$ ({a} $-$ {b})}}",
                   r"\textbf{$p$}", r"\textbf{$p_{\text{Holm}}$}"]
            ) + r" \\",
        ]

        for m_i, (metric_name, _mkey) in enumerate(BOOT_METRICS):
            sub = df[df["Metric"] == metric_name].set_index("Pathology")
            if sub.empty:
                continue
            L.append(r"\midrule")
            L.append(f"\\multicolumn{{{n_cols}}}{{l}}"
                     f"{{\\textit{{{metric_name}}}}} \\\\")
            L.append(r"\midrule")

            for path in PATHOLOGY_ORDER:
                if path not in sub.index:
                    continue
                row = sub.loc[path]
                cells = ([f"{int(row['Pos'])}"]
                         + [_est(row, m) for m in methods]
                         + [_delta(row, tag), _p(row, f"{tag}_p"),
                            _p(row, f"{tag}_p_holm")])
                L.append(f"{path} & " + " & ".join(cells) + r" \\")

            if "Macro avg." in sub.index:
                row = sub.loc["Macro avg."]
                L.append(r"\cmidrule(lr){1-" + str(n_cols) + "}")
                cells = ([f"{int(row['Pos'])}"]
                         + [_est(row, m) for m in methods]
                         + [_delta(row, tag), _p(row, f"{tag}_p"), "---"])
                L.append(r"\textbf{Macro avg.} & " + " & ".join(cells) + r" \\")

        L += [r"\bottomrule", r"\end{tabular}"]

        tex_path = os.path.join(out_dir, f"{stem}.tex")
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write("\n".join(L) + "\n")
        print("\n".join(L))
        print(f"[{prof['stem']}_tex] -> {tex_path}\n")

    os.makedirs(out_dir, exist_ok=True)
    _write(prof["tex_methods"], prof["pairs"][0], prof["stem"], "")
    if prof["ablation"] is None:
        return
    abl_methods, abl_pair = prof["ablation"]
    _write(abl_methods, abl_pair, f"{prof['stem']}_ablation",
           " Ablation is the random-binary-mask model (train_cnn_random_mask.py):"
           " the same gradient masking as Ours, with the anatomical mask replaced"
           " by a random one, so this difference isolates the anatomical prior"
           " rather than the masking itself.")


def table_bootstrap(out_dir: str) -> None:
    """DenseNet-121 classification bootstrap (BL / Ours / Ablation)."""
    _bootstrap_table(out_dir, BOOT_PROFILES["densenet"])


def table_bootstrap_tex(out_dir: str) -> None:
    """LaTeX for the DenseNet tables, main comparison plus ablation."""
    _bootstrap_tex(out_dir, BOOT_PROFILES["densenet"])


def table_bootstrap_vit(out_dir: str) -> None:
    """
    DeiT-Tiny classification bootstrap, the ViT counterpart of
    table_bootstrap: same 202 CheXpert validation images, same statistics,
    DeiT-Tiny baseline vs DeiT-Tiny + AGM. There is no ViT ablation, so this
    table has two model columns and one paired difference.
    """
    _bootstrap_table(out_dir, BOOT_PROFILES["deit"])


def table_bootstrap_vit_tex(out_dir: str) -> None:
    """LaTeX render of table_bootstrap_vit.csv."""
    _bootstrap_tex(out_dir, BOOT_PROFILES["deit"])



# ═══════════════════════════════════════════════════════════════════
#  Bootstrap CIs + paired test for the VinDr localisation metrics
# ═══════════════════════════════════════════════════════════════════
#
#  Same statistics as table_bootstrap, applied to table_localization_all
#  (generate_paper_outputs.py) instead of the classification table: every
#  RMA / RRA / IoU cell gets a confidence interval, and each pair in
#  BOOTLOC_PAIRS gets a paired test.
#
#  Two things differ from the classification bootstrap, both forced by the
#  shape of this data:
#
#  1. The resampling unit is the IMAGE, not the record.  Every image is
#     annotated by up to three radiologists, and their boxes on the same
#     radiograph are heavily correlated -- they are looking at the same
#     finding.  Resampling the (image, radiologist) rows independently would
#     treat three correlated numbers as three independent ones and shrink
#     every interval by roughly sqrt(3).  So a replicate draws images with
#     replacement and takes ALL of that image's rows with it: a clustered
#     bootstrap, with the cluster being the image.
#
#  2. The statistic keeps the two-level average of table_localization_all
#     (mean per radiologist first, then mean across radiologists) INSIDE
#     each replicate, so the interval is an interval for the number that
#     table actually reports, not for some simpler average.
#
#  Implementation note: a bootstrap resample of n images is exactly a
#  multinomial(n, uniform) draw of per-image counts, so a replicate is a
#  weight vector rather than an index list.  That turns the whole thing into
#  two matrix products against the (image x radiologist) value matrix, which
#  is why 10k replicates over four methods and five metrics is instant.  The
#  same weight matrix serves every method and metric at a given (pathology,
#  threshold), which is what makes the paired differences coherent.
#
#  Sample sizes here are SMALL and very uneven -- the confidence filter is
#  strict.  Read n_img before reading any interval: at threshold 0.9 some
#  pathologies come down to a handful of images, and one of them to a single
#  image, where no interval is meaningful at all (BOOTLOC_MIN_IMAGES).

BOOTLOC_METHOD_ORDER = [
    "Grad-CAM (BL)", "ERSM mask", "Grad-CAM+ERSM", "Grad-CAM (Ours)",
]
# Short labels for the difference row, where the full method names would run
# off the page and are anyway spelled out in the rows just above it.
BOOTLOC_METHOD_SHORT = {
    "Grad-CAM (BL)":   "BL",
    "ERSM mask":       "ERSM",
    "Grad-CAM+ERSM":   "GC+ERSM",
    "Grad-CAM (Ours)": "Ours",
}
# CSV-safe column stems for those names.
BOOTLOC_METHOD_KEY = {
    "Grad-CAM (BL)":   "GradCAM_BL",
    "ERSM mask":       "ERSM_mask",
    "Grad-CAM+ERSM":   "GradCAM_ERSM",
    "Grad-CAM (Ours)": "GradCAM_Ours",
}

# key, LaTeX header.  All five are computed; BOOTLOC_TEX_METRICS picks which
# ones the table shows, matching table_localization_all_tex.
BOOTLOC_METRICS = [
    ("rma",   "RMA"), ("rra", "RRA"),
    ("iou10", "IoU@.10"), ("iou25", "IoU@.25"), ("iou50", "IoU@.50"),
]

# Column groups of the localisation table, in render order: a key for the CSV,
# a LaTeX header, and the confidence floor. A floor of None means "every image
# a radiologist drew a box on for that pathology", i.e. all positive cases with
# no confidence filter at all -- the group that shows what the metrics look like
# before the filter throws most of the data away.
BOOTLOC_GROUPS = [
    ("all",  r"All positives",            None),
    ("thr8", r"Confidence $\geq 0.8$",    0.8),
    ("thr9", r"Confidence $\geq 0.9$",    0.9),
]
BOOTLOC_N          = 10000
BOOTLOC_ALPHA      = 0.05
BOOTLOC_SEED       = 0

# Differences to test, as (A, B) meaning A - B.  Both must be in
# BOOTLOC_METHOD_ORDER.  The LaTeX table renders BOOTLOC_PAIRS[0].
BOOTLOC_PAIRS = [
    ("Grad-CAM (Ours)", "Grad-CAM (BL)"),
    ("Grad-CAM (Ours)", "Grad-CAM+ERSM"),
]

# Below this many images a resample cannot say anything (with one image every
# replicate is that same image, so the interval collapses to a point and would
# read as certainty). Those cells get the estimate and a blank interval.
BOOTLOC_MIN_IMAGES = 3

# Per-(image, pathology, method, radiologist) metrics are cached here. Filling
# it is the expensive part (Grad-CAM for two models plus ERSM segmentation per
# image); once it exists the bootstrap is a few seconds of CPU.
BOOTLOC_CACHE = "table_localization_bootstrap_records.csv"

BOOTLOC_TEX_METRICS   = ["rma", "rra", "iou50"]
BOOTLOC_TEX_CI        = "percentile"      # "percentile" or "bca"


# Localisation profiles. Same idea as BOOT_PROFILES: the statistics are
# backbone-agnostic, only the loading, the Grad-CAM flavour and the input
# resolution differ. Values mirror table_localization_all (DenseNet) and
# table_localization_all_vit (DeiT) in generate_paper_outputs.py.
BOOTLOC_PROFILES = {
    "densenet": {
        "label":      "DenseNet-121",
        "models":     XAI_MODELS,
        "source":     "train_cnn",
        "cam":        "cnn",
        "target_key": "densenet",
        "image_size": XAI_IMAGE_SIZE,
        "cache":      BOOTLOC_CACHE,
        "stem":       "table_localization_bootstrap",
        "pairs":      BOOTLOC_PAIRS,
    },
    "deit": {
        "label":      "DeiT-Tiny",
        "models":     VIT_MODELS,
        "source":     "train_vit",
        "cam":        "vit",
        "target_key": "deit_tiny",
        "image_size": 224,
        "cache":      "table_localization_bootstrap_vit_records.csv",
        "stem":       "table_localization_bootstrap_vit",
        # No ERSM-mask pair worth testing separately here; the ViT table exists
        # to answer the same question as the CNN one.
        "pairs":      [("Grad-CAM (Ours)", "Grad-CAM (BL)")],
    },
}


def _localization_records(out_dir: str, prof: dict) -> "object":
    """
    One row per (image, pathology, method, radiologist) with rma / rra /
    iou10 / iou25 / iou50 and the Ours-model confidence used for filtering.

    Reads BOOTLOC_CACHE when present, otherwise computes it and writes it.
    The metric definitions, the ERSM post-processing and the confidence
    convention are copied from table_localization_all in
    generate_paper_outputs.py so the point estimates reproduce that table;
    the only change is that the confidence filter is applied BEFORE the
    Grad-CAM work rather than after, which skips the images that no
    threshold would have kept.
    """
    import pandas as pd

    # Checked before the heavy imports on purpose: with the cache in place this
    # generator is pure CPU pandas/numpy, and must not need cv2, torch or the
    # checkpoints just to re-run the statistics.
    cache_path = os.path.join(out_dir, prof["cache"])
    side_path  = cache_path.replace(".csv", "_meta.json")
    if os.path.exists(cache_path):
        # A cache built with a higher confidence floor is missing the images the
        # wider groups need, and reusing it would silently answer a different
        # question. The floor is recorded alongside the cache for exactly this.
        cached_floor = None
        if os.path.exists(side_path):
            with open(side_path, encoding="utf-8") as f:
                cached_floor = json.load(f).get("threshold_floor")
        needed = min([t for _, _, t in BOOTLOC_GROUPS if t is not None]
                     + [0.0] * any(t is None for _, _, t in BOOTLOC_GROUPS))
        if cached_floor is None or cached_floor <= needed + 1e-12:
            df = pd.read_csv(cache_path)
            print(f"[bootloc] reusing cached records: {cache_path} ({len(df)} rows)")
            return df
        print(f"[bootloc] {cache_path} was built with a confidence floor of "
              f"{cached_floor} but the groups now need {needed}; recomputing")

    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from tqdm import tqdm
    from ersm import apply_ersm, intersect_cam_with_mask
    from gradcam import (GradCAM, ViTGradCAM, get_num_prefix_tokens,
                         get_patch_grid, get_target_layer, load_cxr_model)

    SZ  = prof["image_size"]
    # The records have to cover the widest group, so an unfiltered group drops
    # the floor to zero and every annotated image is processed. That is roughly
    # five times the work of the >=0.8 floor on VinDr; it is cached.
    _floors = [t for _, _, t in BOOTLOC_GROUPS if t is not None]
    thr_min = min(_floors) if len(_floors) == len(BOOTLOC_GROUPS) else 0.0
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
            p = os.path.join(XAI_VINDR_IMG_DIR, iid + ext)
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
            return np.array(pil.resize((SZ, SZ), Image.Resampling.BILINEAR), dtype=np.uint8)
        return None

    def _gt_mask(ann_rows, orig_w, orig_h):
        m = np.zeros((SZ, SZ), dtype=np.float32)
        for _, r in ann_rows.iterrows():
            x1 = max(0,  int(r["x_min"] / orig_w * SZ))
            y1 = max(0,  int(r["y_min"] / orig_h * SZ))
            x2 = min(SZ, int(r["x_max"] / orig_w * SZ))
            y2 = min(SZ, int(r["y_max"] / orig_h * SZ))
            m[y1:y2, x1:x2] = 1.0
        return m

    def _tensor(img_np):
        a = (img_np.astype(np.float32) / 255.0 - XAI_VINDR_MEAN) / XAI_VINDR_STD
        return torch.from_numpy(a).unsqueeze(0).unsqueeze(0).to(device)

    ann_df = pd.read_csv(XAI_VINDR_CSV)
    ann_df["_cls"] = ann_df["class_name"].str.lower().str.strip()
    ann_df = ann_df[ann_df["_cls"].isin(XAI_VINDR_MAP)].copy()
    ann_df["chexpert_label"] = ann_df["_cls"].map(XAI_VINDR_MAP)

    bl_path  = _resolve_ckpt("BL",   *prof["models"]["BL"])
    our_path = _resolve_ckpt("Ours", *prof["models"]["Ours"])
    bl  = load_cxr_model(bl_path,  device, prof["source"])
    our = load_cxr_model(our_path, device, prof["source"])
    print(f"[bootloc/{prof['label']}] BL   {bl_path}\n"
          f"[bootloc/{prof['label']}] Ours {our_path}")
    tkey = prof["target_key"]
    if prof["cam"] == "vit":
        # A ViT has no conv feature map: ViTGradCAM hooks blocks[-1].norm1 and
        # reshapes the patch tokens onto the patch grid. See gradcam.py.
        grid, n_prefix = get_patch_grid(bl), get_num_prefix_tokens(bl)
        gc_bl  = ViTGradCAM(bl,  get_target_layer(bl,  tkey), grid, n_prefix)
        gc_our = ViTGradCAM(our, get_target_layer(our, tkey), grid, n_prefix)
    else:
        gc_bl  = GradCAM(bl,  get_target_layer(bl,  tkey))
        gc_our = GradCAM(our, get_target_layer(our, tkey))

    print("[bootloc] scoring VinDr images with the Ours model...")
    our_scores = {}
    for iid in tqdm(sorted(ann_df["image_id"].unique()), desc="Scores", leave=False):
        img_np = _load_np(iid)
        if img_np is None:
            continue
        with torch.no_grad():
            p = our(_tensor(img_np)).sigmoid().float().cpu().numpy()[0]
        our_scores[iid] = {c: float(p[i]) for i, c in enumerate(XAI_LABEL_COLS)}

    work = []
    for label in XAI_LABEL_COLS:
        # Candidates are the GROUND-TRUTH positives: every image a radiologist
        # drew a box on for this pathology. What the network predicts never
        # decides membership -- the model only supplies prob_our, and that is
        # used later, at aggregation time, to carve out the confidence-filtered
        # column groups from this set.
        ids = sorted(ann_df[ann_df["chexpert_label"] == label]["image_id"].unique())
        n_positive = len(ids)
        if thr_min > 0.0:
            ids = [i for i in ids
                   if our_scores.get(i, {}).get(label, 0.0) >= thr_min]
        work += [(label, XAI_LABEL_COLS.index(label), i) for i in ids]
        print(f"[bootloc] {label}: {n_positive} ground-truth positive images"
              + (f" -> {len(ids)} kept at confidence >= {thr_min}"
                 if thr_min > 0.0 else " (no confidence filter)"))

    records = []
    for label, cls_idx, iid in tqdm(work, desc="Localisation"):
        img_np = _load_np(iid)
        if img_np is None:
            continue
        img_t = _tensor(img_np)

        cam_bl = cv2.resize(gc_bl.generate(img_t, cls_idx), (SZ, SZ))
        if cam_bl.max() > 0:
            cam_bl /= cam_bl.max()
        cam_our = cv2.resize(gc_our.generate(img_t, cls_idx), (SZ, SZ))
        if cam_our.max() > 0:
            cam_our /= cam_our.max()

        ersm_m = apply_ersm(img_np, label)
        if ersm_m is not None:
            cam_ersm = intersect_cam_with_mask(cam_bl, ersm_m)
            if cam_ersm is None:
                cam_ersm = cam_bl
            elif cam_ersm.max() > 0:
                cam_ersm /= cam_ersm.max()
            ersm_only = np.array(ersm_m, dtype=np.float32)
            if ersm_only.shape != (SZ, SZ):
                ersm_only = cv2.resize(ersm_only, (SZ, SZ))
        else:
            cam_ersm  = cam_bl
            ersm_only = np.zeros((SZ, SZ), np.float32)

        methods = [
            ("Grad-CAM (BL)",   cam_bl),
            ("ERSM mask",       ersm_only),
            ("Grad-CAM+ERSM",   cam_ersm),
            ("Grad-CAM (Ours)", cam_our),
        ]

        img_ann = ann_df[(ann_df["chexpert_label"] == label) & (ann_df["image_id"] == iid)]
        orig_w = int(img_ann["orig_width"].iloc[0])  if "orig_width"  in img_ann.columns else SZ
        orig_h = int(img_ann["orig_height"].iloc[0]) if "orig_height" in img_ann.columns else SZ
        prob_our = our_scores.get(iid, {}).get(label, 0.0)

        for rad in XAI_RADIOLOGISTS:
            sub = img_ann[img_ann["rad_id"] == rad]
            if len(sub) == 0:
                continue
            gt = _gt_mask(sub, orig_w, orig_h)
            if gt.sum() == 0:
                continue
            for method_name, cam in methods:
                records.append({
                    "iid": iid, "pathology": label, "method": method_name,
                    "rad": rad, "prob_our": prob_our,
                    "rma":   _rma(cam, gt),
                    "rra":   _rra(cam, gt),
                    "iou10": _iou_at(cam, gt, 0.10),
                    "iou25": _iou_at(cam, gt, 0.25),
                    "iou50": _iou_at(cam, gt, 0.50),
                })

    del gc_bl, gc_our
    df = pd.DataFrame(records)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(cache_path, index=False)
    with open(side_path, "w", encoding="utf-8") as f:
        json.dump({
            "filter_model":      our_path,
            "filter_model_role": "AGM / enhanced-fullbackward; its per-image "
                                 "probability selects the images, and all four "
                                 "methods are then scored on exactly those",
            "baseline_model":    bl_path,
            "threshold_floor":   thr_min,
            "n_records":         int(len(df)),
        }, f, indent=2)
    print(f"[bootloc] records cached -> {cache_path} ({len(df)} rows)")
    return df


def _localization_bootstrap(out_dir: str, prof: dict) -> None:
    """
    Bootstrap CIs and paired tests for the VinDr localisation metrics.

    Writes table_localization_bootstrap.csv, one row per (pathology, metric,
    threshold), with the same column layout as table_bootstrap.csv: point
    estimate, percentile CI, BCa CI and bootstrap SE for every method, then
    the paired difference with its CI, p and Holm-adjusted p for every pair.
    """
    import numpy as np
    import pandas as pd
    from scipy.stats import norm

    recs = _localization_records(out_dir, prof)
    rads = list(XAI_RADIOLOGISTS)
    B    = BOOTLOC_N
    lo_q, hi_q = 100 * BOOTLOC_ALPHA / 2, 100 * (1 - BOOTLOC_ALPHA / 2)
    rng  = np.random.default_rng(BOOTLOC_SEED)

    def _reps(W, M):
        """
        Two-level average under per-image weights W (rows = replicates).

        M is (n_img, n_rad) with NaN where that radiologist did not annotate
        that image.  Per radiologist: weighted mean over the images that
        radiologist actually saw; then an unweighted mean across radiologists
        -- exactly the aggregation table_localization_all performs.
        """
        Mz = np.nan_to_num(M, nan=0.0)
        V  = np.isfinite(M).astype(np.float64)
        sums, cnts = W @ Mz, W @ V
        with np.errstate(invalid="ignore", divide="ignore"):
            rad_means = np.where(cnts > 0, sums / np.where(cnts > 0, cnts, 1.0), np.nan)
        with np.errstate(invalid="ignore"):
            return np.nanmean(rad_means, axis=1)

    def _percentile_ci(r):
        r = r[np.isfinite(r)]
        if r.size == 0:
            return np.nan, np.nan
        return float(np.percentile(r, lo_q)), float(np.percentile(r, hi_q))

    def _bca_ci(reps, theta_hat, jack_vals):
        """Efron's BCa; falls back to percentile when a correction is undefined."""
        r = reps[np.isfinite(reps)]
        j = jack_vals[np.isfinite(jack_vals)]
        if r.size == 0 or j.size < 3 or not np.isfinite(theta_hat):
            return _percentile_ci(reps)
        prop = float((r < theta_hat).mean())
        if prop <= 0.0 or prop >= 1.0:
            return _percentile_ci(reps)
        z0 = norm.ppf(prop)
        d  = j.mean() - j
        denom = 6.0 * (float((d ** 2).sum()) ** 1.5)
        if denom <= 0:
            return _percentile_ci(reps)
        a = float((d ** 3).sum()) / denom
        out = []
        for z in (norm.ppf(BOOTLOC_ALPHA / 2), norm.ppf(1 - BOOTLOC_ALPHA / 2)):
            adj = z0 + (z0 + z) / (1.0 - a * (z0 + z))
            if not np.isfinite(adj):
                return _percentile_ci(reps)
            out.append(float(np.percentile(r, 100.0 * norm.cdf(adj))))
        return out[0], out[1]

    def _holm(pvals):
        p   = np.asarray(pvals, dtype=float)
        ok  = np.flatnonzero(np.isfinite(p))
        adj = np.full(p.shape, np.nan)
        if ok.size == 0:
            return adj
        order, running = ok[np.argsort(p[ok])], 0.0
        for rank, i in enumerate(order):
            running = max(running, (ok.size - rank) * p[i])
            adj[i]  = min(running, 1.0)
        return adj

    rows = []
    for gkey, _glabel, thr in BOOTLOC_GROUPS:
        # thr is None for the unfiltered group: every annotated image counts.
        sub_thr = recs if thr is None else recs[recs["prob_our"] >= thr]

        per_metric_block: dict = {mk: [] for mk, _ in BOOTLOC_METRICS}
        for label in XAI_LABEL_COLS:
            sub = sub_thr[sub_thr["pathology"] == label]
            images = sorted(sub["iid"].unique())
            n_img  = len(images)
            ii = {v: i for i, v in enumerate(images)}
            ri = {v: i for i, v in enumerate(rads)}

            # One weight matrix per (pathology, threshold), shared by every
            # method and metric so the paired differences line up.
            if n_img >= BOOTLOC_MIN_IMAGES:
                W_boot = rng.multinomial(
                    n_img, np.full(n_img, 1.0 / n_img), size=B
                ).astype(np.float64)
                W_jack = np.ones((n_img, n_img)) - np.eye(n_img)
            else:
                W_boot = W_jack = None
            W_point = np.ones((1, max(n_img, 1)))

            # Every method must cover exactly the same (image, radiologist)
            # cells. It holds by construction -- the record loop emits all four
            # methods for every cell it visits -- but a hand-edited or partially
            # written cache would silently evaluate one method on fewer images
            # and make the paired differences meaningless, so it is checked
            # rather than assumed.
            coverage = {
                m: set(zip(sub[sub["method"] == m]["iid"], sub[sub["method"] == m]["rad"]))
                for m in BOOTLOC_METHOD_ORDER
            }
            ref_method = BOOTLOC_METHOD_ORDER[0]
            for m in BOOTLOC_METHOD_ORDER[1:]:
                if coverage[m] != coverage[ref_method]:
                    only_ref = len(coverage[ref_method] - coverage[m])
                    only_m   = len(coverage[m] - coverage[ref_method])
                    raise ValueError(
                        f"[{label} @ {thr}] '{m}' and '{ref_method}' do not cover "
                        f"the same (image, radiologist) cells "
                        f"({only_ref} only in '{ref_method}', {only_m} only in "
                        f"'{m}'). Delete {BOOTLOC_CACHE} and recompute."
                    )

            mats = {}
            for method in BOOTLOC_METHOD_ORDER:
                s = sub[sub["method"] == method]
                for mk, _ in BOOTLOC_METRICS:
                    M = np.full((max(n_img, 1), len(rads)), np.nan)
                    for iid, rad, val in zip(s["iid"], s["rad"], s[mk]):
                        M[ii[iid], ri[rad]] = val
                    mats[(method, mk)] = M

            for mk, mname in BOOTLOC_METRICS:
                row = {
                    "Pathology": label, "Metric": mname,
                    "Group": gkey, "Threshold": (-1.0 if thr is None else thr),
                    "n_img": n_img, "n_records": int(len(sub[sub["method"]
                                                             == BOOTLOC_METHOD_ORDER[0]])),
                }
                reps, obs = {}, {}
                for method in BOOTLOC_METHOD_ORDER:
                    key = BOOTLOC_METHOD_KEY[method]
                    M   = mats[(method, mk)]
                    o   = float(_reps(W_point, M)[0]) if n_img else np.nan
                    obs[method] = o
                    row[key] = o
                    if W_boot is None:
                        reps[method] = np.array([])
                        for suf in ("_lo", "_hi", "_bca_lo", "_bca_hi", "_se"):
                            row[key + suf] = np.nan
                        continue
                    r = _reps(W_boot, M)
                    reps[method] = r
                    p_lo, p_hi = _percentile_ci(r)
                    b_lo, b_hi = _bca_ci(r, o, _reps(W_jack, M))
                    fin = r[np.isfinite(r)]
                    row[key + "_lo"]     = p_lo
                    row[key + "_hi"]     = p_hi
                    row[key + "_bca_lo"] = b_lo
                    row[key + "_bca_hi"] = b_hi
                    row[key + "_se"]     = (float(fin.std(ddof=1)) if fin.size > 1
                                            else np.nan)
                n_val = int(np.isfinite(reps[BOOTLOC_METHOD_ORDER[0]]).sum()) \
                    if W_boot is not None else 0
                row["n_valid"] = n_val
                row["dropped"] = (B - n_val) if W_boot is not None else B

                for a, b in prof["pairs"]:
                    tag = f"d_{BOOTLOC_METHOD_KEY[a]}_minus_{BOOTLOC_METHOD_KEY[b]}"
                    row[tag] = obs[a] - obs[b] if (np.isfinite(obs[a])
                                                   and np.isfinite(obs[b])) else np.nan
                    d = (reps[a] - reps[b]) if reps[a].size and reps[b].size else np.array([])
                    d = d[np.isfinite(d)]
                    if d.size == 0:
                        row[f"{tag}_lo"] = row[f"{tag}_hi"] = row[f"{tag}_p"] = np.nan
                        continue
                    row[f"{tag}_lo"] = float(np.percentile(d, lo_q))
                    row[f"{tag}_hi"] = float(np.percentile(d, hi_q))
                    p_l = (1 + int((d <= 0).sum())) / (d.size + 1)
                    p_h = (1 + int((d >= 0).sum())) / (d.size + 1)
                    row[f"{tag}_p"] = float(min(1.0, 2.0 * min(p_l, p_h)))
                per_metric_block[mk].append(row)

        # Holm across the pathologies, within each (threshold, metric, pair).
        for mk, _ in BOOTLOC_METRICS:
            block = per_metric_block[mk]
            for a, b in prof["pairs"]:
                tag  = f"d_{BOOTLOC_METHOD_KEY[a]}_minus_{BOOTLOC_METHOD_KEY[b]}"
                padj = _holm([r.get(f"{tag}_p", np.nan) for r in block])
                for r, v in zip(block, padj):
                    r[f"{tag}_p_holm"] = float(v) if np.isfinite(v) else np.nan
            rows += block

    result = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{prof['stem']}.csv")
    result.to_csv(csv_path, index=False, float_format="%.6f")

    tiny = result[result["n_img"] < BOOTLOC_MIN_IMAGES][
        ["Pathology", "Group", "n_img"]].drop_duplicates()
    meta = {
        "backbone":      prof["label"],
        "source":        "VinDr-CXR radiologist boxes, same images as "
                         "table_localization_all (generate_paper_outputs.py)",
        "records":       os.path.join(out_dir, prof["cache"]),
        "n_records":     int(len(recs)),
        "methods":       BOOTLOC_METHOD_ORDER,
        "metrics":       [m for _, m in BOOTLOC_METRICS],
        "groups":        [{"key": k, "label": l,
                           "confidence_floor": ("all positive cases, no filter"
                                                if t is None else t)}
                          for k, l, t in BOOTLOC_GROUPS],
        "radiologists":  rads,
        "replicates":    B,
        "alpha":         BOOTLOC_ALPHA,
        "seed":          BOOTLOC_SEED,
        "resampling":    "clustered bootstrap: images drawn with replacement, "
                         "all rows of a drawn image travel with it, because the "
                         "three radiologists annotate the same radiograph and "
                         "their boxes are correlated",
        "statistic":     "mean per radiologist, then mean across radiologists, "
                         "recomputed inside every replicate (the two-level "
                         "average table_localization_all reports)",
        "intervals":     "percentile and BCa (leave-one-image-out jackknife)",
        "paired_test":   "same resampled images score both methods; "
                         "p = 2*min(P(d<=0), P(d>=0)) with the (1+count)/(B+1) "
                         "correction",
        "multiplicity":  "Holm across pathologies, within each "
                         "(threshold, metric, pair)",
        "pairs":         [f"{a} - {b}" for a, b in prof["pairs"]],
        "min_images":    BOOTLOC_MIN_IMAGES,
        "images_per_cell": {
            k: {
                lab: int(result[(result.Pathology == lab)
                                & (result.Group == k)]["n_img"].iloc[0])
                for lab in XAI_LABEL_COLS
                if len(result[(result.Pathology == lab) & (result.Group == k)])
            } for k, _, _ in BOOTLOC_GROUPS
        },
        "cells_without_interval": tiny.to_dict("records"),
        "note": ("Sample sizes are small and very uneven because the "
                 "confidence filter is strict. Read n_img before reading any "
                 "interval."),
    }
    with open(os.path.join(out_dir, f"{prof['stem']}_meta.json"),
              "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    a, b = prof["pairs"][0]
    tag  = f"d_{BOOTLOC_METHOD_KEY[a]}_minus_{BOOTLOC_METHOD_KEY[b]}"
    show = (["Pathology", "Metric", "Group", "n_img"]
            + [BOOTLOC_METHOD_KEY[m] for m in BOOTLOC_METHOD_ORDER]
            + [tag, f"{tag}_p", f"{tag}_p_holm"])
    view = result[result["Metric"].isin(["RMA", "RRA", "IoU@.50"])]
    print(view[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"[{prof['stem']}] -> {csv_path}")
    if len(tiny):
        print("[warn] no interval possible (n_img < "
              f"{BOOTLOC_MIN_IMAGES}) for:\n{tiny.to_string(index=False)}")


# ═══════════════════════════════════════════════════════════════════
#  TABLE (TEX) - LaTeX render of table_localization_bootstrap.csv
# ═══════════════════════════════════════════════════════════════════

def _localization_bootstrap_tex(out_dir: str, prof: dict) -> None:
    """
    ONE table, both confidence thresholds side by side, mirroring the layout
    of table_localization_all_tex in generate_paper_outputs.py: a metric block
    per threshold, four method rows per pathology plus a difference row, and
    the image counts stacked under the pathology name.
    """
    import math

    import pandas as pd

    CSV_PATH = os.path.join(out_dir, f"{prof['stem']}.csv")
    df = pd.read_csv(CSV_PATH)

    PATHOLOGY_ORDER = [
        "Atelectasis", "Cardiomegaly", "Consolidation",
        "Lung Opacity", "Pleural Effusion", "Pneumothorax",
    ]
    suffix = {"percentile": ("_lo", "_hi"),
              "bca": ("_bca_lo", "_bca_hi")}[BOOTLOC_TEX_CI]
    header = dict(BOOTLOC_METRICS)
    a, b = prof["pairs"][0]
    tag  = f"d_{BOOTLOC_METHOD_KEY[a]}_minus_{BOOTLOC_METHOD_KEY[b]}"

    cells = df.set_index(["Pathology", "Metric", "Group"])

    def _row(path, metric_key, gkey):
        try:
            return cells.loc[(path, header[metric_key], gkey)]
        except KeyError:
            return None

    def _num(row, col):
        if row is None:
            return None
        try:
            v = float(row[col])
            return None if math.isnan(v) else v
        except (ValueError, TypeError, KeyError):
            return None

    def _too_few(row):
        n = _num(row, "n_img")
        return n is None or n < BOOTLOC_MIN_IMAGES

    def _est(row, method):
        # Below the image floor nothing is printed, not even the point estimate:
        # with one or two images the number is an accident of which radiographs
        # cleared the confidence filter, and printing it next to real estimates
        # invites the reader to compare them.
        if _too_few(row):
            return "---"
        key = BOOTLOC_METHOD_KEY[method]
        v   = _num(row, key)
        lo, hi = _num(row, key + suffix[0]), _num(row, key + suffix[1])
        if v is None or lo is None or hi is None:
            return "---"
        return f"{v * 100:.1f} {{\\scriptsize [{lo * 100:.1f}, {hi * 100:.1f}]}}"

    def _delta(row):
        if _too_few(row):
            return "---"
        v = _num(row, tag)
        if v is None:
            return "---"
        lo, hi = _num(row, f"{tag}_lo"), _num(row, f"{tag}_hi")
        txt = f"{v * 100:+.1f}"
        if lo is not None and hi is not None:
            txt += f" {{\\scriptsize [{lo * 100:+.1f}, {hi * 100:+.1f}]}}"
        ph = _num(row, f"{tag}_p_holm")
        if ph is not None and ph < BOOTLOC_ALPHA:
            txt = f"\\textbf{{{txt}}}$^{{*}}$"
        return txt

    # Image counts belong to the pathology, not to any method row: the coverage
    # check in _localization_bootstrap guarantees all methods share them.
    n_by_cell = {
        (r["Pathology"], r["Group"]): int(r["n_img"])
        for _, r in df.drop_duplicates(["Pathology", "Group"]).iterrows()
    }

    def _pathology_cell(path, n_rows):
        lines = [path]
        for gkey, _glabel, t in BOOTLOC_GROUPS:
            n_t = n_by_cell.get((path, gkey))
            if n_t is None:
                continue
            noun = "image" if n_t == 1 else "images"
            qual = "positive" if t is None else f"$>{t:g}$"
            lines.append(f"{{\\scriptsize {n_t} {noun} {qual}}}")
        stack = "\\\\".join(lines)
        return f"\\multirow{{{n_rows}}}{{*}}{{\\shortstack[l]{{{stack}}}}}"

    n_metrics = len(BOOTLOC_TEX_METRICS)
    n_cols    = n_metrics * len(BOOTLOC_GROUPS)
    n_rows    = len(BOOTLOC_METHOD_ORDER) + 1

    L = [
        f"% VinDr-CXR localisation for {prof['label']}, one column group per "
        f"selection ({', '.join(l for _, l, _ in BOOTLOC_GROUPS)}), with "
        f"{int((1 - BOOTLOC_ALPHA) * 100)}% bootstrap "
        f"confidence intervals "
        f"({'BCa' if BOOTLOC_TEX_CI == 'bca' else 'percentile'}, {BOOTLOC_N} "
        f"clustered resamples of the images: all three radiologists of a drawn "
        f"image travel with it). The counts under each pathology are the images "
        f"in each group; all methods are scored on exactly those. "
        f"The delta row is {a} minus {b} in percentage points on the SAME "
        f"resampled images; $^{{*}}$ marks a Holm-adjusted $p < {BOOTLOC_ALPHA}$ "
        f"across pathologies. Cells resting on fewer than "
        f"{BOOTLOC_MIN_IMAGES} images are left blank.",
        r"\begin{tabular}{ll" + "c" * n_cols + "}",
        r"\toprule",
    ]

    # Threshold band, then the metric names repeated under each.
    band, rules, col = ["", ""], [], 3
    for _gkey, glabel, _t in BOOTLOC_GROUPS:
        band.append(f"\\multicolumn{{{n_metrics}}}{{c}}"
                    f"{{\\textbf{{{glabel}}}}}")
        rules.append(f"\\cmidrule(lr){{{col}-{col + n_metrics - 1}}}")
        col += n_metrics
    L.append(" & ".join(band) + r" \\")
    L.append("".join(rules))
    L.append(" & ".join([r"\textbf{Pathology}", r"\textbf{Method}"]
                        + [f"\\textbf{{{header[m]}}}"
                           for _ in BOOTLOC_GROUPS
                           for m in BOOTLOC_TEX_METRICS]) + r" \\")
    L.append(r"\midrule")

    for path in PATHOLOGY_ORDER:
        if not any((path, g) in n_by_cell for g, _, _ in BOOTLOC_GROUPS):
            continue
        for i_m, method in enumerate(BOOTLOC_METHOD_ORDER):
            lead = _pathology_cell(path, n_rows) if i_m == 0 else ""
            row_cells = [_est(_row(path, m, g), method)
                         for g, _, _ in BOOTLOC_GROUPS
                         for m in BOOTLOC_TEX_METRICS]
            L.append(f"{lead} & {method} & " + " & ".join(row_cells) + r" \\")
        L.append(r"\cmidrule(lr){2-" + str(2 + n_cols) + "}")
        d_cells = [_delta(_row(path, m, g))
                   for g, _, _ in BOOTLOC_GROUPS
                   for m in BOOTLOC_TEX_METRICS]
        sa = BOOTLOC_METHOD_SHORT.get(a, a)
        sb = BOOTLOC_METHOD_SHORT.get(b, b)
        L.append(rf" & \textit{{$\Delta$ ({sa} $-$ {sb})}} & "
                 + " & ".join(d_cells) + r" \\")
        L.append(r"\midrule")

    if L[-1] == r"\midrule":
        L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")

    os.makedirs(out_dir, exist_ok=True)
    tex_path = os.path.join(out_dir, f"{prof['stem']}.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[{prof['stem']}_tex] -> {tex_path}")


def table_localization_bootstrap(out_dir: str) -> None:
    """DenseNet-121 VinDr localisation bootstrap."""
    _localization_bootstrap(out_dir, BOOTLOC_PROFILES["densenet"])


def table_localization_bootstrap_tex(out_dir: str) -> None:
    """LaTeX for the DenseNet localisation bootstrap: one table, both thresholds."""
    _localization_bootstrap_tex(out_dir, BOOTLOC_PROFILES["densenet"])


def table_localization_bootstrap_vit(out_dir: str) -> None:
    """
    DeiT-Tiny VinDr localisation bootstrap, the ViT counterpart of
    table_localization_bootstrap.

    Expect many blank cells: the DeiT confidence filter keeps far fewer images
    than the DenseNet one (no Pneumothorax at all even at 0.8, and at 0.9 only
    Cardiomegaly and Consolidation clear the image floor). That is a finding
    about the filter, not a failure of the statistics.
    """
    _localization_bootstrap(out_dir, BOOTLOC_PROFILES["deit"])


def table_localization_bootstrap_vit_tex(out_dir: str) -> None:
    """LaTeX for the DeiT localisation bootstrap: one table, both thresholds."""
    _localization_bootstrap_tex(out_dir, BOOTLOC_PROFILES["deit"])



# ═══════════════════════════════════════════════════════════════════
#  VinDr localisation table with an all-positives column group
# ═══════════════════════════════════════════════════════════════════
#
#  table_localization_all / table_localization_all_vit in
#  generate_paper_outputs.py, reproduced here with one addition: a third
#  column group covering EVERY ground-truth positive of each pathology,
#  alongside the two confidence-filtered groups the paper reports.
#
#  Why that group matters. The published table only scores images the AGM
#  model is already confident about (>=0.8, >=0.9). That is a defensible
#  subset -- a saliency map for a class the model does not predict is not
#  very meaningful -- but it is also the subset where any method looks its
#  best, and at >=0.9 it collapses to a handful of images (one, for Lung
#  Opacity). The all-positives group is every image a radiologist drew a box
#  on, whatever the model predicted, so the three groups together show how
#  much of the localisation advantage survives outside the easy cases.
#
#  Aggregation is identical to the published table: mean per radiologist
#  first, then an unweighted mean across radiologists. No bootstrap and no
#  intervals here -- those live in table_localization_bootstrap, which is a
#  separate answer to a separate reviewer comment.
#
#  The per-record metrics come from _localization_records, the same cache the
#  bootstrap table uses, so the two never disagree and the expensive Grad-CAM
#  pass is paid once.

# Metrics the LaTeX table shows, out of the five in BOOTLOC_METRICS. Three per
# group keeps nine plain numeric columns, which fits; the CSV carries all five.
LOCPOS_TEX_METRICS = ["rma", "rra", "iou50"]


def _localization_plain(out_dir: str, prof: dict) -> None:
    """
    Two-level mean of every localisation metric, per pathology, method and
    column group. Writes <stem>.csv and <stem>_meta.json.
    """
    import numpy as np
    import pandas as pd

    recs = _localization_records(out_dir, prof)
    metric_keys = [mk for mk, _ in BOOTLOC_METRICS]

    rows = []
    for label in XAI_LABEL_COLS:
        for method in BOOTLOC_METHOD_ORDER:
            row = {"Pathology": label, "Method": method}
            for gkey, _glabel, thr in BOOTLOC_GROUPS:
                # thr None -> the unfiltered group: every ground-truth positive.
                sub = recs if thr is None else recs[recs["prob_our"] >= thr]
                sub = sub[(sub["pathology"] == label) & (sub["method"] == method)]
                row[f"{gkey}_n"] = int(sub["iid"].nunique())
                if sub.empty:
                    for mk in metric_keys:
                        row[f"{gkey}_{mk}"] = "—"
                    continue
                # Mean per radiologist, then across radiologists -- the same
                # two-level average table_localization_all reports, so these
                # numbers are directly comparable with the published ones.
                agg = sub.groupby("rad")[metric_keys].mean().mean()
                for mk in metric_keys:
                    v = agg[mk]
                    row[f"{gkey}_{mk}"] = "—" if np.isnan(v) else f"{v:.4f}"
            rows.append(row)

    result = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{prof['stem']}.csv")
    result.to_csv(csv_path, index=False)

    n_by = {
        gkey: {
            lab: int(result[(result.Pathology == lab)][f"{gkey}_n"].iloc[0])
            for lab in XAI_LABEL_COLS
        } for gkey, _, _ in BOOTLOC_GROUPS
    }
    meta = {
        "backbone":     prof["label"],
        "source":       "VinDr-CXR radiologist boxes, same images and same "
                        "two-level average as table_localization_all "
                        "(generate_paper_outputs.py)",
        "records":      os.path.join(out_dir, prof["cache"]),
        "methods":      BOOTLOC_METHOD_ORDER,
        "metrics":      [m for _, m in BOOTLOC_METRICS],
        "radiologists": list(XAI_RADIOLOGISTS),
        "groups":       [{"key": k, "label": l,
                          "selection": ("every ground-truth positive: all images "
                                        "with a radiologist box for that "
                                        "pathology, whatever the model predicted"
                                        if t is None else
                                        f"ground-truth positives whose AGM-model "
                                        f"probability is >= {t}")}
                         for k, l, t in BOOTLOC_GROUPS],
        "images_per_group": n_by,
        "note": "No bootstrap and no confidence intervals; see "
                "table_localization_bootstrap for those.",
    }
    with open(os.path.join(out_dir, f"{prof['stem']}_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    show = ["Pathology", "Method"] + [
        f"{g}_{m}" for g, _, _ in BOOTLOC_GROUPS for m in LOCPOS_TEX_METRICS
    ] + [f"{g}_n" for g, _, _ in BOOTLOC_GROUPS]
    print(result[show].to_string(index=False))
    print(f"[{prof['stem']}] -> {csv_path}")


def _localization_plain_tex(out_dir: str, prof: dict) -> None:
    """
    LaTeX render: one table, a metric block per column group, four method rows
    per pathology, best method per column in bold -- the layout of
    table_localization_all_tex extended with the all-positives group.
    """
    import math

    import pandas as pd

    CSV_PATH = os.path.join(out_dir, f"{prof['stem']}.csv")
    TEX_PATH = os.path.join(out_dir, f"{prof['stem']}.tex")

    PATHOLOGY_ORDER = [
        "Atelectasis", "Cardiomegaly", "Consolidation",
        "Lung Opacity", "Pleural Effusion", "Pneumothorax",
    ]
    header = dict(BOOTLOC_METRICS)
    metric_cols = [f"{g}_{m}" for g, _, _ in BOOTLOC_GROUPS
                   for m in LOCPOS_TEX_METRICS]

    df = pd.read_csv(CSV_PATH)

    def _fmt(val) -> str:
        try:
            v = float(val)
            return "---" if math.isnan(v) else f"{v * 100:.1f}"
        except (ValueError, TypeError):
            return "---"

    def _cell(raw, bold: bool) -> str:
        txt = _fmt(raw)
        if txt == "---":
            return "---"
        return rf"\textbf{{{txt}\%}}" if bold else f"{txt}\\%"

    def _best(sub, col):
        """Methods tied at the maximum of `col`, for bolding."""
        vals = {}
        for m in BOOTLOC_METHOD_ORDER:
            if m not in sub.index:
                continue
            try:
                v = float(sub.loc[m, col])
                if not math.isnan(v):
                    vals[m] = v
            except (ValueError, TypeError):
                pass
        if not vals:
            return set()
        top = max(vals.values())
        return {m for m, v in vals.items() if abs(v - top) < 1e-9}

    n_metrics = len(LOCPOS_TEX_METRICS)
    n_cols    = len(metric_cols)
    n_rows    = len(BOOTLOC_METHOD_ORDER)

    L = [
        f"% VinDr-CXR localisation for {prof['label']}, one column group per "
        f"selection ({', '.join(l for _, l, _ in BOOTLOC_GROUPS)}). The counts "
        f"under each pathology are the images in that group; all four methods "
        f"are scored on exactly those, and the aggregation is the two-level "
        f"mean (per radiologist, then across radiologists) of "
        f"table_localization_all. Best method per column in bold.",
        r"\begin{tabular}{ll" + "c" * n_cols + "}",
        r"\toprule",
    ]

    band, rules, col = ["", ""], [], 3
    for _gkey, glabel, _t in BOOTLOC_GROUPS:
        band.append(f"\\multicolumn{{{n_metrics}}}{{c}}{{\\textbf{{{glabel}}}}}")
        rules.append(f"\\cmidrule(lr){{{col}-{col + n_metrics - 1}}}")
        col += n_metrics
    L.append(" & ".join(band) + r" \\")
    L.append("".join(rules))
    L.append(" & ".join([r"\textbf{Pathology}", r"\textbf{Method}"]
                        + [f"\\textbf{{{header[m]}}}" for _ in BOOTLOC_GROUPS
                           for m in LOCPOS_TEX_METRICS]) + r" \\")
    L.append(r"\midrule")

    for path in PATHOLOGY_ORDER:
        sub = df[df["Pathology"] == path].set_index("Method")
        if sub.empty:
            continue

        counts = []
        for gkey, _glabel, t in BOOTLOC_GROUPS:
            n_g = int(sub[f"{gkey}_n"].iloc[0])
            noun = "image" if n_g == 1 else "images"
            qual = "positive" if t is None else f"$>{t:g}$"
            counts.append(f"{{\\scriptsize {n_g} {noun} {qual}}}")
        stack = "\\\\".join([path] + counts)
        lead = (f"\\multirow{{{n_rows}}}{{*}}{{\\shortstack[l]{{{stack}}}}}")

        bold = {c: _best(sub, c) for c in metric_cols}
        for i, method in enumerate(BOOTLOC_METHOD_ORDER):
            if method not in sub.index:
                continue
            row = sub.loc[method]
            cells = [_cell(row[c], method in bold[c]) for c in metric_cols]
            L.append(f"{lead if i == 0 else ''} & {method} & "
                     + " & ".join(cells) + r" \\")
        L.append(r"\midrule")

    if L[-1] == r"\midrule":
        L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")

    os.makedirs(out_dir, exist_ok=True)
    with open(TEX_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[{prof['stem']}_tex] -> {TEX_PATH}")


LOCPOS_PROFILES = {
    k: {**v, "stem": v["stem"].replace("table_localization_bootstrap",
                                       "table_localization_allpos")}
    for k, v in BOOTLOC_PROFILES.items()
}


def table_localization_allpos(out_dir: str) -> None:
    """DenseNet-121 VinDr localisation, with the all-positives column group."""
    _localization_plain(out_dir, LOCPOS_PROFILES["densenet"])


def table_localization_allpos_tex(out_dir: str) -> None:
    """LaTeX render of table_localization_allpos.csv."""
    _localization_plain_tex(out_dir, LOCPOS_PROFILES["densenet"])


def table_localization_allpos_vit(out_dir: str) -> None:
    """
    DeiT-Tiny VinDr localisation, with the all-positives column group.

    The confidence-filtered groups are thin for this backbone (no Pneumothorax
    at all even at 0.8), which is exactly why the all-positives group is worth
    having here.
    """
    _localization_plain(out_dir, LOCPOS_PROFILES["deit"])


def table_localization_allpos_vit_tex(out_dir: str) -> None:
    """LaTeX render of table_localization_allpos_vit.csv."""
    _localization_plain_tex(out_dir, LOCPOS_PROFILES["deit"])


# ═══════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════

ALL = {
    "table_cls_ablation":     table_cls_ablation,
    "table_cls_ablation_tex": table_cls_ablation_tex,
    "table_batch_timing":     table_batch_timing,
    "table_batch_timing_tex": table_batch_timing_tex,
    "table_explainability":         table_explainability,
    "table_explainability_tex":     table_explainability_tex,
    "table_explainability_all":     table_explainability_all,
    "table_explainability_all_tex": table_explainability_all_tex,
    "vindr_eval_counts":        vindr_eval_counts,
    "system_info":              system_info,
    "table_bootstrap":          table_bootstrap,
    "table_bootstrap_tex":      table_bootstrap_tex,
    "table_bootstrap_vit":      table_bootstrap_vit,
    "table_bootstrap_vit_tex":  table_bootstrap_vit_tex,
    "table_localization_bootstrap":     table_localization_bootstrap,
    "table_localization_bootstrap_tex": table_localization_bootstrap_tex,
    "table_localization_bootstrap_vit":     table_localization_bootstrap_vit,
    "table_localization_bootstrap_vit_tex": table_localization_bootstrap_vit_tex,
    "table_localization_allpos":            table_localization_allpos,
    "table_localization_allpos_tex":        table_localization_allpos_tex,
    "table_localization_allpos_vit":        table_localization_allpos_vit,
    "table_localization_allpos_vit_tex":    table_localization_allpos_vit_tex,
}

# Generators run when --only is not given.
DEFAULT = [
    "table_explainability_all", "table_explainability_all_tex",
    "table_localization_allpos", "table_localization_allpos_tex",
    "table_localization_allpos_vit", "table_localization_allpos_vit_tex",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out_dir", default="plots")
    ap.add_argument("--only", nargs="+", default=None,
                    help=f"Generators to run (default: {' '.join(DEFAULT)}). "
                         f"Available: {', '.join(ALL)}")
    args = ap.parse_args()

    targets = args.only if args.only else DEFAULT
    for name in targets:
        if name not in ALL:
            print(f"[WARN] unknown generator: {name}")
            continue
        print(f"\n{'-' * 60}\n{name}\n{'-' * 60}")
        try:
            ALL[name](args.out_dir)
        except Exception:
            print(f"[ERROR] {name}:")
            traceback.print_exc()


if __name__ == "__main__":
    main()
