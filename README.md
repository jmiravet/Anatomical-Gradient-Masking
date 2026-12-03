# Anatomically Guided Gradient Masking (EAGLE)

This repository contains the code used to train and evaluate the models reported in:

> Jose I. Mestre, Núria Moreno-Chamorro, Maribel Castillo, José I. Aliaga, Manuel F. Dolz.
> **Anatomically guided gradient masking for chest X-ray pathology detection and localization.**
> *Information Processing and Management*, 64 (2027) 105310.
> [https://doi.org/10.1016/j.ipm.2026.105310](https://doi.org/10.1016/j.ipm.2026.105310)

The paper proposes **EAGLE** (Explainable Anatomically-Grounded LEarning), a training framework that embeds anatomical priors into multi-label chest X-ray (CXR) classification. It works in two stages:

1. **Anatomical mask generation.** The organ-location pipeline of ERSM (Enhanced ROI Selection Method) segments the lungs of every frontal CheXpert radiograph and derives three soft group masks per image, with no manual annotation: full lung (M^L), lower lung zones for pleural effusion (M^E), and the mediastinum for cardiomegaly (M^C).
2. **Anatomical Gradient Masking (AGM).** During training, the gradient that reaches the layer read by Grad-CAM is attenuated outside the mask of each pathology group. AGM is applied at `denseblock4` for DenseNet-121 and at `blocks[-1].norm1` for DeiT-Tiny/16. It acts only on the backward pass, so inference is unchanged.

Target pathologies: Cardiomegaly, Lung Opacity, Consolidation, Atelectasis, Pneumothorax, and Pleural Effusion. Models are trained on [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/). [VinDr-CXR](https://physionet.org/content/vindr-cxr/) is used only as a held-out test set for localization against radiologist bounding boxes. No VinDr-CXR image is seen during training.

The repository holds code only. Datasets, trained weights, result files, and figures are not included.

## Installation

```bash
pip install -r requirements.txt
```

The experiments in the paper ran on Python 3.11, PyTorch 2.12 (CUDA 12.6), torchvision 0.27, NumPy 2.4, scikit-learn 1.8, and OpenCV 4.13, on a single NVIDIA H100.

Dataset paths are set in the `CONFIG` dictionary at the top of each script (by default `/scratch/CheXpert-v1.0/...` and `/scratch/VinDr/...`). Edit them to match your local copies.

## Reproducing the paper

Run the steps in this order:

1. **Stage 1, anatomical masks.** `roi_dataset_chexpert_all.py` computes the three group masks for every frontal CheXpert image (saved as `.npy`) and writes the CSVs that the AGM training scripts read.
2. **Stage 2, training.** Train the baseline and the AGM model for each backbone:
   - DenseNet-121: `train_cnn.py` (Baseline) and `train_cnn_agm.py` (EAGLE).
   - DeiT-Tiny/16: `train_vit.py` (Baseline) and `train_vit_agm.py` (EAGLE).
   - Random-mask control: `train_cnn_random_mask.py`. By default it uses `--keep-prob match_ersm`, which matches the average fraction of suppressed positions of the anatomical masks.
3. **Evaluation.** `evaluate.py` scores the trained checkpoints. It prints the results and, with `--output`, also saves them as JSON:

   ```bash
   # ROC-AUC / PR-AUC on the CheXpert train and validation splits
   python evaluate.py classification --backbone densenet \
       --checkpoint Baseline=models/best_densenet_baseline_v4.pt \
       --checkpoint EAGLE=models/best_densenet_enhanced_fullbackward_v4.pt

   # Grad-CAM localization against the VinDr-CXR radiologist boxes
   python evaluate.py localization --backbone densenet \
       --baseline models/best_densenet_baseline_v4.pt \
       --agm      models/best_densenet_enhanced_fullbackward_v4.pt

   # Perturbation-based explainability (DenseNet-121)
   python evaluate.py perturbation \
       --baseline models/best_densenet_baseline_v4.pt \
       --agm      models/best_densenet_enhanced_fullbackward_v4.pt
   ```

   Use `--backbone deit_tiny` with the DeiT-Tiny checkpoints. The VinDr-CXR paths are set at the top of `evaluate.py`.

The training scripts write checkpoints to `models/best_<run_name>.pt` (highest validation macro ROC-AUC) and, except for the AGM scripts, also `models/last_<run_name>.pt`.

### Where each result comes from

| Paper | Training | Evaluation |
|---|---|---|
| Table 3, sample counts | | `dataset_stats.py` |
| Table 4, classification, DenseNet-121 | `train_cnn.py`, `train_cnn_agm.py` | `evaluate.py classification --backbone densenet` |
| Table 6, classification, DeiT-Tiny | `train_vit.py`, `train_vit_agm.py` | `evaluate.py classification --backbone deit_tiny` |
| Table 7, localization, DenseNet-121 | as Table 4 | `evaluate.py localization --backbone densenet` |
| Table 8, localization, DeiT-Tiny | as Table 6 | `evaluate.py localization --backbone deit_tiny` |
| Table 9, perturbation-based explainability | as Table 4 | `evaluate.py perturbation` |
| Table 10, random-mask ablation | `train_cnn_random_mask.py` | `evaluate.py classification` with the three DenseNet-121 checkpoints |
| Fig. 8 and Section 6.3, training cost per batch | | `bench_backward.py` |

## Repository contents

### Core methods

| Script | Description |
|---|---|
| [ersm.py](ersm.py) | ERSM organ location: lung segmentation (`segment_lungs`, multi-Otsu thresholding and morphology), pathology-specific soft masks (`get_anatomical_mask`), and `intersect_cam_with_mask`, which applies ERSM as a post-hoc correction to a Grad-CAM heatmap (the ERSM rows of the localization tables). |
| [agm_backward.py](agm_backward.py) | Efficient AGM backward pass. Each group backward stops at the shallowest masked block; the masked gradients are summed there and one shared backward carries them through the rest of the network. This gives exactly the same gradients as running one full backward per group (see `bench_backward.py`). |
| [gradcam.py](gradcam.py) | Grad-CAM for CNNs (`GradCAM`) and ViTs (`ViTGradCAM`, on the patch tokens of `blocks[-1].norm1`), target-layer resolution, and `load_cxr_model` for every checkpoint type produced here. |
| [utils.py](utils.py) | Shared constants mapping each pathology to its mask group (`MASK_GROUPS`, `PATHOLOGY_TO_MASK_GROUP`) and DataLoader worker sizing. |

### Data preparation

| Script | Description |
|---|---|
| [roi_dataset_chexpert_all.py](roi_dataset_chexpert_all.py) | Stage 1 of EAGLE: precomputes one mask per group (Cardiomegaly, Pleural Effusion, Lung) for all frontal CheXpert images and writes a CSV with the mask paths and coverage statistics. |
| [dataset_stats.py](dataset_stats.py) | Descriptive statistics of CheXpert and VinDr-CXR (sample, patient, and per-pathology counts), using the same filtering and labeling rules as training. |

### Training

| Script | Description |
|---|---|
| [train_cnn.py](train_cnn.py) | Baseline: ImageNet-pretrained DenseNet-121 fine-tuned on CheXpert at 320×320. AdamW with differential learning rates, cosine schedule with warmup, 100 epochs, batch size 128, U-Ones for Atelectasis and U-Zeros for the other pathologies. |
| [train_cnn_agm.py](train_cnn_agm.py) | EAGLE with DenseNet-121: same setup as the baseline, plus one masked backward per anatomical group. Reads the CSV from `roi_dataset_chexpert_all.py`. |
| [train_cnn_random_mask.py](train_cnn_random_mask.py) | Random-mask control (Section 6.7): identical to `train_cnn_agm.py` except that the anatomical masks are replaced by a single random binary mask, shared by all pathologies and resampled at every iteration. |
| [train_vit.py](train_vit.py) | Baseline with DeiT-Tiny/16 at 224×224 (`timm`). |
| [train_vit_agm.py](train_vit_agm.py) | EAGLE with DeiT-Tiny/16: the group masks are resized to the 14×14 patch grid and applied to the patch-token gradient at `blocks[-1].norm1`. The CLS token is not masked. |

### Evaluation

| Script | Description |
|---|---|
| [evaluate.py](evaluate.py) | Three subcommands. `classification`: per-pathology and macro ROC-AUC / PR-AUC on CheXpert for any number of checkpoints, with uncertain training labels excluded per pathology. `localization`: RMA, RRA, and IoU@0.10/0.25/0.50 on VinDr-CXR for the Baseline Grad-CAM, the ERSM mask, the Baseline Grad-CAM corrected with ERSM, and the AGM model's Grad-CAM, over all positive images and at AGM confidence ≥0.8 and ≥0.9 (mean per radiologist, then across radiologists). `perturbation`: occlusion sensitivity, deletion/insertion, and artifact perturbation for the DenseNet-121 Baseline and AGM models. |
| [bench_backward.py](bench_backward.py) | Per-phase timing of one training batch for the baseline, the literal AGM with one full backward per group, and the shared-backward AGM, with an optional check that both AGM variants give the same gradients. |

### Auxiliary scripts not used for the paper's results

| Script | Description |
|---|---|
| [finetune_vindr.py](finetune_vindr.py) | Fine-tuning of a CheXpert baseline on VinDr-CXR. Not used in the paper, where VinDr-CXR is a held-out test set, but `dataset_stats.py` imports its VinDr-CXR loading and labeling functions. |
| [finetune_vindr_agm.py](finetune_vindr_agm.py) | The same fine-tuning, starting from an AGM model and keeping the gradient masking. |
| [split_vindr.py](split_vindr.py), [roi_dataset_vindr.py](roi_dataset_vindr.py) | Train/validation split and ERSM masks for VinDr-CXR, used only by the fine-tuning scripts. |
| [keras_to_pytorch.py](keras_to_pytorch.py) | Converts a Keras `.h5` model from an earlier TensorFlow implementation to PyTorch. |

## Related work

ERSM was introduced as a post-hoc correction of Grad-CAM heatmaps in:

> Núria Moreno-Chamorro, Maribel Castillo, José I. Aliaga, Manuel F. Dolz.
> Enhanced ROI selection in deep learning heatmaps: Refining pathology detection in chest X-ray imaging.
> In *2025 3rd International Conference on Foundation and Large Language Models (FLLM)*, pp. 1151–1158.
> [https://doi.org/10.1109/FLLM67465.2025.11391133](https://doi.org/10.1109/FLLM67465.2025.11391133)

## Citation

If you use this code, please cite:

```bibtex
@article{mestre2027anatomically,
  title   = {Anatomically guided gradient masking for chest {X}-ray pathology detection and localization},
  author  = {Mestre, Jose I. and Moreno-Chamorro, N{\'u}ria and Castillo, Maribel and Aliaga, Jos{\'e} I. and Dolz, Manuel F.},
  journal = {Information Processing and Management},
  volume  = {64},
  pages   = {105310},
  year    = {2027},
  doi     = {10.1016/j.ipm.2026.105310}
}
```
