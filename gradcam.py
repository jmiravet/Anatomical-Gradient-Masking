"""
Grad-CAM utilities — single-image (inference) and batch (training) variants,
plus model/layer helpers used across the project.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

# NOTE: get_patch_grid / get_num_prefix_tokens are intentionally duplicated
# here rather than imported from train_vit_agm.py. That module mutates the
# CONFIG dict shared with train_vit.py at import time (module-level
# CONFIG.update({...})), so importing anything from it as a side channel
# would silently corrupt train_vit.CONFIG for any other generator running
# in the same process (e.g. table_cls_vit in generate_paper_outputs.py).


# ------------------------------------------------------------------ #
#  Single-image Grad-CAM (inference / dataset generation)             #
# ------------------------------------------------------------------ #
class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model       = model
        self.gradients   = None
        self.activations = None
        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach())
        )
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach())
        )

    def generate(self, image_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Returns a normalised [0,1] CAM heatmap (H_feat, W_feat)."""
        self.model.zero_grad()
        logits = self.model(image_tensor)
        logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        raw     = (weights * self.activations).sum(dim=1, keepdim=True)
        cam     = F.relu(raw).squeeze().cpu().numpy()
        cam    -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        else:
            # ReLU zeroed all activations (weighted sums are all negative).
            # Fall back to abs-value normalization so the figure remains informative.
            cam = np.abs(raw.squeeze().cpu().numpy())
            if cam.max() > 0:
                cam /= cam.max()
        return cam


def get_patch_grid(model: nn.Module) -> Tuple[int, int]:
    """(H_p, W_p) patch-token grid, e.g. (14, 14) for patch16 @ 224."""
    return model.backbone.patch_embed.grid_size


def get_num_prefix_tokens(model: nn.Module) -> int:
    """Number of non-patch tokens (CLS [+ distillation]) prepended to the
    patch sequence; excluded from the Grad-CAM spatial weighting since they
    carry no fixed spatial location."""
    return getattr(model.backbone, "num_prefix_tokens", 1)


class ViTGradCAM:
    """
    Grad-CAM adapted for ViT/DeiT backbones (single image, batch size 1).

    Standard Grad-CAM reads a (C, H, W) conv feature map. A ViT has no such
    map: every block operates on a (B, N, C) token sequence (1 CLS token +
    N patch tokens) at constant resolution. We hook the output of
    `target_layer` (expected to be blocks[-1].norm1, the pre-attention
    LayerNorm of the last transformer block, the same target layer the
    pytorch-grad-cam library uses for ViT/DeiT) and, at generate() time,
    drop the CLS (+ distillation) token(s), then apply the standard
    Grad-CAM recipe (per-channel gradient-averaged weights, ReLU-activated
    weighted sum) over the remaining patch tokens before reshaping to the
    (H_p, W_p) patch grid, following the same row-major order the patch
    embedding used to flatten the image into patches.

    blocks[-1].norm1 rather than blocks[-1]'s own output: with the standard
    ViT pooling (global_pool="token"), the classifier reads only the CLS row
    of the last block's own output, so the gradient at the patch-token rows
    of that tensor is exactly zero. Patch tokens only reach the loss through
    the self-attention computed inside the last block, so norm1's output
    (that block's attention input) is the deepest point with a nonzero
    patch-token gradient.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module,
                 grid_size: Tuple[int, int], num_prefix: int):
        self.model      = model
        self.grid_size  = grid_size
        self.num_prefix = num_prefix
        self.tokens     = None
        self.grad       = None
        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "tokens", o.detach())
        )
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "grad", go[0].detach())
        )

    def generate(self, image_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Returns a normalised [0,1] CAM heatmap (H_p, W_p)."""
        self.model.zero_grad()
        logits = self.model(image_tensor)
        logits[0, class_idx].backward()

        gh, gw = self.grid_size
        patch_grad = self.grad[:, self.num_prefix:, :]     # (1, N, C)
        patch_act  = self.tokens[:, self.num_prefix:, :]    # (1, N, C)

        weights = patch_grad.mean(dim=1, keepdim=True)             # (1, 1, C)
        raw     = (weights * patch_act).sum(dim=2)                 # (1, N) — pre-ReLU, signed
        cam     = F.relu(raw).squeeze(0).reshape(gh, gw).cpu().numpy()
        cam    -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        else:
            # ReLU zeroed all activations (weighted sums are all negative).
            # Fall back to abs-value normalization so the figure remains informative.
            cam = np.abs(raw.squeeze(0).reshape(gh, gw).cpu().numpy())
            if cam.max() > 0:
                cam /= cam.max()
        return cam


# ------------------------------------------------------------------ #
#  Batch Grad-CAM (training loop — no extra forward pass)             #
# ------------------------------------------------------------------ #
def batch_grad_cam(
    logits:     torch.Tensor,   # (B, num_classes) — in computation graph
    feat_maps:  torch.Tensor,   # (B, C_f, H_f, W_f) — in computation graph
    probs:      torch.Tensor,   # (B, num_classes) — detached
    threshold:  float,
    image_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Grad-CAM for a whole batch in a single autograd.grad call.

    Linearity trick: logits[b, c] depends only on feat_maps[b], so a
    weighted scalar over all active (b, c) pairs gives per-sample gradients
    without cross-sample interference.

    Returns
    -------
    cams       (B, 1, H, W) float [0,1], resized to image_size
    any_active (B,)          bool — samples with at least one active class
    """
    active     = probs >= threshold          # (B, num_classes)
    any_active = active.any(dim=1)           # (B,)
    B          = logits.size(0)

    if not any_active.any():
        return logits.new_zeros(B, 1, image_size, image_size), any_active

    active_w   = active.float()
    active_w   = active_w / active_w.sum(dim=1, keepdim=True).clamp(min=1.0)
    cam_scalar = (logits * active_w.detach()).sum()

    (cam_grads,) = torch.autograd.grad(cam_scalar, feat_maps, retain_graph=True)

    with torch.no_grad():
        weights = cam_grads.mean(dim=(2, 3), keepdim=True)            # (B, C_f, 1, 1)
        raw     = F.relu(
            (weights * feat_maps.detach()).sum(dim=1, keepdim=True)
        )                                                               # (B, 1, H_f, W_f)

        flat  = raw.view(B, -1)
        r_min = flat.min(dim=1).values.view(B, 1, 1, 1)
        r_max = flat.max(dim=1).values.view(B, 1, 1, 1)
        cams  = (raw - r_min) / (r_max - r_min + 1e-8)

        cams = F.interpolate(
            cams, size=(image_size, image_size),
            mode="bilinear", align_corners=False,
        )                                                               # (B, 1, H, W)

    return cams, any_active


# ------------------------------------------------------------------ #
#  Target-layer selection                                              #
# ------------------------------------------------------------------ #
def get_target_layer(
    model:              nn.Module,
    net_key:            str,
    model_source:       str           = "train_cnn",
    target_layer_path:  Optional[str] = None,
) -> nn.Module:
    if model_source == "keras_converted" or not hasattr(model, "backbone"):
        if target_layer_path is not None:
            mod = model
            for part in target_layer_path.split("."):
                mod = getattr(mod, part)
            return mod
        last_conv = None
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is None:
            raise ValueError("No Conv2d found in keras_converted model")
        return last_conv
    # "train_cnn" and "train_cnn_enhanced" both wrap the torchvision backbone
    # inside CXRModel with a .backbone attribute.
    net_key = net_key.lower()
    if "densenet" in net_key or net_key in {"121", "169"}:
        return model.backbone.features.denseblock4
    elif "resnet" in net_key or net_key in {"50", "152"}:
        return model.backbone.layer4
    elif "deit" in net_key or "vit" in net_key:
        # ViT/DeiT target layer for Grad-CAM (and, in train_vit_agm.py, for
        # AGM): the pre-attention LayerNorm of the last transformer block.
        # See ViTGradCAM above for why blocks[-1].norm1 and not blocks[-1].
        return model.backbone.blocks[-1].norm1
    raise ValueError(f"Arquitectura no reconocida: {net_key}")


# ------------------------------------------------------------------ #
#  Model loading                                                       #
# ------------------------------------------------------------------ #
def load_cxr_model(
    model_path:   str,
    device:       torch.device,
    model_source: str = "train_cnn",
) -> nn.Module:
    """
    Loads a CXR classifier checkpoint.

    model_source:
      "train_cnn"          — checkpoint from train_cnn.py
      "train_cnn_enhanced" — checkpoint from train_cnn_enhanced_fullbackward.py;
                             identical CXRModel architecture, different training loop
      "train_vit"          — checkpoint from train_vit.py or train_vit_agm.py;
                             both use the same CXRModel/build_model from train_vit.py
      "keras_converted"    — checkpoint from keras_to_pytorch.py
    """
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    if model_source == "keras_converted" or "tf2torch_model" in model_path:
        model = ckpt["model"]
        model.load_state_dict(ckpt["model_state_dict"])
        # The Keras Dense output layer was converted with its sigmoid activation
        # (activation='sigmoid'), so the model already returns probabilities.
        # Strip that sigmoid to make this model return raw logits, consistent
        # with train_cnn models — all callers apply .sigmoid() uniformly.
        if hasattr(model, "layer_dict") and "output" in model.layer_dict:
            out = model.layer_dict["output"]
            children = list(out.children())
            if children and isinstance(children[-1], nn.Sigmoid):
                # Replace Sequential(Linear, Sigmoid) with just Linear
                model.layer_dict["output"] = children[0] if len(children) == 2 else nn.Sequential(*children[:-1])
    elif model_source == "train_vit":
        # Lazy import: train_vit.py only, never train_vit_agm.py, which
        # mutates the shared CONFIG dict at import time (see the note at the
        # top of this file) and would corrupt it for other callers in the
        # same process. Both train_vit.py and train_vit_agm.py checkpoints
        # use the identical CXRModel architecture from train_vit.build_model.
        from train_vit import build_model
        cfg      = ckpt.get("config", {})
        net_type = cfg.get("model_name") or ckpt.get("model_name") or "deit_tiny"
        model    = build_model(net_type, device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        # Both "train_cnn" and "train_cnn_enhanced" use CXRModel from build_model.
        # Enhanced checkpoints store model_name inside config just like plain ones.
        from train_cnn import build_model  # lazy to avoid circular imports
        cfg      = ckpt.get("config", {})
        net_type = cfg.get("model_name") or ckpt.get("model_name") or "densenet"
        model    = build_model(net_type, device)
        model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model
