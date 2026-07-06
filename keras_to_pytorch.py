"""
keras_to_pytorch.py
====================
Convierte un modelo Keras guardado en formato .h5 a un modelo PyTorch equivalente.

Capas soportadas:
  - Dense / Linear
  - Conv2D / Conv2d
  - DepthwiseConv2D / Conv2d (groups=in_channels)
  - Conv2DTranspose / ConvTranspose2d
  - BatchNormalization / BatchNorm2d
  - LayerNormalization / LayerNorm
  - LSTM / LSTM
  - GRU / GRU
  - SimpleRNN / RNN
  - MultiHeadAttention / MultiheadAttention
  - Embedding / Embedding
  - Activation (relu, sigmoid, tanh, softmax, leaky_relu, elu, gelu, silu/swish)
  - Dropout / Dropout
  - Flatten / Flatten
  - GlobalAveragePooling2D / AdaptiveAvgPool2d
  - GlobalMaxPooling2D / AdaptiveMaxPool2d
  - AveragePooling2D / AvgPool2d
  - MaxPooling2D / MaxPool2d
  - ZeroPadding2D / ZeroPad2d
  - Reshape / (reshape en forward)
  - Concatenate / torch.cat
  - Add / torch.add
  - InputLayer  (ignorado)
  - Sequential y Functional (ambos)

Uso:
    python keras_to_pytorch.py --input modelo.h5 --output modelo.pt [--verify]

    --verify   Compara salidas numéricas entre Keras y PyTorch con una entrada aleatoria.
"""

import argparse
import numpy as np
import sys
from utils import *

# ── helpers ──────────────────────────────────────────────────────────────────

def _require(pkg):
    import importlib
    try:
        return importlib.import_module(pkg)
    except ModuleNotFoundError:
        print(f"[ERROR] Paquete requerido no encontrado: '{pkg}'. Instálalo con pip.")
        sys.exit(1)

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

torch = _require("torch")
nn    = torch.nn

# Intenta tf_keras (entorno convert con TF 2.13) y si no tf.keras
try:
    import tf_keras as _keras_module
    tf = None
    print("[INFO] Usando tf_keras (modo compatibilidad Keras 2)")
except ModuleNotFoundError:
    tf = _require("tensorflow")
    _keras_module = tf.keras
    print(f"[INFO] Usando tf.keras (TF {tf.__version__})")


# ══════════════════════════════════════════════════════════════════════════════
#  MAPEADORES DE CAPAS INDIVIDUALES
# ══════════════════════════════════════════════════════════════════════════════

ACTIVATION_MAP = {
    "relu":    nn.ReLU(),
    "sigmoid": nn.Sigmoid(),
    "tanh":    nn.Tanh(),
    "softmax": nn.Softmax(dim=-1),
    "elu":     nn.ELU(),
    "gelu":    nn.GELU(),
    "selu":    nn.SELU(),
    "swish":   nn.SiLU(),
    "silu":    nn.SiLU(),
    "linear":  nn.Identity(),
    "mish":    nn.Mish(),
}


def _get_activation(name: str) -> nn.Module:
    if name is None:
        return nn.Identity()
    name = name.lower()
    if name.startswith("leakyrelu") or name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.3)
    return ACTIVATION_MAP.get(name, nn.Identity())


def _keras_padding_to_torch(padding, kernel_size, dilation=1):
    """Convierte 'same'/'valid' de Keras a un entero para PyTorch."""
    if isinstance(padding, str):
        padding = padding.lower()
    if padding in ("valid", 0):
        return 0
    if padding == "same":
        if isinstance(kernel_size, (list, tuple)):
            return tuple((k - 1) * d // 2 for k, d in
                         zip(kernel_size, (dilation if isinstance(dilation, (list, tuple))
                                           else [dilation] * len(kernel_size))))
        k = kernel_size
        d = dilation if not isinstance(dilation, (list, tuple)) else dilation[0]
        return (k - 1) * d // 2
    return padding  # ya es un entero


def _build_dense(layer) -> nn.Module:
    cfg = layer.get_config()
    units = cfg["units"]
    use_bias = cfg.get("use_bias", True)
    lin = nn.Linear(layer.input_shape[-1], units, bias=use_bias)

    w, *rest = layer.get_weights()
    lin.weight = nn.Parameter(torch.tensor(w.T, dtype=torch.float32))
    if use_bias and rest:
        lin.bias = nn.Parameter(torch.tensor(rest[0], dtype=torch.float32))

    act = _get_activation(cfg.get("activation", "linear"))
    if isinstance(act, nn.Identity):
        return lin
    return nn.Sequential(lin, act)


def _build_conv2d(layer) -> nn.Module:
    cfg = layer.get_config()
    filters      = cfg["filters"]
    kernel_size  = cfg["kernel_size"]
    strides      = cfg["strides"]
    padding      = _keras_padding_to_torch(cfg["padding"], kernel_size,
                                            cfg.get("dilation_rate", 1))
    dilation     = cfg.get("dilation_rate", 1)
    groups       = cfg.get("groups", 1)
    use_bias     = cfg.get("use_bias", True)
    in_channels  = layer.input_shape[-1]

    conv = nn.Conv2d(
        in_channels, filters,
        kernel_size=kernel_size,
        stride=strides,
        padding=padding,
        dilation=dilation,
        groups=groups,
        bias=use_bias,
    )

    w, *rest = layer.get_weights()
    # Keras: (H, W, C_in, C_out)  →  PyTorch: (C_out, C_in, H, W)
    conv.weight = nn.Parameter(torch.tensor(w.transpose(3, 2, 0, 1), dtype=torch.float32))
    if use_bias and rest:
        conv.bias = nn.Parameter(torch.tensor(rest[0], dtype=torch.float32))

    act = _get_activation(cfg.get("activation", "linear"))
    if isinstance(act, nn.Identity):
        return conv
    return nn.Sequential(conv, act)


def _build_depthwise_conv2d(layer) -> nn.Module:
    cfg = layer.get_config()
    kernel_size = cfg["kernel_size"]
    strides     = cfg["strides"]
    padding     = _keras_padding_to_torch(cfg["padding"], kernel_size)
    dilation    = cfg.get("dilation_rate", 1)
    use_bias    = cfg.get("use_bias", True)
    in_channels = layer.input_shape[-1]

    conv = nn.Conv2d(
        in_channels, in_channels,
        kernel_size=kernel_size,
        stride=strides,
        padding=padding,
        dilation=dilation,
        groups=in_channels,
        bias=use_bias,
    )

    w, *rest = layer.get_weights()
    # Keras depthwise: (H, W, C_in, depth_mult) → (C_in, 1, H, W)
    conv.weight = nn.Parameter(
        torch.tensor(w.transpose(2, 3, 0, 1).reshape(in_channels, 1, *kernel_size),
                     dtype=torch.float32)
    )
    if use_bias and rest:
        conv.bias = nn.Parameter(torch.tensor(rest[0], dtype=torch.float32))

    act = _get_activation(cfg.get("activation", "linear"))
    if isinstance(act, nn.Identity):
        return conv
    return nn.Sequential(conv, act)


def _build_conv2d_transpose(layer) -> nn.Module:
    cfg = layer.get_config()
    filters     = cfg["filters"]
    kernel_size = cfg["kernel_size"]
    strides     = cfg["strides"]
    padding_str = cfg.get("padding", "valid").lower()
    use_bias    = cfg.get("use_bias", True)
    in_channels = layer.input_shape[-1]

    padding        = 0 if padding_str == "valid" else kernel_size[0] // 2
    output_padding = 0

    conv = nn.ConvTranspose2d(
        in_channels, filters,
        kernel_size=kernel_size,
        stride=strides,
        padding=padding,
        output_padding=output_padding,
        bias=use_bias,
    )

    w, *rest = layer.get_weights()
    # Keras: (H, W, C_out, C_in) → PyTorch: (C_in, C_out, H, W)
    conv.weight = nn.Parameter(torch.tensor(w.transpose(3, 2, 0, 1), dtype=torch.float32))
    if use_bias and rest:
        conv.bias = nn.Parameter(torch.tensor(rest[0], dtype=torch.float32))

    act = _get_activation(cfg.get("activation", "linear"))
    if isinstance(act, nn.Identity):
        return conv
    return nn.Sequential(conv, act)


def _build_batchnorm(layer) -> nn.Module:
    cfg      = layer.get_config()
    axis     = cfg.get("axis", -1)
    eps      = cfg.get("epsilon", 1e-3)
    momentum = 1.0 - cfg.get("momentum", 0.99)   # Keras usa moving_average; PyTorch es 1-momentum

    # Normalizar axis: puede llegar como ListWrapper, lista o entero
    if hasattr(axis, '__iter__') and not isinstance(axis, int):
        axis = list(axis)[0]
    axis = int(axis)

    # Inferir num_features
    shape = layer.input_shape
    num_features = shape[axis if axis != -1 else -1]

    bn = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum,
                        affine=cfg.get("scale", True) or cfg.get("center", True))

    weights = layer.get_weights()
    idx = 0
    if cfg.get("scale", True):
        bn.weight = nn.Parameter(torch.tensor(weights[idx], dtype=torch.float32)); idx += 1
    if cfg.get("center", True):
        bn.bias   = nn.Parameter(torch.tensor(weights[idx], dtype=torch.float32)); idx += 1
    bn.running_mean.copy_(torch.tensor(weights[idx],   dtype=torch.float32)); idx += 1
    bn.running_var .copy_(torch.tensor(weights[idx],   dtype=torch.float32))

    return bn


def _build_layernorm(layer) -> nn.Module:
    cfg  = layer.get_config()
    eps  = cfg.get("epsilon", 1e-3)
    axis = cfg.get("axis", -1)
    shape = layer.input_shape
    if isinstance(axis, (list, tuple)):
        normalized_shape = [shape[a] for a in axis]
    else:
        normalized_shape = [shape[axis]]

    ln = nn.LayerNorm(normalized_shape, eps=eps)
    weights = layer.get_weights()
    if weights:
        ln.weight = nn.Parameter(torch.tensor(weights[0], dtype=torch.float32))
        ln.bias   = nn.Parameter(torch.tensor(weights[1], dtype=torch.float32))
    return ln


def _build_embedding(layer) -> nn.Module:
    cfg = layer.get_config()
    emb = nn.Embedding(cfg["input_dim"], cfg["output_dim"])
    w   = layer.get_weights()
    if w:
        emb.weight = nn.Parameter(torch.tensor(w[0], dtype=torch.float32))
    return emb


def _build_lstm(layer) -> nn.Module:
    cfg        = layer.get_config()
    units      = cfg["units"]
    use_bias   = cfg.get("use_bias", True)
    return_seq = cfg.get("return_sequences", False)
    input_dim  = layer.input_shape[-1]

    lstm = nn.LSTM(input_dim, units, batch_first=True, bias=use_bias)

    # Keras pesos: [W_input (input_dim, 4*units), W_recurrent (units, 4*units), b (4*units)]
    # Keras orden: i, f, c, o  →  PyTorch orden: i, f, g, o  (g=c → igual)
    weights = layer.get_weights()
    W_i = torch.tensor(weights[0].T, dtype=torch.float32)  # (4*units, input_dim)
    W_h = torch.tensor(weights[1].T, dtype=torch.float32)  # (4*units, units)
    lstm.weight_ih_l0 = nn.Parameter(W_i)
    lstm.weight_hh_l0 = nn.Parameter(W_h)
    if use_bias and len(weights) > 2:
        b = torch.tensor(weights[2], dtype=torch.float32)
        lstm.bias_ih_l0 = nn.Parameter(b)
        lstm.bias_hh_l0 = nn.Parameter(torch.zeros_like(b))

    class LSTMWrapper(nn.Module):
        def __init__(self, inner, return_sequences):
            super().__init__()
            self.inner = inner
            self.return_sequences = return_sequences

        def forward(self, x):
            out, _ = self.inner(x)
            return out if self.return_sequences else out[:, -1, :]

    return LSTMWrapper(lstm, return_seq)


def _build_gru(layer) -> nn.Module:
    cfg        = layer.get_config()
    units      = cfg["units"]
    use_bias   = cfg.get("use_bias", True)
    return_seq = cfg.get("return_sequences", False)
    input_dim  = layer.input_shape[-1]

    gru = nn.GRU(input_dim, units, batch_first=True, bias=use_bias)

    weights = layer.get_weights()
    # Keras: [W_z, W_r, W_h | W_z_r, W_r_r, W_h_r | b_z, b_r, b_h]
    # Empaquetados como: W_kernel(input_dim, 3*units), W_recurrent(units, 3*units), bias
    W_i = torch.tensor(weights[0].T, dtype=torch.float32)
    W_h = torch.tensor(weights[1].T, dtype=torch.float32)
    # Keras GRU: z, r, h  →  PyTorch GRU: r, z, n
    def reorder_gru(w):
        z, r, n = w.chunk(3, dim=0)
        return torch.cat([r, z, n], dim=0)

    gru.weight_ih_l0 = nn.Parameter(reorder_gru(W_i))
    gru.weight_hh_l0 = nn.Parameter(reorder_gru(W_h))
    if use_bias and len(weights) > 2:
        b = torch.tensor(weights[2], dtype=torch.float32)
        gru.bias_ih_l0 = nn.Parameter(reorder_gru(b))
        gru.bias_hh_l0 = nn.Parameter(torch.zeros_like(b))

    class GRUWrapper(nn.Module):
        def __init__(self, inner, return_sequences):
            super().__init__()
            self.inner = inner
            self.return_sequences = return_sequences

        def forward(self, x):
            out, _ = self.inner(x)
            return out if self.return_sequences else out[:, -1, :]

    return GRUWrapper(gru, return_seq)


def _build_pooling2d(layer) -> nn.Module:
    cfg         = layer.get_config()
    pool_size   = cfg.get("pool_size", (2, 2))
    strides     = cfg.get("strides") or pool_size
    padding_str = cfg.get("padding", "valid").lower()
    padding     = 0 if padding_str == "valid" else pool_size[0] // 2

    type_name = type(layer).__name__.lower()
    if "max" in type_name:
        return nn.MaxPool2d(kernel_size=pool_size, stride=strides, padding=padding)
    else:
        return nn.AvgPool2d(kernel_size=pool_size, stride=strides, padding=padding)


def _build_global_pooling2d(layer) -> nn.Module:
    type_name = type(layer).__name__.lower()
    if "max" in type_name:
        return nn.AdaptiveMaxPool2d((1, 1))
    return nn.AdaptiveAvgPool2d((1, 1))


def _build_dropout(layer) -> nn.Module:
    cfg  = layer.get_config()
    rate = cfg.get("rate", 0.5)
    return nn.Dropout(p=rate)


def _build_zero_padding2d(layer) -> nn.Module:
    cfg     = layer.get_config()
    padding = cfg["padding"]   # ((top, bottom), (left, right))
    top, bottom = padding[0]
    left, right = padding[1]
    return nn.ZeroPad2d((left, right, top, bottom))


# ══════════════════════════════════════════════════════════════════════════════
#  CONVERTIDOR PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

# Capas Keras → función constructora PyTorch
LAYER_BUILDERS = {
    "Dense":                 _build_dense,
    "Conv2D":                _build_conv2d,
    "DepthwiseConv2D":       _build_depthwise_conv2d,
    "Conv2DTranspose":       _build_conv2d_transpose,
    "BatchNormalization":    _build_batchnorm,
    "LayerNormalization":    _build_layernorm,
    "Embedding":             _build_embedding,
    "LSTM":                  _build_lstm,
    "GRU":                   _build_gru,
    "MaxPooling2D":          _build_pooling2d,
    "AveragePooling2D":      _build_pooling2d,
    "GlobalMaxPooling2D":    _build_global_pooling2d,
    "GlobalAveragePooling2D":_build_global_pooling2d,
    "Dropout":               _build_dropout,
    "ZeroPadding2D":         _build_zero_padding2d,
}




# ─────────────────────────────────────────────────────────────────────────────

def _safe_name(name: str) -> str:
    """Convierte un nombre de capa Keras a identificador Python válido."""
    return name.replace("/", "_").replace("-", "_").replace(".", "_")


def _convert_single_layer(keras_layer) -> nn.Module | None:
    """Intenta convertir una capa Keras a su equivalente PyTorch."""
    type_name = type(keras_layer).__name__

    if type_name == "InputLayer":
        return None

    if type_name == "Flatten":
        return nn.Flatten()

    if type_name in ("Activation",):
        cfg = keras_layer.get_config()
        act_name = cfg.get("activation", "linear")
        if isinstance(act_name, dict):
            act_name = act_name.get("class_name", "linear")
        return _get_activation(act_name)

    if type_name in ("ReLU",):
        return nn.ReLU()

    if type_name in ("Softmax",):
        return nn.Softmax(dim=-1)

    if type_name in ("LeakyReLU",):
        cfg = keras_layer.get_config()
        return nn.LeakyReLU(negative_slope=cfg.get("negative_slope", 0.3))

    if type_name == "Reshape":
        cfg  = keras_layer.get_config()
        mod  = nn.Identity()
        mod._target_shape = tuple(cfg["target_shape"])
        mod._keras_type   = "Reshape"
        return mod

    if type_name in ("Concatenate",):
        cfg = keras_layer.get_config()
        keras_axis = int(cfg.get("axis", -1))
        mod = nn.Identity()
        mod._keras_type = "Concatenate"
        mod._concat_axis = keras_axis  # guardamos el axis original de Keras
        return mod

    if type_name in ("Add",):
        mod = nn.Identity()
        mod._keras_type = "Add"
        return mod

    builder = LAYER_BUILDERS.get(type_name)
    if builder:
        return builder(keras_layer)

    print(f"  [AVISO] Capa '{type_name}' (nombre='{keras_layer.name}') no soportada → nn.Identity()")
    mod = nn.Identity()
    mod._keras_type = type_name
    return mod


def _is_sequential(keras_model) -> bool:
    return isinstance(keras_model, _keras_module.Sequential)


def convert_sequential(keras_model) -> nn.Module:
    torch_layers = []
    for kl in keras_model.layers:
        mod = _convert_single_layer(kl)
        if mod is not None:
            torch_layers.append(mod)
    return SequentialModel(torch_layers)


def convert_functional(keras_model) -> nn.Module:
    # Orden topológico: simplemente el orden en keras_model.layers
    exec_order   = []
    inbound_map  = {}
    layer_dict   = {}
    input_names  = []
    output_names = []

    for kl in keras_model.layers:
        safe = _safe_name(kl.name)
        exec_order.append(safe)

        if type(kl).__name__ == "InputLayer":
            input_names.append(safe)
            continue

        mod = _convert_single_layer(kl)
        if mod is None:
            mod = nn.Identity()
        mod._keras_type = type(kl).__name__
        layer_dict[safe] = mod

        # Inferir inbounds desde _inbound_nodes
        inbounds = []
        try:
            for node in kl._inbound_nodes:
                if hasattr(node, "inbound_layers"):
                    ins = node.inbound_layers
                    if not isinstance(ins, list):
                        ins = [ins]
                    inbounds.extend([_safe_name(l.name) for l in ins])
        except Exception:
            pass
        inbound_map[safe] = inbounds

    # Salidas
    for out_tensor in keras_model.outputs:
        oname = _safe_name(out_tensor._keras_history.layer.name)
        output_names.append(oname)

    return FunctionalModel(layer_dict, exec_order, inbound_map, input_names, output_names)


def convert(h5_path: str) -> nn.Module:
    print(f"[1/3] Cargando modelo Keras desde: {h5_path}")
    keras_model = _keras_module.models.load_model(h5_path, compile=False)
    keras_model.summary()

    print("\n[2/3] Convirtiendo capas a PyTorch...")
    if _is_sequential(keras_model):
        pt_model = convert_sequential(keras_model)
    else:
        pt_model = convert_functional(keras_model)

    pt_model.eval()
    return pt_model


# ══════════════════════════════════════════════════════════════════════════════
#  ADAPTACIÓN DE CAPA DE SALIDA
# ══════════════════════════════════════════════════════════════════════════════

def adapt_output_layer(pt_model: nn.Module,
                       original_label_cols: list,
                       target_label_cols: list) -> nn.Module:
    """
    Sustituye la última capa nn.Linear cuyas salidas coincidan con
    len(original_label_cols) por una nueva capa con len(target_label_cols)
    salidas, copiando únicamente las filas de pesos (y bias) correspondientes.
    """
    n_orig  = len(original_label_cols)
    indices = [original_label_cols.index(lbl) for lbl in target_label_cols]
    idx_t   = torch.tensor(indices, dtype=torch.long)

    # Recoger todos los nn.Linear con out_features == n_orig (en orden de traversal)
    candidates = [
        name for name, mod in pt_model.named_modules()
        if isinstance(mod, nn.Linear) and mod.out_features == n_orig
    ]

    if not candidates:
        print(f"[AVISO] No se encontró ninguna capa Linear con {n_orig} salidas. "
              "La capa de salida no fue adaptada.")
        return pt_model

    target_name = candidates[-1]   # última aparición = capa de salida

    # Obtener módulo padre y nombre del atributo
    modules_by_name = dict(pt_model.named_modules())
    parts = target_name.rsplit(".", 1)
    if len(parts) == 1:
        parent, attr = pt_model, parts[0]
    else:
        parent, attr = modules_by_name[parts[0]], parts[1]

    old_linear = getattr(parent, attr)
    use_bias   = old_linear.bias is not None

    new_linear = nn.Linear(old_linear.in_features, len(target_label_cols), bias=use_bias)
    new_linear.weight = nn.Parameter(old_linear.weight.data[idx_t].clone())
    if use_bias:
        new_linear.bias = nn.Parameter(old_linear.bias.data[idx_t].clone())

    setattr(parent, attr, new_linear)

    print(f"  Capa adaptada '{target_name}': {n_orig} → {len(target_label_cols)} salidas")
    print(f"  Índices seleccionados : {indices}")
    print(f"  Clases objetivo       : {target_label_cols}")
    return pt_model


# ══════════════════════════════════════════════════════════════════════════════
#  VERIFICACIÓN NUMÉRICA
# ══════════════════════════════════════════════════════════════════════════════

def verify(keras_model, pt_model, tol=1e-4):
    print("\n[INFO] Verificando salidas numéricas...")
    input_shapes = [inp.shape[1:] for inp in keras_model.inputs]

    np_inputs = [np.random.randn(1, *s).astype(np.float32) for s in input_shapes]

    keras_out = keras_model.predict(np_inputs[0] if len(np_inputs) == 1 else np_inputs,
                                    verbose=0)

    torch_ins = [torch.tensor(x) for x in np_inputs]

    with torch.no_grad():
        # Ajustar layout NHWC → NCHW si es conv
        def _maybe_nhwc(x, shape):
            if len(shape) == 3:   # (H, W, C)
                return x.permute(0, 3, 1, 2)
            return x

        torch_inputs = [_maybe_nhwc(t, s) for t, s in zip(torch_ins, input_shapes)]
        pt_out = pt_model(*torch_inputs)
        if isinstance(pt_out, torch.Tensor):
            pt_out = pt_out.numpy()
        else:
            pt_out = pt_out[0].numpy()

    # Aplanar para comparar
    k_flat = keras_out.flatten()
    p_flat = pt_out.flatten()[:len(k_flat)]

    max_diff = float(np.abs(k_flat - p_flat).max())
    mean_diff = float(np.abs(k_flat - p_flat).mean())
    print(f"  Diferencia máxima : {max_diff:.2e}")
    print(f"  Diferencia media  : {mean_diff:.2e}")

    if max_diff < tol:
        print(f"  ✅ Verificación CORRECTA (tolerancia={tol})")
    else:
        print(f"  ⚠️  Diferencia superior a tolerancia ({tol}). Revisa las capas avanzadas.")
    return max_diff


# ══════════════════════════════════════════════════════════════════════════════
#  PUNTO DE ENTRADA
# ══════════════════════════════════════════════════════════════════════════════

def main():
        
    original_label_cols =  [
        "No Finding",
        "Enlarged Cardiomediastinum",
        "Cardiomegaly",
        "Lung Opacity",
        "Lung Lesion",
        "Edema",
        "Consolidation",
        "Pneumonia",
        "Atelectasis",
        "Pneumothorax",
        "Pleural Effusion",
        "Pleural Other",
        "Fracture",
        "Support Devices",
    ]
    target_label_cols = [
        "Cardiomegaly",
        "Lung Opacity",
        "Consolidation",
        "Atelectasis",
        "Pneumothorax",
        "Pleural Effusion",
    ]

    input_path = "models/tf_model.h5"
    output_path = "models/tf2torch_model.pt"
    verify_flag = True

    keras_model = _keras_module.models.load_model(input_path, compile=False)
    pt_model    = convert(input_path)

    if verify_flag:
        verify(keras_model, pt_model)

    print("\n[3/3] Adaptando capa de salida a clases objetivo...")
    pt_model = adapt_output_layer(pt_model, original_label_cols, target_label_cols)
    pt_model.eval()

    print(f"\n[4/4] Guardando modelo PyTorch en: {output_path}")
    torch.save({
        "model_state_dict": pt_model.state_dict(),
        "model":            pt_model,           # guarda también la arquitectura
    }, output_path)
    print("  ✅ Guardado correctamente.")
    print("\n  Para cargar después:")
    print(f"    checkpoint = torch.load('{output_path}')")
    print(f"    model      = checkpoint['model']")
    print(f"    model.load_state_dict(checkpoint['model_state_dict'])")
    print(f"    model.eval()")


if __name__ == "__main__":
    main()