import torch
from torch import nn


class SequentialModel(nn.Module):
    """Wrapper para modelos Keras Sequential."""

    def __init__(self, layers: list):
        super().__init__()
        self.layers_list = nn.ModuleList(layers)
        self._flatten_positions = []  # índices donde hay un Flatten

    def forward(self, x):
        for i, layer in enumerate(self.layers_list):
            if isinstance(layer, nn.AdaptiveAvgPool2d) or isinstance(layer, nn.AdaptiveMaxPool2d):
                x = layer(x)
                x = x.view(x.size(0), -1)
            else:
                x = layer(x)
        return x


class FunctionalModel(nn.Module):
    """
    Wrapper para modelos Keras Functional (API funcional).
    Ejecuta las capas en orden topológico.
    """

    def __init__(self, layer_dict: dict, exec_order: list, inbound_map: dict,
                 input_names: list, output_names: list):
        super().__init__()
        self.layer_dict   = nn.ModuleDict(layer_dict)
        self.exec_order   = exec_order
        self.inbound_map  = inbound_map   # layer_name → [inbound_layer_names]
        self.input_names  = input_names
        self.output_names = output_names

    def forward(self, *inputs):
        tensors = {}
        for name, x in zip(self.input_names, inputs):
            tensors[name] = x

        for lname in self.exec_order:
            if lname in self.input_names:
                continue
            inbounds = self.inbound_map.get(lname, [])
            args = [tensors[n] for n in inbounds]

            layer = self.layer_dict[lname]
            meta  = getattr(layer, "_keras_type", "")

            if meta in ("Concatenate",):
                keras_axis = getattr(layer, "_concat_axis", -1)
                ndim = args[0].dim()
                # Keras usa NHWC: axis -1 o 3 = canales → en PyTorch NCHW = dim 1
                # Keras axis 1 en tensores 2D (batch, features) → dim 1 (igual)
                if ndim == 4:
                    # Siempre concatenar en canales (dim=1) para tensores imagen
                    torch_axis = 1
                else:
                    torch_axis = keras_axis
                x = torch.cat(args, dim=torch_axis)
            elif meta in ("Add",):
                x = sum(args)
            elif meta == "GlobalAveragePooling2D" or meta == "GlobalMaxPooling2D":
                raw = layer(args[0])
                x   = raw.view(raw.size(0), -1)
            elif meta == "Flatten":
                x = args[0].view(args[0].size(0), -1)
            elif meta == "Reshape":
                target = getattr(layer, "_target_shape", None)
                x = args[0].reshape(args[0].size(0), *target)
            else:
                x = layer(args[0]) if len(args) == 1 else layer(*args)

            tensors[lname] = x

        outputs = [tensors[n] for n in self.output_names]
        return outputs[0] if len(outputs) == 1 else outputs


# ------------------------------------------------------------------ #
#  Mask-group constants (shared across the whole pipeline)            #
# ------------------------------------------------------------------ #
MASK_GROUPS    = ["Cardiomegaly", "Pleural Effusion", "Lung"]
MASK_GROUP_IDX = {g: i for i, g in enumerate(MASK_GROUPS)}

PATHOLOGY_TO_MASK_GROUP = {
    "Cardiomegaly":     "Cardiomegaly",
    "Lung Opacity":     "Lung",
    "Consolidation":    "Lung",
    "Atelectasis":      "Lung",
    "Pneumothorax":     "Lung",
    "Pleural Effusion": "Pleural Effusion",
}