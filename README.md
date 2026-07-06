# CXR Multi-label Classification con ERSM

Clasificación multi-etiqueta de radiografías de tórax (CXR) sobre CheXpert y
VinDr-CXR, guiada por un prior anatómico —**ERSM** (*Explainability-guided
Region Selection Method*)— que restringe tanto la evaluación de explicabilidad
(Grad-CAM) como el propio entrenamiento (mediante *anatomical gradient
masking*, AGM) a la región de la imagen relevante para cada patología.

Patologías objetivo: `Cardiomegaly`, `Lung Opacity`, `Consolidation`,
`Atelectasis`, `Pneumothorax`, `Pleural Effusion`.

## Instalación

```bash
pip install -r requirements.txt
```

Los scripts de entrenamiento con ViT requieren además `timm` (ya listado en
`requirements.txt` si se usan `train_vit*.py`).

## Estructura de los scripts (raíz)

### Métodos generales

| Script | Contenido |
|---|---|
| [ersm.py](ersm.py) | Implementación de ERSM: `segment_lungs` (segmentación pulmonar por Multi-Otsu + morfología), `get_anatomical_mask` (máscara [0,1] específica por patología: tercio inferior del pulmón para derrame pleural, silueta cardiaca para cardiomegalia, unión pulmonar completa para el resto) y `apply_ersm` como punto de entrada. `intersect_cam_with_mask` combina un heatmap Grad-CAM con la máscara anatómica para producir el CAM refinado usado en evaluación. |
| [gradcam.py](gradcam.py) | Utilidades Grad-CAM: clase `GradCAM` para inferencia sobre una sola imagen, `batch_grad_cam` para calcular Grad-CAM de todo un batch en un único `autograd.grad` (usado durante entrenamiento con AGM, sin pase forward extra), `get_target_layer` (resuelve la capa objetivo según arquitectura) y `load_cxr_model` (carga checkpoints de `train_cnn.py`, de sus variantes AGM o de modelos convertidos desde Keras). |
| [utils.py](utils.py) | Wrappers `SequentialModel` / `FunctionalModel` para reconstruir arquitecturas Keras en PyTorch (usados por `keras_to_pytorch.py`), y las constantes compartidas `MASK_GROUPS` / `PATHOLOGY_TO_MASK_GROUP` que mapean cada patología a uno de los 3 grupos de máscara ERSM (`Cardiomegaly`, `Pleural Effusion`, `Lung`). |

### Generación de datasets (máscaras ERSM y splits)

| Script | Contenido |
|---|---|
| [split_vindr.py](split_vindr.py) | Divide `train.csv` de VinDr-CXR en `train_split.csv` / `val_split.csv` a nivel de imagen, usando estratificación iterativa multi-etiqueta (Sechidis et al. 2011) para preservar la proporción de cada patología en ambos splits. |
| [roi_dataset_chexpert_all.py](roi_dataset_chexpert_all.py) | Precalcula, para todas las imágenes frontales de CheXpert, una máscara ERSM por grupo (3 por imagen: `Cardiomegaly`, `Pleural Effusion`, `Lung`) y genera un CSV con las rutas a las máscaras `.npy` más estadísticas de cobertura/std, sin aplicar ningún filtro de calidad. |
| [roi_dataset_vindr.py](roi_dataset_vindr.py) | Equivalente a lo anterior pero para VinDr-CXR: agrega las anotaciones por radiólogo a nivel de imagen (regla `n_rads`), calcula las 3 máscaras ERSM por imagen y escribe el CSV listo para `finetune_vindr_agm.py`. |

### Entrenamiento

| Script | Contenido |
|---|---|
| [train_cnn.py](train_cnn.py) | Pipeline baseline: CNN (DenseNet-121/169 o ResNet-50/152) preentrenada en ImageNet y afinada sobre CheXpert. Entrada 320×320, selección de modelo por ROC-AUC macro en validación, con evaluación opcional sobre un subconjunto independiente (p. ej. VinDr-CXR). |
| [train_cnn_agm.py](train_cnn_agm.py) | Variante con **anatomical gradient masking**: en vez de un único `loss.backward()`, hace un backward agrupado por cada uno de los 3 grupos ERSM, y en cada uno aplica un `register_hook` sobre la salida de cada bloque convolucional que atenúa el gradiente fuera de la región anatómica, a múltiples escalas espaciales (no solo en la capa objetivo de Grad-CAM). Consume el CSV generado por `roi_dataset_chexpert_all.py`. |
| [train_vit.py](train_vit.py) | Baseline equivalente a `train_cnn.py` pero con backbone ViT (DeiT-Tiny/16 por defecto, con DeiT-Small y ViT-Small también disponibles vía `timm`). Entrada 224×224. **Work in progress.** |
| [train_vit_agm.py](train_vit_agm.py) | Variante AGM de `train_vit.py`. Al no existir jerarquía multi-escala en un ViT, el enmascarado de gradiente se aplica en un único punto: la salida del último bloque transformer, remuestreando cada máscara ERSM a la resolución del grid de patches. **Work in progress.** |
| [finetune_vindr.py](finetune_vindr.py) | Adaptación de dominio: parte de un modelo baseline entrenado en CheXpert y lo afina con LR muy bajo sobre VinDr-CXR (normalización de píxel específica de VinDr, BatchNorm congelado). |
| [finetune_vindr_agm.py](finetune_vindr_agm.py) | Igual que `finetune_vindr.py` pero partiendo de un modelo AGM y manteniendo el enmascarado de gradiente multi-escala durante el ajuste fino sobre VinDr-CXR. |

### Conversión de modelos previos (TensorFlow → PyTorch)

| Script | Contenido |
|---|---|
| [keras_to_pytorch.py](keras_to_pytorch.py) | Convierte un modelo Keras `.h5` (arquitectura previa del proyecto, entrenada con las 14 etiquetas originales de CheXpert) a un modelo PyTorch equivalente capa a capa (Conv2D, Depthwise/Transpose, BatchNorm, LayerNorm, LSTM/GRU, MultiHeadAttention, modelos Sequential y Functional, etc.), verifica numéricamente la conversión y adapta la capa de salida a las 6 patologías objetivo de este proyecto. El resultado es cargable por `gradcam.load_cxr_model(..., model_source="keras_converted")`. |

### Generación de resultados para el paper

| Script | Contenido |
|---|---|
| [generate_paper_outputs.py](generate_paper_outputs.py) | Genera todas las figuras y tablas de `borrador.tex` a partir de los modelos y datasets ya entrenados/generados: tablas de clasificación (ROC-AUC/PR-AUC en CheXpert Train/Val y VinDr-CXR), tablas de localización (RMA, RRA, IoU a distintos umbrales de confianza) y ablación, coste computacional, y figuras del pipeline ERSM, comparativas NRSM vs ERSM, ejemplos de máscaras y comparativa cualitativa de Grad-CAM (baseline vs baseline+ERSM vs modelo AGM). Cada generador es autocontenido; se invocan por nombre desde el diccionario `ALL` al final del fichero. |

## Flujo de trabajo típico

1. `split_vindr.py` — preparar los splits de VinDr-CXR.
2. `roi_dataset_chexpert_all.py` / `roi_dataset_vindr.py` — precalcular las máscaras ERSM.
3. `train_cnn.py` (baseline) y/o `train_cnn_agm.py` (con AGM) — entrenar sobre CheXpert. Las variantes `train_vit*.py` siguen el mismo esquema pero están en desarrollo.
4. `finetune_vindr.py` / `finetune_vindr_agm.py` — adaptar el modelo resultante a VinDr-CXR.
5. `generate_paper_outputs.py` — producir tablas y figuras finales.

`keras_to_pytorch.py` es independiente de este flujo: solo se usa una vez para migrar checkpoints heredados de una implementación previa en TensorFlow/Keras.
