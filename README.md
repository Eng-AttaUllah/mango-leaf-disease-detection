# Mango Leaf Disease Detection using Transfer Learning

Image classification of mango leaf diseases with pre-trained backbones from
[`timm`](https://github.com/huggingface/pytorch-image-models), plus a Gradio web app.

**Course:** HCCDA-AI — Transfer Learning task

---

## Dataset

[MangoLeafBD](https://www.kaggle.com/datasets/aryashah2k/mango-leaf-disease-dataset) — 4,000 images,
8 classes, 500 images per class:

`Anthracnose`, `Bacterial Canker`, `Cutting Weevil`, `Die Back`, `Gall Midge`,
`Healthy`, `Powdery Mildew`, `Sooty Mould`.

Split: stratified **70 / 15 / 15** (train / val / test), fixed seed, saved to `results/splits.csv`.

---

## Models compared

| Type | Model | timm backbone |
|---|---|---|
| Classic CNN | ResNet-50 | `resnet50.a1_in1k` |
| Modern CNN | EfficientNetV2-S | `tf_efficientnetv2_s.in21k_ft_in1k` |
| ConvNeXt | ConvNeXt V2-Tiny | `convnextv2_tiny.fcmae_ft_in22k_in1k` |
| Vision Transformer | ViT-B/16 | `vit_base_patch16_224.augreg_in21k_ft_in1k` |
| Self-supervised ViT | DINOv2 ViT-S/14 | `vit_small_patch14_dinov2.lvd142m` (224 px) |
| Lightweight CNN | MobileNetV4 Conv-Medium | `mobilenetv4_conv_medium.e500_r224_in1k` |
| Baseline | Small CNN from scratch | — |

Each model uses its own input size and preprocessing via `timm.data.resolve_data_config`
(DINOv2 is run at 224 px for a fair inference-speed comparison).

---

## Repository structure

```
mango_leaf_disease_detection/
├── README.md
├── requirements.txt
├── app.py                          # Gradio app (top-3 predictions)
├── notebooks/
│   └── mango_leaf_disease_detection.ipynb
├── models/                         # best_model.pth + config.json + class_names.json
├── results/                        # comparison_table.csv, plots, splits.csv
└── assets/                         # sample images / screenshots
```

---

## How to train (Google Colab)

1. Open `notebooks/mango_leaf_disease_detection.ipynb` in Google Colab.
2. `Runtime → Change runtime type → GPU (T4)`.
3. Provide the dataset (Drive mount, zip upload, or manual path — see the notebook).
4. Run all cells. The notebook:
   - explores the data and builds the stratified split,
   - trains the scratch CNN baseline,
   - trains 6 frozen-backbone feature extractors,
   - fine-tunes the best two (last block, `lr=1e-5`),
   - evaluates once on the test set and saves a comparison table + plots,
   - answers the unfreeze study and exports `mango_artifacts.zip`.
5. Download `mango_artifacts.zip` and copy `best_model.pth` + `config.json` into `models/`,
   and the CSV/PNG files into `results/`.

---

## Results

Trained on a Colab T4 GPU. Full table: `results/comparison_table.csv`.
Sorted by validation macro-F1; metrics are percentages.

| Model | Strategy | Val Acc | Val F1 | Test Acc | Test F1 | Train time (s) | Inference (ms/img) |
|---|---|---|---|---|---|---|---|
| **ViT-B/16** | Feature extraction (frozen) | **100.00** | **100.00** | **100.00** | **100.00** | 121.2 | 11.97 |
| ConvNeXtV2-Tiny | Feature extraction (frozen) | 99.83 | 99.83 | 99.83 | 99.83 | 99.3 | 5.31 |
| ViT-B/16 (fine-tuned, last block) | Fine-tuned (last block) | 99.50 | 99.50 | 99.50 | 99.50 | 89.3 | 13.18 |
| EfficientNetV2-S | Feature extraction (frozen) | 99.33 | 99.33 | 99.50 | 99.50 | 142.0 | 6.76 |
| ConvNeXtV2-Tiny (fine-tuned, last block) | Fine-tuned (last block) | 98.67 | 98.66 | 98.67 | 98.66 | 72.0 | 5.53 |
| MobileNetV4 Conv-Medium | Feature extraction (frozen) | 96.83 | 96.84 | 97.50 | 97.50 | 81.9 | 1.15 |
| Scratch CNN (baseline) | Scratch baseline | 96.00 | 95.99 | 97.50 | 97.50 | 67.7 | 0.89 |
| ResNet-50 | Feature extraction (frozen) | 95.00 | 94.88 | 94.33 | 94.14 | 84.8 | 3.33 |

> **DINOv2 ViT-S/14:** skipped for this run (it needs `dynamic_img_size=True` when using a
> non-native 224 px input). Add it later by enabling that flag in the notebook.

Best model: training curves → `results/training_curves.png`, confusion matrix →
`results/confusion_matrix.png`.

### Answers

**Which model and strategy worked best?**
**ViT-B/16 with a frozen backbone (feature extraction)** — 100% validation and test accuracy and
macro-F1, trained in ~121 s. Fine-tuning it scored slightly lower (99.5%), so the frozen-backbone
strategy was best on this dataset.

**How much did transfer learning improve over the baseline?**
The scratch CNN reached 97.5% test accuracy / 0.975 macro-F1; the best transfer-learning model
reached 100% / 1.000 — a **+2.5 percentage-point** accuracy gain (+0.025 macro-F1). The baseline is
already high, which suggests the dataset is easy and that near-duplicate leaves inflate the scores
(see the evaluation note below).

**Q1 — unfreezing none vs last block vs all layers (on ViT-B/16):**

| Unfreeze | Val F1 | Test Acc | Test F1 | Train time (s) |
|---|---|---|---|---|
| none (frozen) | 100.00 | 99.83 | 99.83 | 81.3 |
| last block | 99.33 | 98.67 | 98.67 | 82.0 |
| all layers | 100.00 | 99.83 | 99.83 | 138.8 |

Freezing the backbone (**none**) matched unfreezing **all** layers (both 99.83% test) but trained in
~81 s vs ~139 s, so it is the best accuracy/time trade-off. Unfreezing only the **last block** was
slightly worse, and unfreezing everything gave no accuracy benefit here.

**Q2 — which model would you deploy on a phone?**
**MobileNetV4 Conv-Medium** — 97.5% test accuracy at **1.15 ms/image**, about 10× faster than
ViT-B/16 (11.97 ms/image, 343 MB weights) for ~2.5 points less accuracy. It is the best
accuracy-vs-speed choice for on-device use; ViT-B/16 is too heavy/slow for a phone.

---

## Run the app locally

```bash
cd mango_leaf_disease_detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open the local Gradio URL and upload a mango leaf image.

---

## Deploy to Hugging Face Spaces

1. Create a new **Gradio** Space.
2. Push `app.py`, `requirements.txt`, and the `models/` folder (`best_model.pth` + `config.json`).
3. Add the Space metadata to the Space's `README.md`:

```yaml
---
title: Mango Leaf Disease Detection
emoji: 🥭
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---
```

---

## Note on evaluation

MangoLeafBD contains roughly 1,800 distinct leaves, so visually similar images can land in
both train and test. Test accuracy may therefore be optimistic. The split is fixed and the
test set is used only once to keep the comparison fair.

---

## Tech stack

PyTorch · timm · torchvision · scikit-learn · Gradio · Hugging Face Spaces
