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

# Mango Leaf Disease Detection

Upload a mango leaf image to get the **top-3 predicted diseases** with confidence.

- **Model:** ViT-B/16, frozen backbone + trained classification head
- **Classes:** Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge,
  Healthy, Powdery Mildew, Sooty Mould
- **Framework:** PyTorch + timm + Gradio

This Space expects `app.py`, `requirements.txt`, and a `models/` folder containing
`best_model.pth` and `config.json`.
