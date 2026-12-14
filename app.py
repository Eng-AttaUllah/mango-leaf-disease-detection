"""Gradio app for Mango Leaf Disease Detection.

Loads ``models/best_model.pth`` and ``models/config.json`` exported from the
training notebook and returns the top-3 predicted diseases for an uploaded leaf.
"""
import json
from pathlib import Path

import torch
import timm
from PIL import Image  # noqa: F401  (kept for type clarity / examples)
from torchvision import transforms
import gradio as gr

BASE = Path(__file__).resolve().parent
MODELS_DIR = BASE / "models"

with open(MODELS_DIR / "config.json") as f:
    CFG = json.load(f)

CLASS_NAMES = CFG["class_names"]
TIMM_NAME = CFG.get("timm_name")
INPUT_SIZE = CFG["input_size"]  # [3, H, W]
MEAN = CFG["mean"]
STD = CFG["std"]

if TIMM_NAME is None:
    raise RuntimeError(
        "The exported best model is a scratch CNN, but this app expects a timm "
        "backbone. Retrain/export a timm model, or add a custom loader for ScratchCNN."
    )

eval_tf = transforms.Compose(
    [
        transforms.Resize((INPUT_SIZE[1], INPUT_SIZE[2])),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = timm.create_model(TIMM_NAME, pretrained=False, num_classes=len(CLASS_NAMES))
state = torch.load(MODELS_DIR / "best_model.pth", map_location="cpu")
model.load_state_dict(state)
model.to(device).eval()


@torch.no_grad()
def predict(image):
    if image is None:
        return {}
    x = eval_tf(image.convert("RGB")).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0]
    k = min(3, len(CLASS_NAMES))
    top = torch.topk(probs, k=k)
    return {CLASS_NAMES[i]: float(p) for p, i in zip(top.values, top.indices)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a mango leaf"),
    outputs=gr.Label(num_top_classes=3, label="Top-3 predictions"),
    title="Mango Leaf Disease Detection",
    description="Upload a mango leaf image to get the top-3 predicted diseases with confidence.",
)

if __name__ == "__main__":
    demo.launch()
