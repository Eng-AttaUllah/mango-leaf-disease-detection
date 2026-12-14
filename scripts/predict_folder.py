"""Run the trained model over a folder of images (for the out-of-dataset test).

Usage:
    python scripts/predict_folder.py --images /path/to/photos --out results/out_of_dataset_predictions.csv

Prints the top-3 predictions per image and writes a CSV.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import timm
from PIL import Image
from torchvision import transforms

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model(models_dir: Path):
    cfg = json.loads((models_dir / "config.json").read_text())
    class_names = cfg["class_names"]
    timm_name = cfg["timm_name"]
    if timm_name is None:
        raise SystemExit("config.json has no timm_name (scratch model is not supported here).")
    input_size = cfg["input_size"]
    eval_tf = transforms.Compose([
        transforms.Resize((input_size[1], input_size[2])),
        transforms.ToTensor(),
        transforms.Normalize(cfg["mean"], cfg["std"]),
    ])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(timm_name, pretrained=False, num_classes=len(class_names))
    model.load_state_dict(torch.load(models_dir / "best_model.pth", map_location="cpu"))
    model.to(device).eval()
    return model, eval_tf, class_names, device


@torch.no_grad()
def predict(model, eval_tf, class_names, device, image_path: Path):
    img = Image.open(image_path).convert("RGB")
    x = eval_tf(img).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0]
    k = min(3, len(class_names))
    top = torch.topk(probs, k=k)
    return [(class_names[i], float(p)) for p, i in zip(top.values, top.indices)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with test images")
    ap.add_argument("--models", default="models", help="folder with best_model.pth + config.json")
    ap.add_argument("--out", default="results/out_of_dataset_predictions.csv")
    args = ap.parse_args()

    model, eval_tf, class_names, device = load_model(Path(args.models))
    files = [p for p in sorted(Path(args.images).rglob("*")) if p.suffix.lower() in IMG_EXTS]
    if not files:
        raise SystemExit(f"No images found in {args.images}")

    rows = []
    for p in files:
        top3 = predict(model, eval_tf, class_names, device, p)
        row = {"image": p.name}
        for rank, (name, prob) in enumerate(top3, 1):
            row[f"top{rank}"] = name
            row[f"top{rank}_conf"] = round(prob, 4)
        rows.append(row)
        print(f"{p.name:40s} -> " + ", ".join(f"{n} ({c:.3f})" for n, c in top3))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {len(rows)} predictions -> {out}")


if __name__ == "__main__":
    main()
