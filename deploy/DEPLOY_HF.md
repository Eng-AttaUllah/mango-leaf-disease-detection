# Deploying the app to Hugging Face Spaces

The app is a **Gradio** app. A Space needs these files at its root:

```
app.py
requirements.txt
models/
├── best_model.pth
└── config.json
README.md          # must start with the YAML front-matter
```

`app.py` and `models/` already live in the project root. Use the files in this
`deploy/` folder for `requirements.txt` and `README.md`.

## Option A — Web UI (easiest)

1. Go to <https://huggingface.co/new-space>.
2. Name it e.g. `mango-leaf-disease-detection`, choose **SDK: Gradio**, **Free** hardware, create.
3. In the Space, open **Files → Add file → Upload files** and upload:
   - `app.py`
   - `requirements.txt` (the one from this `deploy/` folder)
   - `models/best_model.pth`
   - `models/config.json`
4. Replace the Space's `README.md` with `deploy/README.md` (it has the required YAML header).
5. Commit. The Space will build automatically; the app appears when it finishes.

## Option B — Git

```bash
# from the project root
git clone https://huggingface.co/spaces/<username>/mango-leaf-disease-detection hf-space
cd hf-space
cp ../app.py .
cp ../deploy/requirements.txt .
cp ../deploy/README.md README.md
mkdir -p models
cp ../models/best_model.pth ../models/config.json models/
git add .
git commit -m "Mango leaf disease detection app"
git push
```

If prompted for a password, use a **Hugging Face access token** with *write* permission
(Settings → Access Tokens).

## Notes

- `best_model.pth` is ~328 MB. Hugging Face Spaces stores it with LFS automatically; plain
  GitHub rejects files over 100 MB (that is why `.gitignore` excludes it there).
- CPU inference is used on the free Space tier. ViT-B/16 takes a few hundred ms per image,
  which is fine for a demo.
- After it builds, test it with a few leaf photos and paste the Space URL into the main README.
