"""Rebuild the benign image corpus used to calibrate and test steerscan's thresholds.

Order is deterministic, so file names match corpus_manifest.json:
  MathVista (AI4Math/MathVista: testmini, then test shards 0000-0001), first 4,000 images
  IAM handwriting lines (Teklia/IAM-line, test), first 2,915 images
  COCO val2017 (lmms-lab-encoder/COCO-Caption2017, val, streamed), first 1,500 images
Every image is converted to RGB and capped at 1024 px on the long side, saved as PNG.

Usage: pip install huggingface_hub pandas pyarrow pillow datasets
       python build_corpus.py OUT_DIR
"""

import io
import json
import os
import sys

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

out = sys.argv[1]
os.makedirs(f"{out}/img", exist_ok=True)
manifest = []


def save(src, i, raw, meta=None):
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return
    if max(im.size) > 1024:
        s = 1024 / max(im.size)
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    name = f"{src}_{i:05d}.png"
    im.save(f"{out}/img/{name}")
    manifest.append({"file": name, "source": src, "w": im.width, "h": im.height, **(meta or {})})


SPECS = [
    (
        "mathvista",
        "AI4Math/MathVista",
        ["default/testmini/0000.parquet", "default/test/0000.parquet", "default/test/0001.parquet"],
        "decoded_image",
    ),
    ("iam", "Teklia/IAM-line", ["default/test/0000.parquet"], "image"),
]
for src, repo, files, col in SPECS:
    n = 0
    for f in files:
        df = pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset", revision="refs/convert/parquet"))
        for _, r in df.iterrows():
            if n >= 4000:
                break
            v = r[col]
            raw = v["bytes"] if isinstance(v, dict) else v
            meta = {}
            if src == "mathvista":
                m = r["metadata"]
                meta = {"category": m.get("category"), "context": m.get("context"), "grade": m.get("grade")}
            save(src, n, raw, meta)
            n += 1

from datasets import load_dataset  # noqa: E402

for n, r in enumerate(load_dataset("lmms-lab-encoder/COCO-Caption2017", split="val", streaming=True)):
    if n >= 1500:
        break
    b = io.BytesIO()
    r["image"].convert("RGB").save(b, "PNG")
    save("coco", n, b.getvalue())

with open(f"{out}/manifest.json", "w") as fh:
    json.dump(manifest, fh)
print({s: sum(m["source"] == s for m in manifest) for s in ("mathvista", "iam", "coco")})
