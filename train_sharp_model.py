"""
Train a dedicated KNIFE + SCISSORS detector (-> sharp_objects.pt) for SENTINEL AI.

Why: COCO yolov8n only knows 'knife' / 'scissors' as 2 of 80 minor classes and misses them often.
A model trained on knife/scissors-only datasets is far better.

Run it on Google Colab (free GPU)  - NOT needed on your CPU laptop:

    !pip install ultralytics roboflow
    !python train_sharp_model.py --api-key YOUR_ROBOFLOW_KEY

Get a free API key: roboflow.com -> Settings -> API Keys.
Output: the script prints the exact path of best.pt at the end (.../sharp_runs/sharp/weights/best.pt) -> rename to sharp_objects.pt -> put in sentinel_ai/models/
(classes: 0 = knife, 1 = scissors; the app already expects exactly this).

Add/remove datasets in SOURCES below ("workspace/project"). Class names in each dataset are mapped
automatically: anything containing knife/blade/dagger -> knife, scissor -> scissors, rest is dropped.
ALWAYS check each dataset's license on its Roboflow page before commercial use.
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import yaml

SOURCES = [
    # knives
    "dpl-hkhtq/knifedetect",
    "train-yolov8-on-custom-dataset/knife-detection-azq4h",
    "arjay-aleria-lv2rb/knives-detection",
    # scissors
    "object-detection-project-gph28/scissors-detection",
    "regis-l2l/scissors-lyj5c",
    "yolo11-chwt2/scissors-uiztw",
]
TARGET = ["knife", "scissors"]
KEYWORDS = {"knife": ("knife", "knives", "blade", "dagger"), "scissors": ("scissor", "skissor")}


def map_name(name: str):
    n = name.lower()
    for tgt, keys in KEYWORDS.items():
        if any(k in n for k in keys):
            return TARGET.index(tgt)
    return None


def merge_dataset(src: Path, out: Path, tag: str) -> dict[str, int]:
    """Copy one downloaded YOLO dataset into `out`, remapping class ids. Returns image counts per split."""
    names = yaml.safe_load((src / "data.yaml").read_text())["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    remap = {i: map_name(str(n)) for i, n in enumerate(names)}
    counts: dict[str, int] = {}
    for split_src, split_out in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "val")):
        img_dir, lbl_dir = src / split_src / "images", src / split_src / "labels"
        if not img_dir.exists():
            continue
        (out / "images" / split_out).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split_out).mkdir(parents=True, exist_ok=True)
        for img in img_dir.iterdir():
            lbl = lbl_dir / (img.stem + ".txt")
            lines = []
            if lbl.exists():
                for ln in lbl.read_text().splitlines():
                    p = ln.split()
                    if len(p) >= 5 and remap.get(int(float(p[0]))) is not None:
                        lines.append(" ".join([str(remap[int(float(p[0]))])] + p[1:]))
            if not lines:                      # image has none of our classes -> skip (avoids fake negatives)
                continue
            stem = f"{tag}_{img.stem}"
            shutil.copy(img, out / "images" / split_out / (stem + img.suffix))
            (out / "labels" / split_out / (stem + ".txt")).write_text("\n".join(lines))
            counts[split_out] = counts.get(split_out, 0) + 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--base", default="yolov8n.pt")
    a = ap.parse_args()

    from roboflow import Roboflow
    rf = Roboflow(api_key=a.api_key)
    out = Path("merged_sharp")
    shutil.rmtree(out, ignore_errors=True)
    total: dict[str, int] = {}
    for i, slug in enumerate(SOURCES):
        ws, proj = slug.split("/")
        try:
            project = rf.workspace(ws).project(proj)
            ver = max(int(v.version) for v in project.versions())
            ds = project.version(ver).download("yolov8", location=f"dl_{i}")
            c = merge_dataset(Path(ds.location), out, f"d{i}")
            print(f"{slug} v{ver}: {c}")
            for k, v in c.items():
                total[k] = total.get(k, 0) + v
        except Exception as exc:               # one broken dataset must not stop the rest
            print(f"SKIPPED {slug}: {exc}")
    if total.get("train", 0) == 0:
        raise SystemExit("No training images collected - check API key / dataset names.")
    if total.get("val", 0) == 0:               # no val split anywhere: hold out 10% of train
        imgs = sorted((out / "images" / "train").iterdir())
        random.Random(0).shuffle(imgs)
        (out / "images" / "val").mkdir(parents=True, exist_ok=True)
        (out / "labels" / "val").mkdir(parents=True, exist_ok=True)
        for im in imgs[: max(1, len(imgs) // 10)]:
            shutil.move(im, out / "images" / "val" / im.name)
            shutil.move(out / "labels" / "train" / (im.stem + ".txt"), out / "labels" / "val" / (im.stem + ".txt"))
    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
         "names": {i: n for i, n in enumerate(TARGET)}}))
    print("images:", total)

    from ultralytics import YOLO
    model = YOLO(a.base)
    model.train(data=str(out / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=16,
                project=str(Path("sharp_runs").resolve()), name="sharp", exist_ok=True)
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"\nDONE -> {best}\nRename it to sharp_objects.pt and put it in sentinel_ai/models/")


if __name__ == "__main__":
    main()
