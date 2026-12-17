import csv
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models.segmentation import lraspp_mobilenet_v3_large
from torchvision.transforms.functional import to_tensor, normalize

root = Path("data")
out = Path("results/public")


def save(name, labels, rows, source):
    assert len({r["id"] for r in rows})== len(rows)
    out.mkdir(parents=True,exist_ok=True)
    (out/f"{name}.json").write_text(json.dumps(dict(labels=labels, rows=rows, mask_source=source), indent=2))

def in9():
    base = root/"bg_challenge"
    rows,labels =[], []
    rng = random.Random(6109)
    for i, folder in enumerate(sorted((base/"fg_mask/val").iterdir())):
        assert int(folder.name[:2]) == i
        labels.append(folder.name[3:])
        variants = {}
        for name in ["mixed_same", "mixed_rand"]:
            paths = sorted((base/name/"val"/folder.name).glob("fg_*"))
            variants[name] = {}
            for p in paths:
                key = p.stem[3:].split("_bg_")[0]
                variants[name][key]= str(p)
            assert len(paths) ==len(variants[name])
        ids = sorted(set(variants["mixed_same"]) & set(variants["mixed_rand"]))
        for j,key in enumerate(rng.sample(ids,21)):
            mask = folder/(key +".npy")
            orig = base/"original/val"/folder.name/(key + ".JPEG")
            images = {"original": str(orig),"mixed_same": variants["mixed_same"][key],"mixed_rand": variants["mixed_rand"][key]}
            m = np.load(mask)
            assert m.any() and not m.all()
            for path in images.values():
                with Image.open(path) as img:
                    assert img.size == m.shape[::-1]
            split = "test"
            if j == 0:
                split = "cal"
            rows.append(dict(id=key, label=i, group=labels[i], images=images, mask=str(mask),
                             split=split))
    save("imagenet9",labels,rows,"released foreground masks")
    folder = root/"demo"
    folder.mkdir(exist_ok=True)
    for condition, path in rows[1]["images"].items():
        shutil.copyfile(path,folder/(condition + ".JPEG"))
    Image.fromarray(np.load(rows[1]["mask"]).astype("uint8")*255).save(folder/"mask.png")

def imb():
    rows=[]
    rng= random.Random(6109)
    with zipfile.ZipFile(root/"imb.zip") as z:
        for path in z.namelist():
            if path.endswith("/labels.csv"):
                prefix= path[:-10]
                break
        else:
            raise ValueError("archive is missing labels.csv")
        names = dict(csv.reader(z.read(prefix + "labels.csv").decode().splitlines()))
        files = []
        for path in z.namelist():
            if "/origin/" in path and path.endswith(".JPEG"):
                files.append(path[len(prefix + "origin/"):])
        classes = sorted({p.split("/")[0] for p in files})
        for i,cls in enumerate(classes):
            candidates =sorted(p for p in files if p.startswith(cls + "/"))
            for file in rng.sample(candidates, 5):
                key =Path(file).stem
                images = {}
                for name in ["origin", "Texture","color","Class-Name","BLiP-Caption", "masks"]:
                    path = root/"imb"/name/file
                    path.parent.mkdir(exist_ok=True,parents=True)
                    path.write_bytes(z.read(prefix + name + "/" + file))
                    if name != "masks":
                        images[name] = str(path)
                mask = root/"imb"/"masks"/file
                rows.append(dict(id=key, label=i, group=cls, mask=str(mask), images=images, split="test"))
    save("imagenetb", [names[c] for c in classes], rows, "ASOB supplied black foreground, resized to square")


def birds():
    model = lraspp_mobilenet_v3_large(weights_backbone=None,num_classes=21)
    model.load_state_dict(torch.load(root.parent/"models/bird.pth", map_location="cpu", weights_only=True))
    model.eval()
    rng = random.Random(6109)
    rows = []
    (root/"bird_masks").mkdir(exist_ok=True)
    with open(root/"wb/metadata.csv") as file:
        test = [r for r in csv.DictReader(file) if r["split"] == "2"]
    for y in ["0", "1"]:
        for place in ["0", "1"]:
            group = [r for r in test if r["y"] == y and r["place"] == place]
            for r in rng.sample(group, 100):
                path = root/"wb"/r["img_filename"]
                mask = root/"bird_masks"/(r["img_id"] + ".png")
                img = ImageOps.fit(Image.open(path).convert("RGB"), (512, 512), method=Image.Resampling.BICUBIC)
                x = normalize(to_tensor(img),[.485,.456,.406],[.229,.224,.225])
                with torch.inference_mode():
                    pred = model(x[None])["out"][0].argmax(0)
                Image.fromarray((pred.numpy() == 3).astype("uint8")*255).save(mask)
                rows.append(dict(id=r["img_id"], label=int(y), group=y + "-" + place, mask=str(mask),
                                 images={"test":str(path)},split="test"))
    save("waterbirds", ["landbird", "waterbird"], rows, "LRASPP MobileNetV3 COCO VOC bird argmax")


def read_mask(ds, path):
    if ds == "imagenet9":
        return np.load(path)
    with Image.open(path) as img:
        pixels = np.asarray(img.convert("L").resize((512, 512), Image.Resampling.NEAREST))
    if ds == "imagenetb":
        return pixels < 128
    return pixels >= 128


def check_masks():
    checks = []
    for ds in ["imagenet9", "imagenetb"]:
        data = json.loads((out/f"{ds}.json").read_text())
        for row in data["rows"]:
            paths = list(row["images"].values())[:2]
            imgs = []
            for path in paths:
                with Image.open(path) as img:
                    imgs.append(np.asarray(img.convert("RGB"),float))
            a,b = imgs
            mask = read_mask(ds,row["mask"])
            diff = np.abs(a-b).mean(2)
            assert mask.shape == diff.shape
            result = dict(dataset=ds,id=row["id"],coverage=float(mask.mean()))
            if mask.any() and not mask.all():
                result.update(fg=float(diff[mask].mean()),bg=float(diff[~mask].mean()))
            checks.append(result)
    (out/"alignment.json").write_text(json.dumps(checks,indent=2))

if __name__ == "__main__":
    loaders = {"imagenet9": in9, "imagenetb": imb,"waterbirds": birds,"check": check_masks}
    for name in sys.argv[1:]:
        loaders[name]()
