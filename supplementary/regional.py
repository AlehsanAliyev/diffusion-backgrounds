import argparse
import json
from hashlib import sha256
from operator import itemgetter
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageFilter, ImageOps

from classifier import (MODEL, REVISION, IMAGE_SIZE, TIMESTEPS,TRIALS, load_model, prepare_image, encode_image,
    encode_labels, predict_noise,error_maps ,regional_scores,region, latent_swap)

ROOT = Path("data/oxford-pets")
LABELS = ["cat", "dog"]
ORIENTATIONS={2: Image.Transpose.FLIP_LEFT_RIGHT,3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,7:Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90}
def load_pet(sample):
    image_path,mask_path = ROOT/sample["image"], ROOT/sample["mask"]
    with Image.open(image_path) as source,Image.open(mask_path) as annotation:
        trimap = annotation.copy()
        if trimap.size !=source.size:
            raise ValueError("image and trimap sizes differ")
        orientation = source.getexif().get(274)
        if orientation in ORIENTATIONS:
            trimap = trimap.transpose(ORIENTATIONS[orientation])
    trimap = ImageOps.fit(trimap,IMAGE_SIZE, method=Image.Resampling.NEAREST)
    values = np.asarray(trimap)
    if not set(np.unique(values))<= {1, 2,3}:
        raise ValueError("unexpected Oxford trimap labels")
    foreground = Image.fromarray((values != 2).astype(np.uint8)*255)
    core = Image.fromarray((values ==1).astype(np.uint8)*255)
    return prepare_image(image_path), foreground, core


def region_masks(foreground,core, z,key):
    h,w = z.shape[-2:]
    pixel_masks={"foreground": foreground,
        "core":core,
        "eroded" : foreground.filter(ImageFilter.MinFilter(17)),
        "dilated" : foreground.filter(ImageFilter.MaxFilter(17))}
    weights = {}
    for name,pixels in pixel_masks.items():
        mask = np.asarray(pixels,dtype=np.float32)/255
        cells = mask.reshape(h, mask.shape[0] //h,w,mask.shape[1]//w)
        weights[name] =torch.from_numpy(cells.mean(axis=(1,3))).to(z.device)
    seed = int.from_bytes(sha256(key.encode()).digest()[:4],"little")
    rng = np.random.default_rng(seed)
    shifts= set()
    while len(shifts)< 8:
        dy =int(rng.integers(-h//2, h//2))
        dx =int(rng.integers(-w// 2,w//2))
        if max(abs(dy),abs(dx)) >=min(h,w)//4:
            shifts.add((dy,dx))
    for index,shift in enumerate(sorted(shifts)):
        weights[f"random_{index}"]= torch.roll(weights["foreground"], shift, dims=(0, 1))
    return weights


@torch.inference_mode()
def evaluate_pet(pipe,emb,sample,textures, seed,no_op):
    image,foreground,core = load_pet(sample)
    foreground_pixels = np.asarray(foreground) > 0
    coverage = foreground_pixels.mean()
    if not 0.05 <= coverage <= 0.90:
        raise ValueError(f"foreground coverage outside [0.05, 0.90]: {coverage:.3f}")
    original = encode_image(pipe,image)
    weights = region_masks(foreground,core,original,sample["id"])
    fg = weights["foreground"]
    protect = fg > 0
    if protect.all():
        raise ValueError("no fully background latent sites to replace")
    variants = {"original": original}
    for name, texture in textures.items():
        composite = Image.composite(image,texture,foreground)
        if not np.array_equal(np.asarray(image)[foreground_pixels], np.asarray(composite)[foreground_pixels]):
            raise RuntimeError("RGB swap changed protected foreground pixels")
        alternate = encode_image(pipe,composite)
        variants[f"pixel_{name}"] = alternate
        variants[f"latent_{name}"] = latent_swap(original,alternate,fg)
    if no_op:
        variants["unchanged_latent"] = latent_swap(original,original,fg)

    truth = LABELS.index(sample["label"])
    records = {}
    for name, z in variants.items():
        pred,noise = predict_noise(pipe,z,emb,seed)
        if name == "original":
            ref,ref_noise = pred,noise
        elif not torch.equal(noise,ref_noise):
            raise RuntimeError("conditions used different noise")
        if name == "unchanged_latent" and not torch.equal(pred,ref):
            raise RuntimeError("unchanged-latent prediction was not reproducible")

        err = error_maps(pred,noise)
        scores = regional_scores(err,fg,atol=1e-7)
        scores["foreground"] = scores.pop("fg")
        scores["background"] = scores.pop("bg")
        delta = error_maps(pred,ref)
        drift = {}
        for key, mask in weights.items():
            if mask.sum() > 0:
                drift[key] = float(region(delta,mask).mean())

        results = {}
        for key, trials in scores.items():
            means = trials.mean(dim=(0,1))
            if not torch.isfinite(means).all():
                raise RuntimeError("non-finite regional scores")
            results[key] = dict(scores=means.tolist(), prediction=LABELS[int(means.argmin())],
                                margin=float(means[1 - truth] - means[truth]))
        records[name] = dict(scores=results,prediction_change_mse=drift,
                             foreground_latent_max_abs_change=float((z - original)[..., protect].abs().max()))
    return dict(id=sample["id"], label=sample["label"], coverage=coverage, conditions=records)


def run(args):
    manifest = ROOT/"manifest.json"
    raw = manifest.read_bytes()
    samples = json.loads(raw)["samples"]
    start, stop, seed = {"pilot": (0, 2, 42), "heldout": (2, 14, 42), "seed43": (2, 4, 43)}[args.split]
    selected = [s for s in samples if start <= s["selection_rank"] < stop]
    selected.sort(key=itemgetter("selection_rank","label"))
    if len(selected) != 2*(stop - start):
        raise ValueError("incomplete Oxford split")

    paths = [Path("data/backgrounds/brick.png"), Path("data/backgrounds/grass.png")]
    textures,hashes = {},{}
    for path in paths:
        textures[path.stem] = prepare_image(path)
        hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
    args.output.mkdir(parents=True)
    pipe = load_model(args.model_dir)
    prompts,emb = encode_labels(pipe,LABELS)
    settings = dict(model=MODEL,revision=REVISION,labels=LABELS,prompts=prompts,
                    seed=seed, timesteps=TIMESTEPS, trials=TRIALS, start_rank=start, stop_rank=stop,
                    source_manifest_sha256=sha256(raw).hexdigest(),
                    backgrounds=hashes,
                    scheduler=dict(pipe.scheduler.config))
    settings["scheduler"].pop("_use_default_values",None)
    with (args.output/"settings.json").open("x",encoding="utf-8") as file:
        file.write(json.dumps(settings,indent=2))
    for i, sample in enumerate(selected):
        no_op = args.split == "pilot" and i == 0
        row = evaluate_pet(pipe,emb,sample,textures,seed,no_op)
        path = args.output/(sample["id"] + ".json")
        with path.open("x",encoding="utf-8") as file:
            file.write(json.dumps(row,allow_nan=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Oxford-IIIT Pet background swaps.")
    parser.add_argument("split",choices=["pilot","heldout", "seed43"])
    parser.add_argument("--model-dir" ,default="models/sd2-base-" + REVISION)
    parser.add_argument("--output",type=Path, required=True)
    run(parser.parse_args())
