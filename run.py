import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from classifier import (
    MODEL,REVISION,TIMESTEPS,encode_image,encode_labels,error_maps,latent_swap,
    load_model,prepare_image,region,regional_scores,
)
from interventions import bias, intervene, resize
from prepare import read_mask

ROOT = Path("results/public")
SETS = ["imagenet9","waterbirds","imagenetb"]
BATCH = 32


def write_json(path, data):
    text = json.dumps(data,indent=2,allow_nan=False) + "\n"
    with path.open("x",encoding="utf-8") as file:
        file.write(text)


def forward(net, x, t, text, capture):
    chunks,feats = [], {}
    for j in range(0, len(x), BATCH):
        part = slice(j,j + BATCH)
        chunks.append(net(x[part],t[part],text[part]).sample.float())
        if capture is not None:
            for name,h in capture.items():
                if name not in feats:
                    feats[name] = []
                feats[name].append(h)
            capture.clear()
    for name, parts in feats.items():
        feats[name] = torch.cat(parts)
    return torch.cat(chunks), feats


def changes(feats, ref, mask):
    result = {}
    for name,h in feats.items():
        m = resize(mask,h.shape[-1])
        original = ref[name].float()
        delta = (h.float()-original).square().mean(1)
        power = original.square().mean(1)
        ratio = region(delta,m)/region(power,m).clamp_min(1e-12)
        result[name] = ratio.view(len(TIMESTEPS),-1).mean(1).sqrt().tolist()
    return result


def control_mask(mask, kind, key):
    if kind == "shift":
        return mask.roll((27, 31), (0, 1))
    if kind == "random":
        rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8], 16))
        return mask.flatten()[rng.permutation(mask.numel())].view_as(mask)
    return mask


def configs(stage):
    settings = []
    if stage != "transfer":
        settings.append(("base",1.,"true"))
    if stage == "cal":
        for layer in ["early", "middle", "late"]:
            for alpha in [0., .25, .5, .75, 1.]:
                settings.append((layer,alpha,"true"))
        for alpha in [1., .5, .1]:
            settings.append(("attention",alpha,"true"))
    if stage in ("transfer","controls"):
        selected = json.loads((ROOT/"selection.json").read_text())["selected"]
        kinds = ["true"]
        if stage == "controls":
            kinds = ["true","shift","random"]
        for layer, alpha in selected:
            for kind in kinds:
                settings.append((layer,alpha,kind))
    return settings


@torch.inference_mode()
def measure(pipe, emb, row, mask, args, settings, save_maps):
    area = float(mask.mean())
    valid = 0 < area < 1
    z = {}
    for name, path in row["images"].items():
        z[name] = encode_image(pipe,prepare_image(path))
    if args.stage in ("cal","controls"):
        z["latent_rand"] = latent_swap(z["original"],z["mixed_rand"],mask)
    rng = torch.Generator(device="cuda").manual_seed(args.seed)
    noise = torch.randn(len(TIMESTEPS),4,64,64,device="cuda",generator=rng)
    times = torch.tensor(TIMESTEPS,device="cuda")
    t = times.repeat_interleave(len(emb))
    text = emb.repeat(len(TIMESTEPS),1,1)

    noisy = {}
    for name, latent in z.items():
        noisy[name] = pipe.scheduler.add_noise(latent,noise,times).half()
    records,maps,baseline = [],{},{}
    for layer, alpha, kind in settings:
        if layer != "base" and not valid:
            continue
        edit = control_mask(mask,kind,row["id"])
        capture = None
        if layer == "base" and valid and len(z) > 1:
            capture = {}
        for i, (condition, zt) in enumerate(noisy.items()):
            x = zt.repeat_interleave(len(emb),0)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with intervene(pipe.unet,edit,layer,alpha,capture):
                pred,h = forward(pipe.unet,x,t,text,capture)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
            assert pred.isfinite().all()
            if not i:
                ref,ref_h = pred,h
            err = error_maps(pred.view(len(TIMESTEPS),len(emb),4,64,64),noise[:,None])
            scores = regional_scores(err,mask)
            if valid:
                scores["w75"] = .75*scores["fg"] + .25*scores["bg"]
            values = {}
            for name, score in scores.items():
                values[name] = score.tolist()
            res = dict(condition=condition,layer=layer,alpha=alpha,control=kind,
                       scores=values,seconds=seconds,peak=peak)
            if valid and i:
                delta = error_maps(pred,ref)
                res["fg_mse"] = region(delta,mask).view(len(TIMESTEPS),-1).mean(1).tolist()
                if capture is not None:
                    res["features"] = changes(h,ref_h,mask)
            if layer == "base":
                if args.stage == "cal":
                    baseline[condition] = pred
                if save_maps:
                    maps[condition] = err.cpu().numpy()
            elif alpha == 1:
                res["identity_max"] = float((pred - baseline[condition]).abs().max())
                assert res["identity_max"] == 0
            records.append(res)
    return dict(id=row["id"], label=row["label"], group=row["group"], coverage=area,
                records=records),maps


def run(args):
    test = bias(torch.tensor([[1.,0.],[0.,1.]]),.5)
    assert test[0,1] < 0 and test[1,0] == 0 and test[0,3] == 0 and test[1,2] == 0
    settings = configs(args.stage)
    pipe = load_model(args.model_dir)
    split = "test"
    if args.stage == "cal":
        split = "cal"
    datasets = SETS
    if args.dataset != "all":
        datasets = [args.dataset]
    for ds in datasets:
        manifest = ROOT/f"{ds}.json"
        raw = manifest.read_bytes()
        data = json.loads(raw)
        labels = data["labels"]
        prompts,emb = encode_labels(pipe,labels)
        rows = [r for r in data["rows"] if r["split"] == split]
        if args.stage == "controls" or args.seed == 43:
            rows = rows[::20]
            assert len(rows) == len({r["label"] for r in rows}) == 9
        assert rows and len(set(labels)) == len(labels)
        folder = ROOT/f"{ds}-{args.stage}-{args.seed}"
        folder.mkdir()
        write_json(folder/"settings.json",dict(
            model=MODEL,revision=REVISION,steps=TIMESTEPS,seed=args.seed,batch=BATCH,
            prompts=prompts,manifest_sha256=hashlib.sha256(raw).hexdigest(),
            configs=settings,ids=[r["id"] for r in rows]))
        for i, row in enumerate(rows):
            pixels = read_mask(ds,row["mask"])
            mask = resize(torch.tensor(pixels,device="cuda",dtype=torch.float32),64)
            save_maps = ds == "imagenet9" and args.seed == 42 and args.stage == "base" and i == 0
            result,maps = measure(pipe,emb,row,mask,args,settings,save_maps)
            path = folder/(row["id"] + ".json")
            if maps:
                np.savez_compressed(path.with_suffix(".npz"),**maps)
            write_json(path,result)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",choices=SETS + ["all"],default="imagenet9")
    p.add_argument("--stage", choices=["cal", "base", "transfer", "controls"], required=True)
    p.add_argument("--seed",type=int,choices=[42,43,44],default=42)
    p.add_argument("--model-dir",default="models/sd2-base-" + REVISION)
    args = p.parse_args()
    if args.stage in ("cal", "controls") and (args.dataset != "imagenet9" or args.seed != 42):
        p.error("calibration and controls need ImageNet-9 with seed 42")
    if args.seed != 42 and args.dataset != "imagenet9":
        p.error("extra seeds are for ImageNet-9 only")
    if args.seed == 44 and args.stage != "base":
        p.error("seed 44 repeats base stage only")
    run(args)
