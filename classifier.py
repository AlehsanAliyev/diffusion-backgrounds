import argparse
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler, StableDiffusionPipeline
from PIL import Image, ImageOps

MODEL = "sd2-community/stable-diffusion-2-1-base"
REVISION = "4e63672c03103b6c636b8fb4119ba982469b2955"
TIMESTEPS = [200,500, 800]
TRIALS = 4
SEED = 42
IMAGE_SIZE = (512,512)


@torch.inference_mode()
def load_model(model_dir=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable, check your PyTorch install")
    pipe = StableDiffusionPipeline.from_pretrained(
        model_dir or MODEL,revision=None if model_dir else REVISION,variant="fp16",
        torch_dtype=torch.float16,use_safetensors=True,
        local_files_only=model_dir is not None,
    ).to("cuda")
    pipe.vae.float()
    for model in (pipe.vae, pipe.text_encoder, pipe.unet):
        model.eval().requires_grad_(False)

    pipe.scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    if pipe.scheduler.config.prediction_type != "epsilon":
        raise ValueError("classifier needs an epsilon-prediction model")
    return pipe


def prepare_image(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return ImageOps.fit(image, IMAGE_SIZE, method=Image.Resampling.BICUBIC)


@torch.inference_mode()
def encode_image(pipe,image):
    x = torch.from_numpy(np.asarray(image).copy()).permute(2,0,1)
    x = x.unsqueeze(0).to("cuda",torch.float32)/127.5 - 1

    return pipe.vae.encode(x).latent_dist.mode()*pipe.vae.config.scaling_factor


@torch.inference_mode()
def encode_labels(pipe, labels):
    prompts = [f"a photo of a {label}" for label in labels]
    tokens = pipe.tokenizer(
        prompts,padding="max_length",truncation=True,
        max_length=pipe.tokenizer.model_max_length,return_tensors="pt"
    )
    embeddings = pipe.text_encoder(tokens.input_ids.to("cuda")).last_hidden_state
    return prompts, embeddings


@torch.inference_mode()
def predict_noise(pipe, z, embeddings, seed, timesteps=TIMESTEPS, trials=TRIALS, match_timesteps=False):
    scheduler = pipe.scheduler
    if not timesteps or min(timesteps) < 0 or max(timesteps) >= scheduler.config.num_train_timesteps:
        raise ValueError("timesteps need to stay within scheduler training range")
    if trials < 1:
        raise ValueError("trials must be positive")

    rng = torch.Generator(device=z.device).manual_seed(seed)
    predictions,targets = [],[]
    for step in timesteps:
        if match_timesteps:
            rng.manual_seed(seed)
        t = torch.tensor([step],device=z.device,dtype=torch.long)
        step_predictions,step_targets = [],[]
        for _ in range(trials):
            noise = torch.randn(z.shape,generator=rng,device=z.device,dtype=z.dtype)
            noisy = scheduler.add_noise(z,noise,t).half()
            class_predictions = []
            for embedding in embeddings:
                pred = pipe.unet(noisy,t,embedding.unsqueeze(0)).sample.float()
                class_predictions.append(pred)
            step_predictions.append(torch.cat(class_predictions,dim=0))
            step_targets.append(noise)
        predictions.append(torch.stack(step_predictions))
        targets.append(torch.stack(step_targets))

    return torch.stack(predictions), torch.stack(targets)


def error_maps(pred, noise):
    return (pred - noise).square().mean(dim=-3)


def region(err, mask):
    return (err*mask).sum(dim=(-2, -1))/mask.sum()


def regional_scores(err, mask, atol=1e-6):
    standard = err.mean(dim=(-2,-1))
    area = mask.mean()
    if not 0 < area < 1:
        return {"standard": standard}
    fg,bg= region(err,mask),region(err,1-mask)
    torch.testing.assert_close(area*fg + (1 - area)*bg, standard, atol=atol, rtol=1e-5)
    return {"standard": standard, "fg": fg, "bg": bg, "balanced": (fg + bg)/2}


def latent_swap(z, alternate, mask):

    protect = mask > 0
    swapped = torch.where(protect,z,alternate)
    if not torch.equal(swapped[...,protect],z[...,protect]):
        raise RuntimeError("latent swap changed protected sites")
    return swapped


@torch.inference_mode()
def main(args):
    pipe = load_model(args.model_dir)
    z = encode_image(pipe,prepare_image(args.image))
    _,emb = encode_labels(pipe,args.labels)
    pred,noise = predict_noise(pipe,z,emb,args.seed,args.timesteps,args.trials,
                                args.match_noise_across_timesteps)
    trials = error_maps(pred,noise).mean(dim=(-2,-1))
    scores = trials.mean(dim=(0,1))
    if not torch.isfinite(scores).all():
        raise RuntimeError("non-finite scores, check model precision")
    if args.match_noise_across_timesteps:
        for t,row in zip(args.timesteps,trials.mean(1).tolist()):
            print(t,dict(zip(args.labels,row)))
    for label, score in zip(args.labels, scores.tolist()):
        print(f"{label}: {score:.6f}")
    print("prediction:",args.labels[int(scores.argmin())])

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Frozen diffusion classifier.")
    p.add_argument("image",type=Path)
    p.add_argument("labels",nargs="+")
    p.add_argument("--model-dir")
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--timesteps",type=int,nargs="+",default=TIMESTEPS)
    p.add_argument("--trials",type=int,default=TRIALS)
    p.add_argument("--match-noise-across-timesteps",action="store_true")
    args = p.parse_args()
    if len(set(args.labels)) != len(args.labels) or len(args.labels) < 2:
        p.error("use at least two different class labels")
    main(args)
