# investigating how backgrounds affect diffusion classifiers

final project for Deep Learning for Computer Vision at Columbia University (Fall 2026)

main thing i wanted to understand here was how background affects diffusion classification

two questions i wanted to check:

1) How much background contributes to final classification score?
2) Can background information also affect predictions inside foreground itself?

used pretrained Stable Diffusion 2.1-base and tried three approaches:

- Changing contribution of foreground and background errors.
- Reducing background features at different layers of U-Net.
- Reducing attention from foreground queries to background keys

i also did background replacements in RGB and latent space to understand the second question better

no extra training or fine-tuning

## code

- `classifier.py` - Diffusion classification and regional scoring.
- `interventions.py` - Feature attenuation and attention.
- `prepare.py` - Dataset preparation and mask checks.
- `run.py` - Main experiments.
- `evaluate.py` - Calibration and evaluation.
- `plot.py` - Generating figures.
- `demo.py` - Interactive demo.
- `supplementary/` - Oxford Pet experiments and additional measurements.
- `results/` - Saved results.
- `figures/` - Figures from experiments

## installation

Python 3.10 or later. For model inference you need PyTorch with CUDA support

```bash
pip install -r requirements.txt
```

just checking saved results or running demo? no GPU needed

```bash
pip install numpy pandas matplotlib pillow
```

## classification

for a quick cat vs dog example:

```bash
python classifier.py image.jpg cat dog
```

class with lowest noise prediction error wins

if you already downloaded model weights locally:

```bash
python classifier.py image.jpg cat dog --model-dir models/model
```

replace model directory with your local path

## demo

```bash
python demo.py
```

in demo you can move foreground weight slider and see how scores and predictions change for same object on different backgrounds

uses saved error maps, no extra model inference

to run it you need saved example under `results/public/imagenet9-base-42/` and its mask under `data/demo/`. example assets can be prepared with:

```bash
python prepare.py imagenet9
```

ImageNet-9 should be downloaded before this

## datasets

i used four datasets throughout the project:

- [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)
- [ImageNet-9](https://github.com/MadryLab/backgrounds_challenge)
- [Waterbirds](https://huggingface.co/datasets/pangwei/wilds-waterbirds)
- [ImageNet-B (ASOB)](https://huggingface.co/datasets/SabaFathi/asob-bench)

started with Oxford-IIIT Pet. for other three datasets i evaluated 1,440 images from 680 held-out identities

for ImageNet-9 and ImageNet-B i used provided masks. For Waterbirds masks were generated using a pretrained segmentation model

datasets and model weights are not included here. download them separately and follow their usage terms

on Linux:

```bash
bash download.sh
```

model used: [Stable Diffusion 2.1-base (exact revision)](https://huggingface.co/sd2-community/stable-diffusion-2-1-base/tree/4e63672c03103b6c636b8fb4119ba982469b2955)

## running experiments

run commands from project root

results are already saved, no need to run everything again. if you want to repeat experiments, use separate copy of repo with fresh output directories

**1) prepare datasets**

```bash
python prepare.py imagenet9 waterbirds imagenetb
python prepare.py check
```

**2) calibration**

```bash
python run.py --stage cal
python evaluate.py --select
```

intervention settings come from separate calibration images

**3) main experiments**

```bash
python run.py --dataset all --stage base
python run.py --dataset all --stage transfer
python run.py --stage controls
```

**4) additional noise seeds**

```bash
python run.py --stage base --seed 43
python run.py --stage transfer --seed 43
python run.py --stage base --seed 44
```

for main experiments i used timesteps 200, 500 and 800 with seed 42.

**5) evaluation and figures**

```bash
python evaluate.py
python plot.py
```

## oxford pet experiments

these were initial cat vs dog experiments. used brick and grass textures for background replacements in RGB and latent space

selected images are in `results/dataset_manifest.json`

put images and trimaps under `data/oxford-pets/` according to paths in manifest. also copy manifest to `data/oxford-pets/manifest.json`

```bash
python -m supplementary.regional pilot --output results/regional-pilot
python -m supplementary.summarize results/regional-pilot

python -m supplementary.regional heldout --output results/regional-heldout
python -m supplementary.summarize results/regional-heldout
```

additional seed experiment:

```bash
python -m supplementary.regional seed43 --output results/regional-seed43
python -m supplementary.summarize results/regional-seed43 --reference results/regional-heldout
```

for GPU throughput and memory measurements:

```bash
python -m supplementary.benchmark
```

## results

saved results are under `results/` and figures under `figures/`

useful files:

- [Main results](results/tables/overview_percent.csv)
- [Detailed results](results/tables/main.csv)
- [Paired comparisons](results/tables/paired.csv)
- [Foreground sensitivity](results/tables/mechanisms.csv)
- [Noise seed comparisons](results/tables/seeds.csv)

main observation: foreground scoring helps for some background changes, but not every condition

also, less background dependence inside model doesn't necessarily mean better classification accuracy

more on these observations in [EXPERIMENTS.md](EXPERIMENTS.md) and project report

one thing to keep in mind: code was simplified after experiments finished. saved results weren't changed, and full experiments weren't rerun after cleanup

## author

Alehsan Aliyev

Columbia University, Computer Science