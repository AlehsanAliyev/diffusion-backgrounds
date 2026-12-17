# experiments

main thing i wanted to understand here was how background affects diffusion classifiers

two things i wanted to check:

1) How much background contributes to the classification score.
2) How changing background affects predictions inside the
foreground itself

for all experiments i used Stable Diffusion 2.1-base. no extra training or fine-tuning

## initial experiments

i started with Oxford-IIIT Pet dataset and selected 24 held-out images for cat and dog classification

tried two approaches here:

- Replacing background in RGB space.
- Replacing background in latent space

reason for latent swaps was that even if we keep foreground pixels unchanged in RGB image, after VAE encoding the foreground latent values can still be different

so i wanted to keep these values exactly same and only change background

what i noticed was that even though foreground latent values were unchanged, predictions inside foreground were different

MSE for brick and grass backgrounds was 0.01179 and 0.01027 respectively

however all 24 images were classified correctly with standard and foreground scoring. it was difficult to observe much difference in accuracy with this relatively simple classification task

so i moved to other datasets

## regional scoring

for the next experiments i used ImageNet-9, Waterbirds and ImageNet-B

idea was simple. instead of averaging errors over entire image i calculated foreground and background errors separately and changed their contribution to final score

some results on ImageNet-9 (standard -> foreground):

1) Original: 70.6% -> 70.6%
2) Mixed-Same: 48.3% -> 63.9%
3) Mixed-Rand: 47.8% -> 63.9%

Mixed-Rand had a clear accuracy gain (16.1 percentage points)

one thing to keep in mind: model still sees full image. We are not removing background from input, just changing the way we calculate classification score

also there is no need for additional U-Net inference to calculate these scores

## feature attenuation

next i wanted to check whether we could reduce the effect of background inside the model itself

i tried reducing background features at three different locations of U-Net (early, middle and late)

for selecting the intervention settings i used nine separate ImageNet-9 calibration identities

i also used shifted and randomized masks for comparison. the reason for this was to see whether location of mask actually matters or we get similar results just by reducing some features

results on nine held-out identities:

- Standard: 0.01525
- Actual mask: 0.00469
- Shifted mask: 0.01054
- Randomized mask: 0.00881

these values represent mean squared change in foreground predictions

with actual mask the reduction was around 69%

however there was another interesting observation. even though foreground predictions became less sensitive to background, classification accuracy was not always better

Mixed-Rand accuracy increased by 5 points while original-image accuracy decreased by 8.9 points

so sensitivity and accuracy need to be considered separately

## attention

i also tried modifying self-attention by reducing the attention given by foreground queries to background keys

this was done in six self-attention modules of U-Net

compared to feature attenuation this didn't work that well. the change in foreground sensitivity was quite small and accuracy was not consistently better

had an FP16 issue too. even when adding zero bias there were small numerical differences in predictions

so i kept original attention path when no intervention was applied

## waterbirds and imagenet-b

i wanted to understand whether results from ImageNet-9 would also hold for other datasets

for Waterbirds:

- Average accuracy: 71.1% -> 73.9%
- Worst-group accuracy: 63.5% -> 57.0%

overall accuracy improved, but worst group got worse

for ImageNet-B:

- Texture: 50.5% -> 57.6%
- Class-Name: 82.8% -> 60.6%

especially Class-Name result was interesting because here background seems to contain useful information about class

Based on these results i wouldn't necessarily say background information is always something we should remove

it depends on image, type of background change and how model uses this information

## noise seeds

for main experiments i used timesteps 200, 500 and 800 with seed 42.

also noticed that changing noise seed could also change predicted class

i repeated ImageNet-9 experiments with seed 44 and got 50.6% standard accuracy and 62.8% foreground accuracy on Mixed-Rand

improvement stayed, but individual predictions were quite unstable

then i also tried averaging scores from both seeds before classification

Mixed-Rand results:

- Standard: 51.7%
- Foreground: 72.8%

this was an additional experiment. both methods use same number of noise draws (6)

## runtime

for public benchmark experiments i used NVIDIA RTX A5500.

i tested several batch sizes and selected 32.

measurements:

- Around 74 inference examples/sec in batch size test.
- 182,139 effective U-Net examples.
- Around 2,616 seconds of inference.
- 5.33 GiB peak allocated GPU memory

these measurements don't include model loading, VAE encoding, mask generation etc.

## limitations

things i'd still want to check:

1) More noise draws per timestep.
2) Different pretrained diffusion models.
3) Different calibration sets.
4) More samples for internal sensitivity experiments.
5) Different segmentation models and masks.
6) More natural background changes

i also wanted to include UrbanCars in experiments but there was an issue with downloading one of required datasets

another limitation: latent replacements are artificial. They allow us to have more control over experiment but don't necessarily represent all background changes that we can have in real images

also the confidence intervals mainly consider variation across images, not all possible noise seeds or calibration sets

## overall

main observation for me was that background dependence is not only related to how we calculate classification score

even if we only use foreground errors for classification, background information can already affect these errors

Regional scoring worked quite well for ImageNet-9 and early feature attenuation reduced foreground sensitivity. however neither approach was consistently better for every condition

question i would keep looking at is when background information is actually useful for classification and when it becomes misleading

more details about implementation and experiments can be found in project report

saved results are under `results/` and figures under `figures/`

code was simplified after completing experiments. existing results were not changed and experiments were not rerun after this cleanup