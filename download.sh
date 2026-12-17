#!/usr/bin/env bash
set -eu
mkdir -p data/wb models logs
fetch() {
    if [ ! -f "$1" ]; then
        curl --create-dirs -fLsS --retry 3 -o "$1.part" "$2"
        mv "$1.part" "$1"
    fi
}
fetch data/in9.tar.gz https://github.com/MadryLab/backgrounds_challenge/releases/download/data/backgrounds_challenge_data.tar.gz &
p1=$!
fetch data/wb.tar.gz https://huggingface.co/datasets/pangwei/wilds-waterbirds/resolve/9df26fc8b17c3e54650b0ee634ab2d7804c638f1/waterbirds_v1.0.tar.gz &
p2=$!
fetch data/imb.zip https://huggingface.co/datasets/SabaFathi/asob-bench/resolve/53fefcf88210be3d3657cf12fd85c3c2b756e306/imagenet-b-selected.zip &
p3=$!
fetch models/bird.pth https://download.pytorch.org/models/lraspp_mobilenet_v3_large-d234d4ea.pth
rev=4e63672c03103b6c636b8fb4119ba982469b2955
for file in model_index.json feature_extractor/preprocessor_config.json scheduler/scheduler_config.json \
    tokenizer/{merges.txt,vocab.json,special_tokens_map.json,tokenizer_config.json} \
    {text_encoder,unet,vae}/config.json text_encoder/model.fp16.safetensors \
    {unet,vae}/diffusion_pytorch_model.fp16.safetensors; do
    fetch "models/sd2-base-$rev/$file" "https://huggingface.co/sd2-community/stable-diffusion-2-1-base/resolve/$rev/$file"
done
wait "$p1"
wait "$p2"
wait "$p3"
sha256sum -c checksums.txt
tar xzf data/in9.tar.gz -C data
tar xzf data/wb.tar.gz -C data/wb
