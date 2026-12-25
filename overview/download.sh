#!/bin/sh
# GPT-2 small のファイルを models/gpt2/ に取得する
set -eu

BASE="https://huggingface.co/openai-community/gpt2/resolve/main"
DEST="models/gpt2"

mkdir -p "$DEST"

for file in config.json generation_config.json model.safetensors \
    tokenizer.json tokenizer_config.json vocab.json merges.txt; do
    curl -fL -o "$DEST/$file" "$BASE/$file"
done
