#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")/.."
root=$PWD
mkdir -p assets
cd assets

hailort_release=https://dev-public.hailo.ai/2026_04/Hailo10
model_zoo=https://hailo-model-zoo.s3.eu-west-2.amazonaws.com
temporary=$(mktemp -d .fetch.XXXXXXXX)
trap 'rm -rf -- "$temporary"' EXIT

fetch() {
    local url=$1 file=${2:-${1##*/}} checksum
    checksum=$(awk -v file="$file" '$2 == file { print $1 }' "$root/checksums.sha256")
    [[ -n "$checksum" ]]
    if [[ -f "$file" ]] && printf '%s  %s\n' "$checksum" "$file" | sha256sum --check --status; then
        return
    fi
    if [[ $# == 2 ]]; then
        curl --fail --location --retry 3 --connect-timeout 15 --output "$temporary/dictionary.zip" "$url"
        unzip -p "$temporary/dictionary.zip" "$file" > "$temporary/$file"
    else
        curl --fail --location --retry 3 --connect-timeout 15 --output "$temporary/$file" "$url"
    fi
    printf '%s  %s\n' "$checksum" "$temporary/$file" | sha256sum --check
    mv -fT -- "$temporary/$file" "$file"
}

fetch "$hailort_release/hailort_5.3.0_arm64.deb"
fetch "$hailort_release/hailort-5.3.0-cp313-cp313-linux_aarch64.whl"
for model in clip_vit_b_32_image_encoder scrfd_10g arcface_r50; do
    fetch "$model_zoo/ModelZoo/Compiled/v5.1.0/hailo10h/$model.hef"
done
for model in paddle_ocr_v5_mobile_detection paddle_ocr_v5_mobile_recognition; do
    fetch "$model_zoo/ModelZoo/Compiled/v5.2.0/hailo10h/$model.hef"
done
fetch "$model_zoo/OCR/PaddleOCR/v5/2025-08-10/PP-OCRv5_mobile_rec_48x320_sim.zip" ppocrv5_char_dict.npz
sha256sum --check "$root/checksums.sha256"
