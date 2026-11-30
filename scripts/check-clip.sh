#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! -r $2 ]]; then
    printf 'Usage: bash %s ML_URL IMAGE [CPU_ML_URL]\n' "$0" >&2
    exit 2
fi

ml_url=${1%/}
image=$2
threshold=${MIN_CLIP_COSINE:-0.90}
temporary=$(mktemp -d)
trap 'rm -rf -- "$temporary"' EXIT

visual='{"clip":{"visual":{"modelName":"ViT-B-32__openai"}}}'
textual='{"clip":{"textual":{"modelName":"ViT-B-32__openai","options":{"language":"en"}}}}'
curl_args=(--fail-with-body --silent --show-error --connect-timeout 10 --max-time 600)

embedding() {
    jq -ce '
        .clip | if type == "string" then fromjson else error("expected Immich embedding string") end
        | if type == "array" and length == 512 and all(.[]; type == "number" and isfinite) and any(.[]; . != 0)
          then . else error("expected a finite nonzero 512-value embedding") end
    '
}

visual_request() {
    curl "${curl_args[@]}" --form-string "entries=$visual" --form 'image=@-;filename=sample' \
        "$1/predict" < "$image" |
        jq -ce 'select(all(.imageWidth, .imageHeight; type == "number" and . > 0))' |
        embedding
}

[[ $(curl "${curl_args[@]}" "$ml_url/ping") == pong ]]
visual_request "$ml_url" > "$temporary/visual.json"
printf 'Visual: valid 512-value embedding and image dimensions\n'

curl "${curl_args[@]}" --form-string "entries=$textual" --form-string 'text=a photo of a cat' \
    "$ml_url/predict" | embedding > "$temporary/textual.json"
printf 'Textual: valid 512-value embedding\n'

if [[ $# == 3 ]]; then
    visual_request "${3%/}" > "$temporary/cpu.json"
    jq -ner --argjson threshold "$threshold" --slurpfile visual "$temporary/visual.json" \
        --slurpfile cpu "$temporary/cpu.json" '
        def dot($left; $right): reduce range(512) as $index (0; . + ($left[$index] * $right[$index]));
        $visual[0] as $left | $cpu[0] as $right
        | (dot($left; $right) / ((dot($left; $left) * dot($right; $right)) | sqrt)) as $cosine
        | "Visual cosine similarity: \($cosine) (minimum \($threshold))",
          (if $cosine >= $threshold then empty else halt_error(1) end)
    '
fi
