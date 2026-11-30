#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 || ! -r $2 || ! -r $3 ]]; then
    printf 'Usage: bash %s ML_URL FACE_IMAGE TEXT_IMAGE\n' "$0" >&2
    exit 2
fi

endpoint=${1%/}/predict
face='{"facial-recognition":{"detection":{"modelName":"buffalo_l","options":{"minScore":0.5}},"recognition":{"modelName":"buffalo_l"}}}'
ocr='{"ocr":{"detection":{"modelName":"PP-OCRv5_mobile","options":{"minScore":0.5,"maxResolution":736}},"recognition":{"modelName":"PP-OCRv5_mobile","options":{"minScore":0.5}}}}'

predict() {
    curl --fail-with-body --silent --show-error --connect-timeout 10 --max-time 600 \
        --form-string "entries=$1" --form 'image=@-;filename=sample' "$endpoint" < "$2"
}

predict "$face" "$2" | jq -e '
    def embedding: fromjson | type == "array" and length == 512
        and all(.[]; type == "number" and isfinite) and any(.[]; . != 0);
    .["facial-recognition"]
    | if type == "array" and length > 0 and all(.[];
          (.boundingBox | .x2 > .x1 and .y2 > .y1) and (.embedding | embedding))
      then {faces: length, embeddingDimensions: 512}
      else error("expected at least one valid face and embedding") end
'

predict "$ocr" "$3" | jq -e '
    .ocr | (.text | length) as $count
    | if $count > 0 and all(.text[]; type == "string" and length > 0)
          and (.box | length) == (8 * $count)
          and (.boxScore | length) == $count and (.textScore | length) == $count
          and all(.box[]; type == "number" and isfinite and . >= 0 and . <= 1)
      then {text, textScore} else error("expected nonempty OCR text and normalized boxes") end
'
