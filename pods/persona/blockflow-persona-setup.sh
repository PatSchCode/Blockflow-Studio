#!/usr/bin/env bash
# Prepares a HearmemanAI "One Click ComfyUI - All Image Models" pod for BlockFlow: Krea 2 Turbo, a private
# persona LoRA, the Qwen3-VL 8B prompt generator and the BlockFlow label "Persona photo series".
# It runs by itself as part of the start command of a private RunPod template:
#   bash -c '(curl -fsSL --retry 5 https://raw.githubusercontent.com/PatSchCode/Blockflow-Studio/${BF_REF:-main}/pods/persona/blockflow-persona-setup.sh | bash) & exec env -u R2_ACCESS_KEY_ID -u R2_SECRET_ACCESS_KEY /start_script.sh'
# So only this script gets the R2 keys. ComfyUI, which anyone with the pod's address can use, never sees them.
# Template settings: image hearmeman/comfyui-qwen-template:v19, port 8188/http only (JupyterLab has no sign-in),
# 80 GB of container disk, no volume, every DOWNLOAD_* and download_* flag false, and these variables:
#   R2_ENDPOINT, R2_BUCKET                    where the models are (S3 API)
#   R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY    as references to RunPod secrets, never as values
#   PERSONA_TRIGGER                           the LoRA's trigger word; it is not in this repository
#   COMFY_EXTRA_ARGS=--cache-classic          ComfyUI's default cache drops results when RAM gets short. The loop
#                                             over the photos then makes earlier photos again, twice as many each time.
# 48 GB GPU, such as an A40. The pod is ready when the label shows up in BlockFlow; the pod's log says "persona-setup: done".
# Needs: bash, curl 7.75+, sha256sum, python3 (all on the pod). Platform: RunPod pod (Linux) only.
# Safe to run again, also when the pod restarts: complete files are kept, the label is replaced.
# BF_REF picks the branch the script and the label come from, default main.
set -euo pipefail

say() { echo "persona-setup: $*"; }
fail() { say "ERROR: $*" >&2; exit 1; }

# RunPod leaves the reference as it is when the secret does not exist.
for v in R2_ENDPOINT R2_BUCKET R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY PERSONA_TRIGGER; do
  [ -n "${!v:-}" ] && [[ ${!v} != *RUNPOD_SECRET* ]] || fail "$v is not set on this pod."
done
[[ $PERSONA_TRIGGER =~ ^[A-Za-z0-9_]+$ ]] || fail "PERSONA_TRIGGER must be one word."

# The template moves folders around while it boots, so wait until ComfyUI answers.
COMFY=${COMFY_URL:-http://127.0.0.1:8188}
say "waiting for ComfyUI"
for ((i = 0; ; i++)); do
  curl -sf -o /dev/null --max-time 5 "$COMFY/system_stats" && break
  [ "$i" -lt 360 ] || fail "ComfyUI did not start within 30 minutes."
  sleep 5
done

# /workspace/ComfyUI with a volume, /ComfyUI without one.
ROOT=""
for d in /workspace/ComfyUI /ComfyUI; do
  if [ -d "$d/models" ] && [ -d "$d/user" ]; then ROOT=$d; break; fi
done
[ -n "$ROOT" ] || fail "the ComfyUI folder was not found."
M=$ROOT/models
say "ComfyUI: $ROOT"

QWEN=Qwen3-VL-8B-Instruct-abliterated_int8_convrot.safetensors
if [ ! -e "$M/text_encoders/$QWEN" ]; then
  FREE=$(df -Pk "$M" | awk 'NR == 2 { print int($4 / 1048576) }')
  [ "$FREE" -ge 33 ] || fail "only $FREE GB of disk are free, 33 GB are needed."
fi

# folder, file, sha256, [url]. Without a url the file comes from R2, modelle/<folder>/<file>.
# The keys are read from stdin, so they are not in the process list.
get() {
  local file=$M/$1/$2
  mkdir -p "$M/$1"
  if [ -e "$file" ]; then say "ok    $1/$2"; return; fi
  say "load  $1/$2"
  if [ -n "${4:-}" ]; then
    curl -fsSL --retry 5 -o "$file.part" "$4" || fail "$2 could not be loaded."
  else
    printf 'user = "%s:%s"\n' "$R2_ACCESS_KEY_ID" "$R2_SECRET_ACCESS_KEY" |
      curl -fsS --retry 5 -K - --aws-sigv4 "aws:amz:auto:s3" -H "x-amz-content-sha256: UNSIGNED-PAYLOAD" \
        -o "$file.part" "${R2_ENDPOINT%/}/$R2_BUCKET/modelle/$1/$2" || fail "R2 did not send $2."
  fi
  echo "$3  $file.part" | sha256sum -c --quiet - || { rm -f "$file.part"; fail "$2 is damaged. Restart the pod."; }
  mv "$file.part" "$file"
}

# The small, private file first: a wrong key shows at once. The big ones load side by side.
get loras persona_g4_000001600.safetensors 730dbbff0d2399cf7861073cc5176f18f598fdc08a55b4c6cd65b57105ccee10
get vae qwen_image_vae.safetensors a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f
get diffusion_models krea2_turbo_int8_convrot.safetensors \
  8e4eeda70dd5037ab1ba2bef6b417f9f901e26093117cf397f741fc1fdaaf3f1 & A=$!
get text_encoders qwen3vl_4b_fp8_scaled.safetensors \
  54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094 & B=$!
get text_encoders "$QWEN" b37cc29a3bb8e8c4dc09b19909919abd8016195af6ddaad99b0eae8e252b34f6 \
  "https://huggingface.co/beycanai/Qwen-LM/resolve/main/$QWEN" & C=$!
OK=1
for p in "$A" "$B" "$C"; do wait "$p" || OK=0; done
[ "$OK" = 1 ] || fail "not every model is there, see above."

# The label last, with the trigger word filled in, so BlockFlow shows it when everything is ready.
UD=$ROOT/user/default/blockflow
mkdir -p "$UD"
curl -fsSL --retry 5 "https://raw.githubusercontent.com/PatSchCode/Blockflow-Studio/${BF_REF:-main}/pods/persona/blockflow/persona-krea.json" |
  sed "s/PERSONA_TRIGGER/$PERSONA_TRIGGER/g" > "$UD/persona-krea.part" || fail "the BlockFlow label could not be loaded."
mv "$UD/persona-krea.part" "$UD/persona-krea.json"

# Ask ComfyUI itself whether it has every node and model of the label.
python3 - "$COMFY" "$UD/persona-krea.json" <<'PY' || fail "this ComfyUI can't run the label, see above."
import json
import sys
import urllib.request

with urllib.request.urlopen(sys.argv[1] + "/object_info", timeout=120) as reply:
    known = json.load(reply)
label = json.load(open(sys.argv[2], encoding="utf-8"))
missing = sorted({node["class_type"] for node in label["api"].values()} - set(known))
text = json.dumps(known)
missing += [model["name"] for model in label["models"] if json.dumps(model["name"]) not in text]
if missing:
    sys.exit("persona-setup: missing in ComfyUI: " + ", ".join(missing))
PY
say "done. Refresh the workflows in BlockFlow and choose \"Persona photo series + prompt generator\"."
