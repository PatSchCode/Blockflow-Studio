#!/usr/bin/env bash
# Prepares a HearmemanAI "One Click ComfyUI - All Image Models" pod for BlockFlow: Realism MOSS,
# the Zip Cuffs LoRA, the Qwen3-VL 8B prompt generator and the BlockFlow label "MOSS Realism".
# Template settings: DOWNLOAD_MOSS=true and civitai_token. Several other models are on by default, so set
# DOWNLOAD_QWEN_IMAGE_EDIT, DOWNLOAD_Z_IMAGE, download_krea2 and download_qwen_21 to false: they fill
# about 75 GB. 48 GB GPU, 80 GB of disk. Run once per new pod in a JupyterLab terminal:
#   curl -sL https://raw.githubusercontent.com/PatSchCode/Blockflow-Studio/main/pods/moss/blockflow-moss-setup.sh | bash
# Needs: bash, curl, sha256sum (all on the pod). Platform: RunPod pod (Linux) only.
# Safe to run again: files that are complete are kept, the label is replaced.
# Tested on an A40 on 24 Dec 2026: about 15 to 40 seconds per image at 1024x1536.
# BF_REF picks the branch the label comes from, default main.
set -euo pipefail

fail() { echo "ERROR: $*" >&2; exit 1; }

# Where ComfyUI lives on this pod: /workspace/ComfyUI with a volume, /ComfyUI without one.
ROOT=""
for d in /workspace/ComfyUI /ComfyUI; do
  if [ -d "$d/models" ] && [ -d "$d/user" ]; then ROOT=$d; break; fi
done
[ -n "$ROOT" ] || fail "ComfyUI was not found. Is the pod done booting?"
M=$ROOT/models
echo "ComfyUI: $ROOT"

# The three models below are about 16.5 GB. Files that are already there need no more room.
if [ ! -e "$M/text_encoders/Qwen3-VL-8B-Instruct-abliterated_int8_convrot.safetensors" ]; then
  FREE=$(df -Pk "$M" | awk 'NR == 2 { print int($4 / 1048576) }')
  [ "$FREE" -ge 18 ] || fail "Only $FREE GB of disk are free, 18 GB are needed. Delete models of other templates in $M."
fi

TOKEN=${civitai_token:-${CIVITAI_TOKEN:-}}

# folder, file, sha256, url, [civitai]. The token goes in a header that curl drops when it is
# redirected to another host; it is read from stdin, so it is not in the process list.
get() {
  local file=$M/$1/$2
  mkdir -p "$M/$1"
  if [ -e "$file" ]; then echo "ok    $1/$2"; return; fi
  echo "load  $1/$2"
  if [ "${5:-}" = civitai ]; then
    [ -n "$TOKEN" ] || fail "civitai_token is not set on this pod, and CivitAI needs it for $2."
    printf 'header = "Authorization: Bearer %s"\n' "$TOKEN" |
      curl -fL --retry 3 --progress-bar -K - -o "$file.part" "$4" || fail "CivitAI did not send $2. Check the token."
  else
    curl -fL --retry 3 --progress-bar -o "$file.part" "$4" || fail "$2 could not be loaded."
  fi
  echo "$3  $file.part" | sha256sum -c --quiet - || { rm -f "$file.part"; fail "$2 is damaged. Run the script again."; }
  mv "$file.part" "$file"
}

HF=https://huggingface.co
CIVITAI=https://civitai.com/api/download/models
get diffusion_models Realism_StableYogi_Moss_v1.5_INT8.safetensors \
  a59962ede4621a80d08c0557fd4d378be9977cca0579fb47a10201cdd19c53ca "$CIVITAI/3434061?fileId=3330643" civitai
get loras NC_pla5ticz1pcuff5-moss-base-v0.4.safetensors \
  050af2b5ed3b59ddb0305ae0f3eb56c92bdc4c78dc4e911b7385c3da6ed91708 "$CIVITAI/3427755?fileId=3323026" civitai
get text_encoders Qwen3-VL-8B-Instruct-abliterated_int8_convrot.safetensors \
  b37cc29a3bb8e8c4dc09b19909919abd8016195af6ddaad99b0eae8e252b34f6 \
  "$HF/beycanai/Qwen-LM/resolve/main/Qwen3-VL-8B-Instruct-abliterated_int8_convrot.safetensors"

UD=$ROOT/user/default/blockflow
mkdir -p "$UD"
RAW=https://raw.githubusercontent.com/PatSchCode/Blockflow-Studio/${BF_REF:-main}/pods/moss/blockflow
curl -sfL -o "$UD/moss-realism.json" "$RAW/moss-realism.json" || fail "The BlockFlow label could not be loaded."
echo "label $UD/moss-realism.json"

# Both come with the template (DOWNLOAD_MOSS=true) and may still be loading.
for f in text_encoders/qwen3.5_9b_int8_convrot.safetensors vae/flux2-vae.safetensors; do
  [ -e "$M/$f" ] || echo "WARNING: $f is missing. Is DOWNLOAD_MOSS=true set, and has the template finished loading?"
done
echo "Done. Refresh the workflows in BlockFlow and choose \"MOSS Realism + prompt generator\"."
