#!/usr/bin/env bash
# Prepares a HearmemanAI MiniMax H3 pod for BlockFlow: H3 Image Edit, H3 Character Swap,
# image swap LoRA, Ref2V turbo and the Qwen3-VL 8B prompt helper.
# Run once per new pod in a JupyterLab terminal: bash blockflow-h3-setup.sh
set -u
# Where ComfyUI and its models live on this pod.
CN=$(find /workspace /ComfyUI -maxdepth 3 -type d -name custom_nodes 2>/dev/null | head -1)
TE=$(find /workspace /ComfyUI /hf_stage -name qwen3vl_32b_minimax_h3_int8_convrot.safetensors 2>/dev/null | head -1)
M=$(dirname "$(dirname "$TE")")
echo "custom_nodes: $CN"; echo "models: $M"
[ -n "$CN" ] && [ -n "$TE" ] || { echo "ComfyUI or the H3 models were not found. Is the pod done booting?"; exit 1; }

# 1. H3 Relay node pack (GPL-3.0), with its Python requirements.
if [ ! -d "$CN/h3-relay" ]; then git clone --depth=1 https://github.com/akatz-ai/h3-relay.git "$CN/h3-relay"; fi
PY=$(command -v python3); [ -x /opt/venv/bin/python ] && PY=/opt/venv/bin/python
[ -f "$CN/h3-relay/requirements.txt" ] && "$PY" -m pip install -q -r "$CN/h3-relay/requirements.txt"

# 2. Models the swap needs and the template does not bring. Skipped when already there.
get() {  # folder, file, url
  mkdir -p "$M/$1"
  if [ -e "$M/$1/$2" ]; then echo "ok    $1/$2"; else echo "load  $1/$2"; wget -q --show-progress -O "$M/$1/$2" "$3"; fi
}
HF=https://huggingface.co
get loras h3_character_swap_v1.5.safetensors "$HF/akatz-ai/MiniMax-H3-Character-Swap-LoRA/resolve/main/h3_character_swap_v1.5.safetensors"
get loras minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors "$HF/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
get checkpoints sam3.1_multiplex_fp16.safetensors "$HF/Comfy-Org/sam3.1/resolve/main/checkpoints/sam3.1_multiplex_fp16.safetensors"
get vae minimax_h3_video_vae_int8_convrot.safetensors "$HF/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors"
get vae minimax_h3_audio_vae_fp32.safetensors "$HF/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors"
get diffusion_models minimax_h3_ref2va_pruned_int8_convrot.safetensors "$HF/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"

get vae minimax_h3_image_vae_fp16.safetensors "$HF/Comfy-Org/MiniMax-H3-Image/resolve/main/vae/minimax_h3_image_vae_fp16.safetensors"

# Test pod "BlockFlow H3": image swap LoRA, Ref2V turbo, and the prompt helper (Qwen3-VL 8B abliterated).
get loras h3_image_character_swap_v1.safetensors "$HF/akatz-ai/MiniMax-H3-Image-Character-Swap-LoRA/resolve/main/h3_image_character_swap_v1.safetensors"
get loras minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors "$HF/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
get text_encoders Qwen3-VL-8B-Instruct-abliterated_int8_convrot.safetensors "$HF/beycanai/Qwen-LM/resolve/main/Qwen3-VL-8B-Instruct-abliterated_int8_convrot.safetensors"

# 3. The BlockFlow labels, outside the minimax folder the template replaces at every start.
UD=$(dirname "$CN")/user/default/blockflow; mkdir -p "$UD"; echo "labels: $UD"
cat > "$UD/h3-image-edit.json" <<'BFLABEL'
{"schema":1,"id":"h3-image-edit","version":1,"title":"MiniMax H3 Image Edit","api":{"1":{"class_type":"UNETLoader","inputs":{"unet_name":"minimax_h3_image_pruned_int8_convrot.safetensors","weight_dtype":"default"},"_meta":{"title":"H3 Image model"}},"2":{"class_type":"CLIPLoader","inputs":{"clip_name":"qwen3vl_32b_minimax_h3_int8_convrot.safetensors","type":"minimax","device":"default"},"_meta":{"title":"Text encoder"}},"3":{"class_type":"VAELoader","inputs":{"vae_name":"minimax_h3_image_vae_fp16.safetensors"},"_meta":{"title":"H3 Image VAE"}},"4":{"class_type":"LoadImage","inputs":{"image":"input.png"},"_meta":{"title":"Start image"}},"5":{"class_type":"Power Lora Loader (rgthree)","inputs":{"model":["1",0],"➕ Add Lora":""},"_meta":{"title":"LoRAs"}},"6":{"class_type":"MiniMaxH3ImageConditioning","inputs":{"clip":["2",0],"vae":["3",0],"prompt":"Edit <Picture 1>.","width":0,"height":0,"images.image_1":["4",0]},"_meta":{"title":"Prompt"}},"7":{"class_type":"ConditioningZeroOut","inputs":{"conditioning":["6",0]}},"8":{"class_type":"KSampler","inputs":{"model":["5",0],"seed":1,"steps":6,"cfg":1,"sampler_name":"euler","scheduler":"simple","positive":["6",0],"negative":["7",0],"latent_image":["6",1],"denoise":1},"_meta":{"title":"Sampler"}},"9":{"class_type":"VAEDecode","inputs":{"samples":["8",0],"vae":["3",0]}},"10":{"class_type":"SaveImage","inputs":{"filename_prefix":"blockflow/h3-image-edit","images":["9",0]}}},"inputs":[{"name":"prompt","kind":"text","node":"6","input":"prompt","min":1,"max":1},{"name":"image","kind":"image","node":"4","input":"image","min":1,"max":1,"mention":"<Picture 1>"}],"controls":[{"name":"steps","type":"integer","label":"Steps","node":"8","input":"steps","min":1,"max":30,"default":6},{"name":"seed","type":"seed","label":"Seed","node":"8","input":"seed","min":0,"max":4294967295}],"output":{"kind":"image","node":"10"},"stages":{"6":"Reading the image","8":"Sampling","10":"Saving image"},"models":[{"folder":"diffusion_models","name":"minimax_h3_image_pruned_int8_convrot.safetensors"},{"folder":"text_encoders","name":"qwen3vl_32b_minimax_h3_int8_convrot.safetensors"},{"folder":"vae","name":"minimax_h3_image_vae_fp16.safetensors"}],"loras":{"node":"5","max":4,"strength":{"min":-2,"max":2,"step":0.05,"default":1}}}
BFLABEL
cat > "$UD/h3-character-swap.json" <<'BFLABEL'
{
  "schema": 1,
  "id": "h3-character-swap",
  "version": 1,
  "title": "MiniMax H3 Character Swap (Video)",
  "api": {
    "model": {
      "class_type": "UNETLoader",
      "inputs": {
        "unet_name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "weight_dtype": "default"
      },
      "_meta": {
        "title": "UNETLoader"
      }
    },
    "shift": {
      "class_type": "MiniMaxH3SigmaShift",
      "inputs": {
        "model": [
          "model",
          0
        ],
        "shift_video": 12.0,
        "shift_audio": 3.0
      },
      "_meta": {
        "title": "MiniMaxH3SigmaShift"
      }
    },
    "attention": {
      "class_type": "ModelAttentionBackend",
      "inputs": {
        "model": [
          "shift",
          0
        ],
        "attention": "comfy kitchen attention"
      },
      "_meta": {
        "title": "ModelAttentionBackend"
      }
    },
    "text": {
      "class_type": "CLIPLoader",
      "inputs": {
        "clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "type": "minimax",
        "device": "default"
      },
      "_meta": {
        "title": "CLIPLoader"
      }
    },
    "text_device": {
      "class_type": "SelectCLIPDevice",
      "inputs": {
        "clip": [
          "text",
          0
        ],
        "device": "gpu:0"
      },
      "_meta": {
        "title": "SelectCLIPDevice"
      }
    },
    "text_memory": {
      "class_type": "H3RelayTextMemory",
      "inputs": {
        "clip": [
          "text_device",
          0
        ]
      },
      "_meta": {
        "title": "H3RelayTextMemory"
      }
    },
    "video_vae": {
      "class_type": "VAELoader",
      "inputs": {
        "vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"
      },
      "_meta": {
        "title": "VAELoader"
      }
    },
    "audio_vae": {
      "class_type": "VAELoader",
      "inputs": {
        "vae_name": "minimax_h3_audio_vae_fp32.safetensors"
      },
      "_meta": {
        "title": "VAELoader"
      }
    },
    "turbo": {
      "class_type": "LoraLoaderModelOnly",
      "inputs": {
        "model": [
          "attention",
          0
        ],
        "lora_name": "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
        "strength_model": 1.0
      },
      "_meta": {
        "title": "LoraLoaderModelOnly"
      }
    },
    "adapter": {
      "class_type": "LoraLoaderModelOnly",
      "inputs": {
        "model": [
          "turbo",
          0
        ],
        "lora_name": "h3_character_swap_v1.5.safetensors",
        "strength_model": 1.0
      },
      "_meta": {
        "title": "LoraLoaderModelOnly"
      }
    },
    "source": {
      "class_type": "LoadVideo",
      "inputs": {
        "file": "source.mp4"
      },
      "_meta": {
        "title": "LoadVideo"
      }
    },
    "prepare": {
      "class_type": "H3RelayPrepareSource",
      "inputs": {
        "video": [
          "source",
          0
        ],
        "resolution": "768",
        "duration_seconds": 0.0,
        "missing_audio": "silence"
      },
      "_meta": {
        "title": "H3RelayPrepareSource"
      }
    },
    "dimensions": {
      "class_type": "GetImageSize",
      "inputs": {
        "image": [
          "prepare",
          0
        ]
      },
      "_meta": {
        "title": "GetImageSize"
      }
    },
    "reference": {
      "class_type": "LoadImage",
      "inputs": {
        "image": "reference.png"
      },
      "_meta": {
        "title": "LoadImage"
      }
    },
    "sam": {
      "class_type": "CheckpointLoaderSimple",
      "inputs": {
        "ckpt_name": "sam3.1_multiplex_fp16.safetensors"
      },
      "_meta": {
        "title": "CheckpointLoaderSimple"
      }
    },
    "subject": {
      "class_type": "CLIPTextEncode",
      "inputs": {
        "clip": [
          "sam",
          1
        ],
        "text": "person"
      },
      "_meta": {
        "title": "CLIPTextEncode"
      }
    },
    "first_frame": {
      "class_type": "ImageFromBatch",
      "inputs": {
        "image": [
          "prepare",
          0
        ],
        "batch_index": 0,
        "length": 1
      },
      "_meta": {
        "title": "ImageFromBatch"
      }
    },
    "detect": {
      "class_type": "SAM3_Detect",
      "inputs": {
        "model": [
          "sam",
          0
        ],
        "image": [
          "first_frame",
          0
        ],
        "conditioning": [
          "subject",
          0
        ],
        "threshold": 0.35,
        "refine_iterations": 2,
        "individual_masks": true
      },
      "_meta": {
        "title": "SAM3_Detect"
      }
    },
    "select": {
      "class_type": "H3RelaySelectMask",
      "inputs": {
        "masks": [
          "detect",
          0
        ],
        "selection": "largest",
        "index": 0
      },
      "_meta": {
        "title": "H3RelaySelectMask"
      }
    },
    "track": {
      "class_type": "SAM3_VideoTrack",
      "inputs": {
        "model": [
          "sam",
          0
        ],
        "images": [
          "prepare",
          0
        ],
        "initial_mask": [
          "select",
          0
        ],
        "conditioning": [
          "subject",
          0
        ],
        "detection_threshold": 0.5,
        "max_objects": 1,
        "detect_interval": 1
      },
      "_meta": {
        "title": "SAM3_VideoTrack"
      }
    },
    "mask": {
      "class_type": "SAM3_TrackToMask",
      "inputs": {
        "track_data": [
          "track",
          0
        ],
        "object_indices": ""
      },
      "_meta": {
        "title": "SAM3_TrackToMask"
      }
    },
    "recover": {
      "class_type": "H3RelayRecoverMasks",
      "inputs": {
        "masks": [
          "mask",
          0
        ],
        "images": [
          "prepare",
          0
        ],
        "source_frames": [
          "prepare",
          5
        ],
        "model": [
          "sam",
          0
        ],
        "conditioning": [
          "subject",
          0
        ],
        "selection": [
          "select",
          1
        ],
        "recover_empty_frames": true
      },
      "_meta": {
        "title": "H3RelayRecoverMasks"
      }
    },
    "expand_mask": {
      "class_type": "H3RelayExpandMask",
      "inputs": {
        "masks": [
          "recover",
          0
        ],
        "images": [
          "prepare",
          0
        ],
        "source_frames": [
          "prepare",
          5
        ],
        "expansion_px": 64
      },
      "_meta": {
        "title": "H3RelayExpandMask"
      }
    },
    "mask_preview": {
      "class_type": "PreviewImage",
      "inputs": {
        "images": [
          "expand_mask",
          1
        ]
      },
      "_meta": {
        "title": "PreviewImage"
      }
    },
    "plan": {
      "class_type": "H3RelayWindowPlan",
      "inputs": {
        "source_frames": [
          "prepare",
          5
        ],
        "window_frames": "124",
        "history_frames": "18",
        "seed": 904239,
        "schedule": "adaptive",
        "seed_mode": "fixed",
        "seed_overrides": "{}"
      },
      "_meta": {
        "title": "Plan source-aligned windows"
      }
    },
    "start": {
      "class_type": "StartLoop",
      "inputs": {
        "mode": "simple",
        "mode.num_iterations": [
          "plan",
          2
        ],
        "cache_iterations": false
      },
      "_meta": {
        "title": "Native loop · one H3 window"
      }
    },
    "window": {
      "class_type": "H3RelayWindowInputs",
      "inputs": {
        "source": [
          "prepare",
          0
        ],
        "window": [
          "plan",
          3
        ],
        "iteration_index": [
          "start",
          0
        ],
        "previous": [
          "start",
          4
        ],
        "reference_history": true,
        "fps": 24.0,
        "resize_anchor": true,
        "history_audio_mode": "source",
        "source_audio": [
          "prepare",
          1
        ],
        "mask": [
          "expand_mask",
          0
        ]
      },
      "_meta": {
        "title": "H3RelayWindowInputs"
      }
    },
    "reference_conditioning": {
      "class_type": "MiniMaxH3ReferenceToVideo",
      "inputs": {
        "clip": [
          "text_memory",
          0
        ],
        "prompt": "Replace the selected person with the reference character. Preserve source performance, scene and audio timing.",
        "width": [
          "dimensions",
          0
        ],
        "height": [
          "dimensions",
          1
        ],
        "length": [
          "window",
          8
        ],
        "ref_image_size": "match",
        "ref_videos.ref_video_0": [
          "window",
          5
        ],
        "ref_images.ref_image_0": [
          "reference",
          0
        ],
        "vae": [
          "video_vae",
          0
        ],
        "audio_vae": [
          "audio_vae",
          0
        ],
        "ref_audios.ref_audio_0": [
          "window",
          6
        ]
      },
      "_meta": {
        "title": "Native H3 reference conditioning"
      }
    },
    "history": {
      "class_type": "H3RelayApplyHistory",
      "inputs": {
        "positive": [
          "reference_conditioning",
          0
        ],
        "latent": [
          "reference_conditioning",
          1
        ],
        "vae": [
          "video_vae",
          0
        ],
        "audio_vae": [
          "audio_vae",
          0
        ],
        "frames": [
          "window",
          3
        ],
        "history_frames": [
          "window",
          7
        ],
        "first_frame_guide": false,
        "target_audio_guide": true,
        "audio": [
          "window",
          4
        ]
      },
      "_meta": {
        "title": "H3RelayApplyHistory"
      }
    },
    "encode_source": {
      "class_type": "VAEEncode",
      "inputs": {
        "pixels": [
          "window",
          0
        ],
        "vae": [
          "video_vae",
          0
        ]
      },
      "_meta": {
        "title": "VAEEncode"
      }
    },
    "edit_mask": {
      "class_type": "H3RelayApplyEditMask",
      "inputs": {
        "latent": [
          "history",
          1
        ],
        "source_latent": [
          "encode_source",
          0
        ],
        "mask": [
          "window",
          1
        ]
      },
      "_meta": {
        "title": "H3RelayApplyEditMask"
      }
    },
    "guide": {
      "class_type": "MiniMaxH3AddGuide",
      "inputs": {
        "positive": [
          "history",
          0
        ],
        "latent": [
          "edit_mask",
          0
        ],
        "frame_idx": 0,
        "audio_vae": [
          "audio_vae",
          0
        ],
        "audio": [
          "window",
          2
        ]
      },
      "_meta": {
        "title": "Native target guide"
      }
    },
    "sampling_memory": {
      "class_type": "H3RelaySamplingMemory",
      "inputs": {
        "model": [
          "loras",
          0
        ],
        "latent": [
          "edit_mask",
          0
        ],
        "conditioning": [
          "guide",
          0
        ],
        "activation_memory_gib": 17.0
      },
      "_meta": {
        "title": "H3RelaySamplingMemory"
      }
    },
    "noise": {
      "class_type": "RandomNoise",
      "inputs": {
        "noise_seed": [
          "window",
          10
        ]
      },
      "_meta": {
        "title": "RandomNoise"
      }
    },
    "guider": {
      "class_type": "CFGGuider",
      "inputs": {
        "model": [
          "sampling_memory",
          0
        ],
        "positive": [
          "guide",
          0
        ],
        "negative": [
          "guide",
          0
        ],
        "cfg": 1.0
      },
      "_meta": {
        "title": "CFGGuider"
      }
    },
    "sampler": {
      "class_type": "KSamplerSelect",
      "inputs": {
        "sampler_name": "er_sde"
      },
      "_meta": {
        "title": "KSamplerSelect"
      }
    },
    "schedule": {
      "class_type": "BasicScheduler",
      "inputs": {
        "model": [
          "loras",
          0
        ],
        "scheduler": "normal",
        "steps": 8,
        "denoise": 1.0
      },
      "_meta": {
        "title": "BasicScheduler"
      }
    },
    "sample": {
      "class_type": "SamplerCustomAdvanced",
      "inputs": {
        "noise": [
          "noise",
          0
        ],
        "guider": [
          "guider",
          0
        ],
        "sampler": [
          "sampler",
          0
        ],
        "sigmas": [
          "schedule",
          0
        ],
        "latent_image": [
          "edit_mask",
          0
        ]
      },
      "_meta": {
        "title": "SamplerCustomAdvanced"
      }
    },
    "separate": {
      "class_type": "LTXVSeparateAVLatent",
      "inputs": {
        "av_latent": [
          "sample",
          0
        ]
      },
      "_meta": {
        "title": "LTXVSeparateAVLatent"
      }
    },
    "decode": {
      "class_type": "VAEDecode",
      "inputs": {
        "samples": [
          "separate",
          0
        ],
        "vae": [
          "video_vae",
          0
        ]
      },
      "_meta": {
        "title": "VAEDecode"
      }
    },
    "append": {
      "class_type": "H3RelayAppendWindow",
      "inputs": {
        "frames": [
          "decode",
          0
        ],
        "window": [
          "window",
          12
        ],
        "previous": [
          "start",
          4
        ]
      },
      "_meta": {
        "title": "H3RelayAppendWindow"
      }
    },
    "end": {
      "class_type": "EndLoop",
      "inputs": {
        "output_value": [
          "append",
          0
        ],
        "next_iteration_value": [
          "append",
          0
        ],
        "accumulate": false
      },
      "_meta": {
        "title": "EndLoop"
      }
    },
    "finish": {
      "class_type": "H3RelayFinishWindows",
      "inputs": {
        "state": [
          "end",
          0
        ],
        "audio_mode": "source",
        "source_audio": [
          "prepare",
          1
        ]
      },
      "_meta": {
        "title": "H3RelayFinishWindows"
      }
    },
    "video": {
      "class_type": "CreateVideo",
      "inputs": {
        "images": [
          "finish",
          0
        ],
        "fps": [
          "finish",
          2
        ],
        "audio": [
          "finish",
          1
        ]
      },
      "_meta": {
        "title": "CreateVideo"
      }
    },
    "save": {
      "class_type": "SaveVideo",
      "inputs": {
        "video": [
          "video",
          0
        ],
        "filename_prefix": "h3-relay/character-swap",
        "format": "mp4",
        "format.codec": "h264",
        "format.codec.encoding": "re-encode",
        "format.codec.encoding.crf": 16
      },
      "_meta": {
        "title": "SaveVideo"
      }
    },
    "loras": {
      "class_type": "Power Lora Loader (rgthree)",
      "inputs": {
        "model": [
          "adapter",
          0
        ],
        "➕ Add Lora": ""
      },
      "_meta": {
        "title": "Extra LoRAs"
      }
    }
  },
  "inputs": [
    {
      "name": "prompt",
      "kind": "text",
      "node": "reference_conditioning",
      "input": "prompt",
      "min": 0,
      "max": 1
    },
    {
      "name": "image",
      "kind": "image",
      "node": "reference",
      "input": "image",
      "min": 1,
      "max": 1,
      "mention": "<Picture 1>"
    },
    {
      "name": "video",
      "kind": "video",
      "node": "source",
      "input": "file",
      "min": 1,
      "max": 1,
      "mention": "<Video 1>"
    }
  ],
  "controls": [
    {
      "name": "duration",
      "type": "integer",
      "label": "Max length (0 = whole clip)",
      "node": "prepare",
      "input": "duration_seconds",
      "min": 0,
      "max": 600,
      "default": 0,
      "unit": "s"
    },
    {
      "name": "seed",
      "type": "seed",
      "label": "Seed",
      "node": "plan",
      "input": "seed",
      "min": 0,
      "max": 4294967295
    }
  ],
  "output": {
    "kind": "video",
    "node": "save"
  },
  "stages": {
    "prepare": "Preparing the video",
    "detect": "Finding the person",
    "track": "Tracking the person",
    "sample": "Sampling",
    "finish": "Joining the windows",
    "save": "Saving video"
  },
  "models": [
    {
      "folder": "diffusion_models",
      "name": "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
    },
    {
      "folder": "text_encoders",
      "name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    },
    {
      "folder": "vae",
      "name": "minimax_h3_video_vae_int8_convrot.safetensors"
    },
    {
      "folder": "vae",
      "name": "minimax_h3_audio_vae_fp32.safetensors"
    },
    {
      "folder": "loras",
      "name": "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"
    },
    {
      "folder": "loras",
      "name": "h3_character_swap_v1.5.safetensors"
    },
    {
      "folder": "checkpoints",
      "name": "sam3.1_multiplex_fp16.safetensors"
    }
  ],
  "loras": {
    "node": "loras",
    "max": 2,
    "strength": {
      "min": -2,
      "max": 2,
      "step": 0.05,
      "default": 1
    }
  }
}
BFLABEL

# 3b. H3 Image workflows (character swap, with and without prompt helper). BF_REF picks the branch, default main.
WF=$(dirname "$CN")/user/default/workflows/"MiniMax H3 Image"; mkdir -p "$WF"
RAW=https://raw.githubusercontent.com/PatSchCode/Blockflow-Studio/${BF_REF:-main}/pods/h3/workflows
for n in "MiniMax H3 Image - Character Swap" "MiniMax H3 Image - Character Swap + Prompt-Helper"; do
  curl -sfL -o "$WF/$n.json" "$RAW/$(echo "$n" | sed 's/ /%20/g; s/+/%2B/g').json" && echo "wf    $n" || echo "wf    FAILED $n"
done

# 4. Restart ComfyUI through ComfyUI-Manager so it loads H3 Relay.
echo "Restarting ComfyUI..."
curl -s -m 10 http://127.0.0.1:8188/api/manager/reboot >/dev/null 2>&1 || curl -s -m 10 http://127.0.0.1:8188/manager/reboot >/dev/null 2>&1
echo "Done. Wait about a minute, then refresh the workflows in BlockFlow."
echo "If BlockFlow still lists H3 Relay nodes as missing, restart ComfyUI in the Manager by hand."
