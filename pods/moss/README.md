# MOSS Realism from BlockFlow

For a pod with the template **One Click ComfyUI - All Image Models** (HearmemanAI), 48 GB GPU, at least 80 GB of disk.

1. Deploy with the variables `DOWNLOAD_MOSS=true` and `civitai_token`.
2. When the pod is done booting, run this in a JupyterLab terminal (port 8888):
   `curl -sL https://raw.githubusercontent.com/PatSchCode/Blockflow-Studio/main/pods/moss/blockflow-moss-setup.sh | bash`
3. In BlockFlow, paste the address of port 8188 into the Remote ComfyUI block, refresh the workflows and choose **MOSS Realism + prompt generator**.

The prompt field takes a short idea in German or English. Qwen3-VL 8B abliterated turns it into a full English prompt on the pod. With the prompt generator off, the text is used as it is; then start it with the trigger `pla5ticz1pcuff5` when the Zip Cuffs LoRA is on. "Prompt variant" writes another prompt for the same idea.

The script adds about 16.5 GB: Realism MOSS v1.5 INT8, the Zip Cuffs LoRA (default strength 0.7) and the prompt generator.

Status: checked against ComfyUI v0.48.0 (all nodes and inputs valid) and BlockFlow's own readiness check. Not yet run on a real pod, so image quality and speed are untested.
