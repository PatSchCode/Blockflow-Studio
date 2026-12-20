# H3 Image workflows for the test pod

The setup script copies these into `user/default/workflows/MiniMax H3 Image/`.

- **MiniMax H3 Image - Character Swap**: Comfy-Org template `image_minimax_h3_image_character_swap` (Picture 1 = scene, Picture 2 = character, swap LoRA `h3_image_character_swap_v1`, 1 MP, 6 steps, CFG 1).
- **MiniMax H3 Image - Character Swap + Prompt-Helper**: same graph, plus Qwen3-VL 8B abliterated (CLIPLoader, type `minimax`) in TextGenerateV2. The helper sees both pictures and writes the swap instruction: pose, framing and scene from Picture 1, identity and outfit from Picture 2.

Tested on 19/20 Dec 2026: 9 swaps across 3 scenes and 3 very different characters, all usable.

Open point (hair rule): in one case the helper described the hair of the person in Picture 1, and that hair stayed in the result (a bald man kept a ponytail). Planned fix: the system prompt should no longer describe the face and hair of the target in Picture 1, only position, clothing and action.
