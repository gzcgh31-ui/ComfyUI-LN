# ComfyUI-LN

A personal ComfyUI V3 multi-node pack. All nodes live under the `LN` root category.

中文说明见 [README_CN.md](README_CN.md)。

## Nodes

| Node | Category | Purpose |
| --- | --- | --- |
| LN-GPT Image 2 | `LN/API` | Generate/edit images through an OpenAI-compatible image service |
| LN-Image Compare | `LN/图像` | Draggable A/B divider comparison preview |
| LN-Multi Image Concat | `LN/图像` | Concatenate images horizontally, vertically, or in a grid; two-image split modes |
| LN-Face Rectify | `LN/图像` | Auto-straighten tilted/sideways face photos by the eye line |
| LN-Face Angle Restore | `LN/图像` | Rotate a rectified image back to its original angle (pairs with LN-Face Rectify) |
| LN-Face Align | `LN/图像` | Align a face to a reference face or a standard template (similarity transform) |
| LN-Remove Solid Background | `LN/图像` | Remove a solid-color background, outputs cutout, mask and inpaint mask |
| LN-Outpaint Board | `LN/图像` | Drag-to-edit outpaint region with ratio lock and size caps |
| LN-Image Title | `LN/文本` | Add title bars outside/inside the image |
| LN-Text Adder | `LN/文本` | Render text with fonts from the plugin `fonts/` folder |
| LN-Mask Crop | `LN/遮罩` | Crop to a mask region and pack a stitcher for paste-back |
| LN-Stitcher | `LN/遮罩` | Paste a repair back by mask or bounding box with feather/color match |
| LN-Mask Bounding Box | `LN/遮罩` | Mask bounding box with padding, blur and shape outputs |
| LN-Stitcher to Bounding Box | `LN/遮罩` | Convert a stitcher to its bounding box |
| LN-Mask Area Condition | `LN/遮罩` | Boolean conditions from mask area percentage |
| LN-Is Empty | `LN/工具` | Test whether any input is empty |
| LN-Random Seed | `LN/工具` | Random seed with fixed/randomize/increment modes |
| LN-Slider | `LN/工具` | Float slider value (step 0.05) |
| LN-Watermark | `LN/图像` | Text or image watermark with position, rotation, tiling and opacity |
| LN-DetectorLoader | `LN/检测分割` | YOLO detector loader (Impact-compatible BBOX/SEGM_DETECTOR) |
| LN-SamLoader | `LN/检测分割` | SAM model loader (SAM1/MobileSAM/SAM2/SAM3, Impact-compatible SAM_MODEL) |
| LN-SimpleSegDetector | `LN/检测分割` | Simple Seg detection (Impact SimpleDetector flow; SEGS + masks) |

| LN-Float Value | `LN/工具` | Float value with 0.01 step, unlimited range |
| LN-String Merge | `LN/文本` | Merge dynamic string inputs with a separator |
| LN-Image & Mask Preview | `LN/图像` | Composite mask over image with color picker, preview + output |
| LN-Mask Grow & Blur | `LN/遮罩` | Mask grow/shrink + blur via distance transform (KJ-compatible params) |
| LN-Preview Bridge (Image) | `LN/工具` | Edit mask over image in mask editor (Impact PreviewBridge behavior) |
| LN-Preview Bridge (Latent) | `LN/工具` | Edit mask over latent preview (Impact PreviewBridgeLatent behavior) |
| LN-Text Redraw | `LN/文本` | Redraw OCR text (`<ref>/<box>` relative coords) onto a clean background, with color sampling and slant estimation |
| LN-OCR Detect | `LN/文本` | Recognize text with positions via RapidOCR (PP-OCR, CPU); OCR text output connects directly to LN-Text Redraw, plus text mask, annotated image and plain text |
| LN-Detail Transfer | `LN/图像` | Transfer texture detail from a source image onto a target image (frequency-separation style, 11 blend modes, Easy-Use Image Detail Transfer behavior) |
| LN-Krea2 Edit Patch | `LN/工具` | Patch Krea 2 to consume reference latents from conditioning (ostris Krea 2 Ostris Edit Model Patch replica, incl. kv_cache mode for kv_cache-trained LoRAs) |

## Install

**ComfyUI-Manager (recommended):** open Manager → Install via Git URL → paste this repository's URL. Manager installs `requirements.txt` and runs `install.py` (downloads the face landmark model and the default Chinese font). Updates later are one click in Manager.

**Manual:** clone into `ComfyUI/custom_nodes/`, then install dependencies into ComfyUI's Python and run the install script:

```bash
git clone <this-repo-url> ComfyUI/custom_nodes/ComfyUI-LN
# use ComfyUI's own Python (Desktop: .venv/Scripts/python.exe, Portable: python_embeded/python.exe)
python -m pip install -r ComfyUI/custom_nodes/ComfyUI-LN/requirements.txt
python ComfyUI/custom_nodes/ComfyUI-LN/install.py
```

Restart ComfyUI after installing.

## Dependencies

Only packages ComfyUI does not bundle are declared (loose lower bounds, no upper bounds):

- `mediapipe>=0.10.0` (face nodes only; lazily imported — without it only the face nodes error, with install instructions)
- `ultralytics>=8.3.162` (detector loader only)
- `segment-anything>=1.0` (SAM loader only; MobileSAM also uses kornia, which ComfyUI bundles)
- ComfyUI-bundled packages (scipy, kornia, torch, numpy, Pillow, aiohttp) are used but not declared.
- The MediaPipe FaceLandmarker model and the default font are downloaded by `install.py` (or on first use of a face node); they are not stored in this repository. Extra fonts: run `_download_fonts.py`, or drop font files into `fonts/` and restart.

## Notes

- **Model dropdown hover preview**: hovering a model name in any LoRA /
  Checkpoint / diffusion-model dropdown (including the stock LoraLoader,
  CheckpointLoaderSimple and UNETLoader) shows its preview image beside the
  list. Put the image next to the model file with the same name, e.g.
  `xxx.safetensors` + `xxx.png` or `xxx.preview.png`
  (png/jpg/jpeg/webp/gif; Civitai preview naming works as-is).
  No preview image, no popup. Same-named files across categories resolve in
  LoRA > Checkpoint > diffusion-model order. Toggle in Settings
  (LN 模型悬停预览, on by default).
- The GPT Image node calls an external OpenAI-compatible image service and may consume credits.
- Third-party attributions (rgthree-comfy seed code, MediaPipe model, fonts) are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Version history: [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).
