# ComfyUI-LN

A personal ComfyUI V3 multi-node pack. All nodes live under the `LN` root category.

中文说明见 [README_CN.md](README_CN.md)。

## Nodes

| Node | Category | Purpose |
| --- | --- | --- |
| GPT Image 2 LN | `LN/API` | Generate/edit images through an OpenAI-compatible image service |
| Image Compare LN | `LN/图像` | Draggable A/B divider comparison preview |
| Multi Image Concat LN | `LN/图像` | Concatenate images horizontally, vertically, or in a grid; two-image split modes |
| Face Rectify LN | `LN/图像` | Auto-straighten tilted/sideways face photos by the eye line |
| Face Angle Restore LN | `LN/图像` | Rotate a rectified image back to its original angle (pairs with Face Rectify LN) |
| Face Align LN | `LN/图像` | Align a face to a reference face or a standard template (similarity transform) |
| Remove Solid Background LN | `LN/图像` | Remove a solid-color background, outputs cutout, mask and inpaint mask |
| Outpaint Board LN | `LN/图像` | Drag-to-edit outpaint region with ratio lock and size caps |
| Image Title LN | `LN/文本` | Add title bars outside/inside the image |
| Text Adder LN | `LN/文本` | Render text with fonts from the plugin `fonts/` folder |
| Mask Crop LN | `LN/遮罩` | Crop to a mask region and pack a stitcher for paste-back |
| Stitcher LN | `LN/遮罩` | Paste a repair back by mask or bounding box with feather/color match |
| Mask Bounding Box LN | `LN/遮罩` | Mask bounding box with padding, blur and shape outputs |
| Stitcher LN to Bounding Box | `LN/遮罩` | Convert a stitcher to its bounding box |
| Mask Area Condition LN | `LN/遮罩` | Boolean conditions from mask area percentage |
| Is Empty LN | `LN/工具` | Test whether any input is empty |
| Random Seed LN | `LN/工具` | Random seed with fixed/randomize/increment modes |
| Slider LN | `LN/工具` | Float slider value (step 0.05) |
| Watermark LN | `LN/图像` | Text or image watermark with position, rotation, tiling and opacity |
| DetectorLoader LN | `LN/检测分割` | YOLO detector loader (BBOX/SEGM_DETECTOR) |
| SamLoader LN | `LN/检测分割` | SAM model loader (SAM1/MobileSAM/SAM2/SAM3, SAM_MODEL) |
| SimpleSegDetector LN | `LN/检测分割` | Simple Seg detection (SEGS + masks) |

| Float Value LN | `LN/工具` | Float value with 0.01 step, unlimited range |
| String Merge LN | `LN/文本` | Merge dynamic string inputs with a separator |
| Image & Mask Preview LN | `LN/图像` | Composite mask over image with color picker, preview + output |
| Mask Grow & Blur LN | `LN/遮罩` | Mask grow/shrink + blur via distance transform (KJ-compatible params) |
| Preview Bridge (Image) LN | `LN/工具` | Edit mask over image in mask editor |
| Preview Bridge (Latent) LN | `LN/工具` | Edit mask over latent preview |
| Text Redraw LN | `LN/文本` | Redraw OCR text (`<ref>/<box>` relative coords) onto a clean background, with color sampling and slant estimation |
| OCR Detect LN | `LN/文本` | Recognize text with positions via RapidOCR (PP-OCR, CPU); OCR text output connects directly to Text Redraw LN, plus text mask, annotated image and plain text |
| Detail Transfer LN | `LN/图像` | Transfer texture detail from a source image onto a target image (frequency-separation style, 11 blend modes) |
| Set LN / Get LN | `LN/工具` | Hide wires by name: frontend virtual nodes, Get resolves to the Set source at queue time; right-click menu, convert outputs to Set/Get, cross-subgraph |
| Preview as Text LN | `LN/工具` | Show any input value as text in the node and output it as a string (official Preview as Text conversion) |
| Krea2 Edit Patch LN | `LN/工具` | Patch Krea 2 to consume reference latents from conditioning (incl. kv_cache mode for kv_cache-trained LoRAs) |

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
