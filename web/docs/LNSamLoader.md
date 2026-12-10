# LN-SamLoader

Loads a SAM (Segment Anything) model (same usage as Impact Pack's SAMLoader): models live in ComfyUI/models/sams. Supports SAM1 (vit_b/vit_l/vit_h by filename), MobileSAM, SAM2/SAM2.1 (needs the sam2 library) and SAM3 (filenames starting with sam3, needs a recent ComfyUI). The output uses Impact Pack's SAM_MODEL type and can feed Impact SAMDetector nodes. When the folder is empty, sam_vit_b (about 375MB) downloads on first run.

## Inputs

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `model_name` | COMBO | first | **Required**. SAM model file in ComfyUI/models/sams: filenames containing vit_h load as vit_h, vit_l as vit_l, others as vit_b; MobileSAM weights are detected by content; the 8 official sam2 filenames load as SAM2; filenames starting with sam3 load as SAM3 (also searched in models/checkpoints). Restart ComfyUI to refresh the list after adding models. |
| `device_mode` | COMBO | `AUTO` | **Required**. AUTO: moves the model to VRAM only while detecting, then releases it; Prefer GPU: keeps it on the GPU when possible; CPU: CPU only. SAM3 is placed by ComfyUI itself and ignores this setting. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `sam_model` | SAM_MODEL | SAM model for LN-SimpleSegDetector or Impact SAMDetector nodes. |

## Notes

- SAM2 needs the sam2 library (pip install git+https://github.com/facebookresearch/sam2.git); using a SAM2 model without it shows an install hint.
- SAM3 needs ComfyUI v0.21.0 or later.
- Requires segment-anything (declared in the plugin requirements); MobileSAM also needs kornia (bundled with ComfyUI).
