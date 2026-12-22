# SimpleSegDetector LN

Simple Seg detection: the bbox detector produces SEGS first, then masks are refined by what is connected — a SAM model refines masks per box, otherwise a segm detector refines them, and when bbox and segm come from the same segm model the segm result is used directly. Outputs SEGS, a combined mask, a mask batch and a mask list (one full-image mask per target, processed one by one downstream). Image batches are not supported.

## Inputs

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `bbox_detector` | BBOX_DETECTOR | — | **Required**. Bbox detector from DetectorLoader LN. |
| `image` | IMAGE | — | **Required**. Image to detect in. Batches are rejected. |
| `bbox_threshold` | FLOAT | `0.5` | **Required**. Confidence floor for bbox detection. 0.3-0.5 is typical for faces/people. |
| `bbox_dilation` | INT | `0` | **Required**. Dilation (positive) or erosion (negative) of the bbox-stage rectangle masks, square kernel (each side grows by about half the value). |
| `crop_factor` | FLOAT | `3.0` | **Required**. Crop region size relative to the detection box (3.0 = 3x box width/height, centered, clamped into the image). Detailer nodes crop with this region. |
| `drop_size` | INT | `10` | **Required**. Boxes whose width or height is not larger than this are dropped. |
| `sub_threshold` | FLOAT | `0.5` | **Required**. Second-stage threshold: SAM mask score floor (falls back to the best mask), or segm detection confidence. |
| `sub_dilation` | INT | `0` | **Required**. Second-stage mask dilation/erosion. |
| `sub_bbox_expansion` | INT | `0` | **Required**. SAM path only: expands the prompt box by this many pixels per side. |
| `sam_mask_hint_threshold` | FLOAT | `0.7` | **Required**. The SAM hint here is fixed to center point plus box, so it currently has no effect. |
| `post_dilation` | INT | `0` | Final dilation/erosion applied to each SEG mask inside its crop region. |
| `sam_model_opt` | SAM_MODEL | — | Optional SAM model from SamLoader LN. When connected, SAM refines the masks (takes priority over the segm detector). |
| `segm_detector_opt` | SEGM_DETECTOR | — | Optional segm detector from DetectorLoader LN. Refines masks when no SAM is connected; used directly when it shares the bbox detector's model. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `segs` | SEGS | Detections (cropped image/mask, confidence, crop region, bbox, label). |
| `combined_mask` | MASK | All target masks combined into one full-image mask. |
| `mask_batch` | MASK | One full-image mask per target; empty batch when nothing is detected. |
| `mask_list` | MASK (list) | One full-image mask per target as a list; downstream nodes process them one by one. Empty list when nothing is detected. |

## Notes

- Refinement priority: SAM > segm refinement > bbox rectangles; same-model segm pairs use the segm result directly.
- SAM refinement: center point plus box prompt, result intersected with the original SEG masks.
- Dilation uses a square kernel: value N means kernel side N, growing each side by about N/2 pixels; negative erodes.
