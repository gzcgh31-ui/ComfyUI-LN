# LN-DetectorLoader

Loads a YOLO detection model (same usage as Impact Pack's UltralyticsDetectorProvider): models live in ComfyUI/models/ultralytics/bbox (detection) or models/ultralytics/segm (segmentation). A bbox model outputs only a bbox detector; a segm model outputs both bbox and segm detectors sharing one model. Outputs use Impact Pack's BBOX_DETECTOR / SEGM_DETECTOR types and can feed Impact Detailer nodes. When the folders are empty, default models (face/hand/person) download on first run.

## Inputs

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `model_name` | COMBO | first | **Required**. YOLO model file: names starting with bbox/ are detection models (boxes only), segm/ are segmentation models (boxes plus pixel masks). Put model files in ComfyUI/models/ultralytics/bbox and models/ultralytics/segm and restart ComfyUI to refresh the list. Default models download on first run when the list is empty. |

## Outputs

| Output | Type | Description |
| --- | --- | --- |
| `bbox_detector` | BBOX_DETECTOR | Box detector producing SEGS with rectangle masks. |
| `segm_detector` | SEGM_DETECTOR | Segmentation detector producing SEGS with pixel masks. Placeholder (no detections) for bbox models. |

## Notes

- bbox/segm is decided by the folder prefix, same as Impact Subpack: put segmentation models in the segm folder to get a segm detector.
- Auto-downloaded defaults: bbox/face_yolov8m.pt, bbox/hand_yolov8s.pt, segm/person_yolov8m-seg.pt.
- Requires the ultralytics library (declared in the plugin requirements).
