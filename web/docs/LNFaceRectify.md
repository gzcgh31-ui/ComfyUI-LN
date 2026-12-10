# LN-Face Rectify

Detects a face and straightens the whole image: angle from the median tilt of symmetric landmark pairs in the MediaPipe 478-point mesh, with a 0/90/180/270 degree orientation search so sideways and upside-down photos are uprighted too; falls back to the dlib eye-line angle when MediaPipe is unavailable. Images without a detected face pass through unchanged. Requires the mediapipe and dlib packages (pip install mediapipe dlib-bin).

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Image` | IMAGE | – | **Required**. The picture to straighten; batches are detected and corrected frame by frame, outputs aligned to the largest size. |
| `Enable Fix` | BOOLEAN | on | **Required**. When off, returns the input image unchanged (Alpha included) without any processing. |
| `Rotation Center` | COMBO | Face Center | **Required**. Face Center rotates around the eye midpoint (face position unchanged); Image Center rotates around the frame center (overall composition unchanged). |
| `Edge Handling` | COMBO | Inscribed Crop | **Required**. How to treat the triangles rotation exposes: Inscribed Crop cuts to the exact largest inscribed rectangle (no smear, smaller output); Edge Replicate keeps the size and stretches edge pixels; Expand Canvas grows the canvas and keeps the whole picture. |
| `Face Selection` | COMBO | Largest Face | **Required**. With several faces, which one sets the angle: Largest Face takes the biggest; Nearest Center takes the face whose center is closest to the frame center. The image rotates once. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `Rectified Image` | IMAGE | The straightened image; frames without a face are kept as-is. Batch outputs are padded to the largest frame size. |
| `Applied Angle` | FLOAT (list) | Total rotation applied per frame in degrees (counterclockwise on screen, including 90° orientation fixes); 0 for frames without a face. |

## Notes

- Detection prefers the MediaPipe 478-point face mesh (angle = median tilt of symmetric point pairs); if that finds nothing, dlib's frontal detector searches four orientations and MediaPipe is retried on the uprighted frame; the dlib path retries once at 2x upscale for small faces. Models are fetched into `models/` by install.py (or on first use), then run fully offline.
- Requires mediapipe and dlib: `pip install mediapipe dlib-bin` on Windows, then restart ComfyUI. Without MediaPipe it falls back to dlib; without either only the face nodes error and the rest of the pack keeps working.
- 90°/270° uprighting swaps width and height; Inscribed Crop makes the output slightly smaller; differing batch sizes are padded to the largest, never cropped away.
- Alpha is preserved: rotation premultiplies Alpha and divides it back out, so hidden colors in transparent areas do not bleed into edges; frames without a face are returned pixel-exact.
- This node only rotates the whole image level; it does not scale or crop to the face. Pair it with crop nodes for template-style face alignment.
