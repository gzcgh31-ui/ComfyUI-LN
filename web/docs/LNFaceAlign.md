# LN-Face Align

Aligns the face in the target image to the face in a reference image (or a standard face template): position, size and angle. Uses the MediaPipe 478-point face mesh contour when available (scale from contour area, position from the contour bounding-box center, angle from the median tilt of symmetric point pairs); template mode fits eyes, nose tip and mouth corners. Falls back to dlib 5-point weighted fitting when MediaPipe is unavailable. Resampling is anti-aliased, so downscaled edges stay smooth, and the face is never mirrored. With a reference image the output matches its size and the face overlaps the reference face; without one it outputs a square template-aligned image (ID photos, face-swap preprocessing). Frames without a detected face are only fitted to the output size. Requires the mediapipe and dlib packages (pip install mediapipe dlib-bin).

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Target Image` | IMAGE | – | **Required**. The picture whose face should be aligned; batches are aligned frame by frame. |
| `Reference Image` | IMAGE (optional) | – | Alignment target: output size and face position/size/angle match the reference. Only the first frame is used. Leave empty for template alignment. |
| `Align Size` | INT | 512 | **Required**. Output square side in pixels when no reference is connected; ignored when a reference is connected. |
| `Face Selection` | COMBO | Largest Face | **Required**. With several faces, which one to align: Largest Face takes the biggest; Nearest Center takes the face whose center is closest to the frame center. Applies to target and reference. |
| `Fill Mode` | COMBO | Edge Replicate | **Required**. How exposed areas are filled: Edge Replicate stretches edge pixels; Border Color uses the target image's average border color; Custom Color uses the color below. |
| `Custom Fill Color` | STRING | `#000000` | **Required**. Color in #RRGGBB format; only used when Fill Mode is Custom Color. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `Aligned Image` | IMAGE | The aligned image; reference size with a reference, otherwise an Align Size square. |
| `Scale` | FLOAT (list) | Scale applied per frame; 1 for frames without a face. |
| `Angle` | FLOAT (list) | Rotation applied per frame in degrees (counterclockwise on screen); 0 for frames without a face. |

## Notes

- The transform is a weighted least-squares similarity from the eyes and nose tip (eyes weighted higher), applied in one pass: a nose tip off the midline is normal anatomy, and the weighting keeps the eye line level and eye positions accurate instead of letting the nose tilt them; the transform is always a true rotation, never a mirror flip.
- Resampling is anti-aliased (pre-downscale plus supersampled area averaging), so downscaling large photos to 512 keeps hair, glasses and image borders free of jagged edges.
- Landmarks are refined: after detection the face region is re-detected on an upscaled crop, reducing detector-box jitter for steadier placement.
- Sideways and upside-down faces align too: detection searches four orientations and maps landmarks back to original coordinates before solving the transform.
- Only the first reference frame is used; a reference without a detectable face raises a clear error instead of silently degrading — use a reference with a clear frontal face or disconnect it for template mode.
- A target frame without a face is left untransformed and only center-fitted to the output size (crop/pad), with scale 1 and angle 0; batch output sizes stay uniform.
- Alpha is preserved throughout (premultiplied transform); solid fills are opaque.
- Detection prefers the MediaPipe 478-point face mesh: reference mode takes scale from contour area, position from the contour bounding-box center and angle from the median tilt of symmetric point pairs; template mode fits eyes, nose tip and mouth corners. When MediaPipe is unavailable (not installed or its model failed to download) it falls back to dlib 5-point weighted fitting.
- Requires mediapipe and dlib: `pip install mediapipe dlib-bin` on Windows, then restart ComfyUI. Both models are fetched into `models/` by install.py (or on first use) and then run offline; without either library only the face nodes error.
