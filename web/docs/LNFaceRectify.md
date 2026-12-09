# LN-Face Rectify

Detects a face and straightens the whole image: searches 0°/90°/180°/270° for the face orientation first (sideways and upside-down photos are uprighted too), then rotates precisely by the eye-line angle until the eyes are level. Frames without a detectable face pass through unchanged. Requires the dlib library (pip install dlib-bin). Dropdowns: Rotation Center "Face Center" rotates around the eye midpoint so the face stays in place, "Image Center" rotates around the frame center so composition stays put; Edge Handling "Inscribed Crop" cuts away the smeared triangles rotation exposes (exact inscribed rectangle), "Edge Replicate" keeps the original size and stretches edge pixels into the triangles, "Expand Canvas" grows the canvas to keep the whole picture; Face Selection "Largest Face" sets the angle from the biggest face, "Nearest Center" from the face closest to the frame center.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Image` | IMAGE | – | The picture to straighten; batches are detected and corrected frame by frame, outputs aligned to the largest size. |
| `Enable Fix` | BOOLEAN | on | When off, returns the input image unchanged (Alpha included) without any processing. |
| `Rotation Center` | COMBO | Face Center | Face Center rotates around the eye midpoint (face position unchanged); Image Center rotates around the frame center (overall composition unchanged). |
| `Edge Handling` | COMBO | Inscribed Crop | How to treat the triangles rotation exposes: Inscribed Crop cuts to the exact largest inscribed rectangle (no smear, smaller output); Edge Replicate keeps the size and stretches edge pixels; Expand Canvas grows the canvas and keeps the whole picture. |
| `Face Selection` | COMBO | Largest Face | With several faces, which one sets the angle: Largest Face takes the biggest; Nearest Center takes the face whose center is closest to the frame center. The image rotates once. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `Rectified Image` | IMAGE | The straightened image; frames without a face are kept as-is. Batch outputs are padded to the largest frame size. |
| `Applied Angle` | FLOAT (list) | Total rotation applied per frame in degrees (counterclockwise on screen, including 90° orientation fixes); 0 for frames without a face. |

## Notes

- Detection uses dlib's frontal face detector with the 5-point landmark model (`models/shape_predictor_5_face_landmarks.dat`, fetched by install.py or on first use, then fully offline); if no face is found in any orientation it retries once at 2x upscale for small faces.
- Requires dlib: `pip install dlib-bin` on Windows, `pip install dlib` elsewhere, then restart ComfyUI. Without it only this node errors; the rest of the pack keeps working.
- 90°/270° uprighting swaps width and height; Inscribed Crop makes the output slightly smaller; differing batch sizes are padded to the largest, never cropped away.
- Alpha is preserved: rotation premultiplies Alpha and divides it back out, so hidden colors in transparent areas do not bleed into edges; frames without a face are returned pixel-exact.
- This node only rotates the whole image level; it does not scale or crop to the face. Pair it with crop nodes for template-style face alignment.
