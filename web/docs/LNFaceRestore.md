# LN-Face Angle Restore

Pairs with LN-Face Rectify: connect the rectify node's Applied Angle output to this node's angle input and the straightened image rotates back to its original tilt (including 90° orientation fixes), handy when processing on the upright image and then pasting back at the original angle. The angle can also be typed manually; 0 passes the image through unchanged. Face Center mode requires the mediapipe package (pip install mediapipe).

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Image` | IMAGE | – | **Required**. The rectified (straightened) image; batches are restored frame by frame with their own angles, outputs aligned to the largest size. |
| `Applied Angle` | FLOAT | 0 | **Required**. The rotation angle applied during rectification, in degrees: connect LN-Face Rectify's Applied Angle output directly (batches map frame by frame), or type a single value broadcast to all frames. 0 passes the image through. |
| `Rotation Center` | COMBO | Face Center | **Required**. Face Center re-detects the eye midpoint on the current image as the rotation center (same as rectification; falls back to Image Center when no face is found); Image Center rotates around the frame center. Match the rectify node's setting. |
| `Edge Handling` | COMBO | Inscribed Crop | **Required**. How to treat the triangles the reverse rotation exposes: Inscribed Crop cuts to the largest inscribed rectangle (no smear, smaller output); Edge Replicate keeps the size and stretches edge pixels; Expand Canvas grows the canvas and keeps the whole picture. Pairing tip: Expand Canvas when rectifying plus Inscribed Crop when restoring keeps the whole picture at close to the original size (slightly off at large angles); corners already cropped away during rectification cannot come back. |
| `Face Selection` | COMBO | Largest Face | **Required**. Face Center mode only: with several faces, which face's eye midpoint is the rotation center — Largest Face takes the biggest, Nearest Center the one closest to the frame center. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `Restored Image` | IMAGE | The image rotated back to its original angle; frames with angle 0 are kept as-is. Batch outputs are padded to the largest frame size. |

## Notes

- The reverse rotation undoes the rectification in reverse order (fine angle first, then the 90° orientation step), so sideways and upside-down originals come back correctly.
- For a lossless round trip, rectify with Expand Canvas and restore with Inscribed Crop (whole picture kept, size close to the original); if rectification used Inscribed Crop, the cropped corners are gone and restoring only brings back the angle, with triangles at the edges.
- Alpha is preserved the same way as in LN-Face Rectify; frames with angle 0 are returned pixel-exact.
- Face Center mode needs mediapipe: `pip install mediapipe`, then restart ComfyUI. Image Center mode works without it.
