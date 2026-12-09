# LN-Image Compare

Drag the divider inside the node to compare two images at the same position.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Image A` | IMAGE | – | Left side of the divider; first batch image only. **Required.** |
| `Image B` | IMAGE | – | Right side of the divider; first batch image only. Scaled and padded to image A without cropping. **Required.** |

## Notes

- Only the first image of each batch is compared.
- Image B is scaled to fit image A's canvas and centered with padding; no content is cropped. Transparent pixels are composited over a checkerboard.
- Previews are capped at a 2048px long edge and saved to the temp folder; inputs are never modified.
- If execution fails, the node shows a hint to check the ComfyUI console log instead of keeping a stale preview.
