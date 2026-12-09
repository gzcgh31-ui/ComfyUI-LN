# LN-Image Compare

Drag the divider inside the node to compare two images at the same position.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Image A` | IMAGE | – | **Required**. Image shown on the left of the divider; only the first image of a batch is compared. |
| `Image B` | IMAGE | – | **Required**. Image shown on the right of the divider; only the first image of a batch is compared. Different sizes are scaled and centered with padding to match image A, without cropping. |

## Notes

- Only the first image of each batch is compared.
- Image B is scaled to fit image A's canvas and centered with padding; no content is cropped. Transparent pixels are composited over a checkerboard.
- Previews are capped at a 2048px long edge and saved to the temp folder; inputs are never modified.
- If execution fails, the node shows a hint to check the ComfyUI console log instead of keeping a stale preview.
