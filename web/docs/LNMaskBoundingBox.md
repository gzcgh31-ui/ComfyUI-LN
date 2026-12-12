# LN-Mask Bounding Box

Computes the bounding box of every non-zero pixel in a mask, crops the image and the mask
to that region, and reports the top-left offset plus the box size.

This node is a ComfyUI V3 port of the `🔧 Mask Bounding Box` node from
[comfyui-essentials](https://github.com/cubiq/ComfyUI_essentials).

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Image` | IMAGE | – | **Required**. Image cropped together with the mask; connect the picture that matches the mask. |
| `Padding` | INT | `0` | **Required**. Extra pixels kept around the non-zero region; automatically clamped to the image bounds. |
| `Blur Radius` | INT | `0` | **Required**. Gaussian blur applied to the mask before the bounding box is computed; 0 disables it and 1 is a 1x1 kernel (no change). Blurring spreads non-zero pixels outwards, so the box grows slightly. |
| `Mask` | MASK | – | **Required**. Mask used to compute the bounding box; accepts [H,W] and [B,H,W]. The whole batch shares one crop region. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `Image` | IMAGE | Image cropped to the bounding box region. |
| `Mask` | MASK | Mask cropped to the bounding box region. |
| `X` | INT | Left edge of the bounding box. |
| `Y` | INT | Top edge of the bounding box. |
| `Width` | INT | Bounding box width in pixels. |
| `Height` | INT | Bounding box height in pixels. |

## Usage

1. Connect the picture to the top `Image` input and its mask to the bottom `Mask` input
   (for example the image and mask outputs of `Load Image`).
2. Leave `Padding` at `0` for a tight crop, or raise it to keep a margin around the subject.
3. Both inputs are required before the node will run.

Typical uses:

- Focus an upscaler on the subject instead of the whole frame.
- Re-frame an inpaint result back onto the original canvas using the `X`, `Y`, `Width`
  and `Height` outputs.
- Drop empty margins before saving or sending an image to an API node.

## About `Blur Radius`

`Blur Radius` is applied to the mask **before** the bounding box is computed — the same
order as the original node — so it changes the crop region as well:

- `0`: no blur.
- `1`: 1x1 kernel, the mask is returned unchanged.
- `2`: 3x3 kernel, non-zero pixels bleed about one pixel outwards and the box grows.
- Larger values: the kernel size is `radius` (even values are bumped to the next odd size)
  and `sigma = kernel * 0.15 + 0.35`. On a 32x32 frame with a 6x6 subject: `5` → 10x10,
  `20` → 26x26.

So this parameter does **not** make the crop tighter; keep `Blur Radius = 0` for a tight
crop. Its practical use is to soften a mask that carries a little noise or anti-aliased
edges before the box is measured, so the region is not stretched by a few stray pixels.

## Notes

- The whole batch shares one crop region: it is the union of the non-zero area of every
  mask in the batch, so the batch size of the outputs never changes.
- If every mask in the batch is empty, the node returns the full frame instead of a
  `0x0` tensor, and `Width` / `Height` report the full image size.
- `Image` is stretched (resized) to the mask size when the two sizes differ, so mask coordinates stay aligned, and
  its batch is aligned to the mask batch (the last frame is repeated, extra frames are dropped).
