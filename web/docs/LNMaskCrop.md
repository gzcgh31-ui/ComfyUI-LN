# LN-Mask Crop

Crops the picture down to a mask-sized patch for inpainting and packs the position, mask and target size into a stitcher for LN-Stitcher to paste back. Dropdowns: Align Multiple rounds the crop size up to a multiple of 8/16/32/64 for inpainting models; larger multiples add more padding.
paste it back into a stitcher for LN-Stitcher.

```
image + mask -> LN-Mask Crop -> cropped image -> (inpaint / upscale) -> LN-Stitcher -> full image
                     └──────── stitcher ──────────────────────────┘
```

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `image` | IMAGE | – | Required. Picture to process; the whole batch shares one crop region. |
| `mask` | MASK | – | Required. Region to repaint. A differently-sized mask is resized to the image. |
| `fill_holes` | BOOLEAN | on | Holes fully enclosed by the mask count as repaint area; soft edges stay untouched. |
| `expand_pixels` | INT | 0 | Real pixels to grow the mask by, hard edged. |
| `feather_pixels` | INT | 0 | Blurs only the inpainting mask; adjust paste transitions independently in LN-Stitcher. |
| `invert` | BOOLEAN | off | Inverts the mask after expanding and before feathering. |
| `hipass_threshold` | FLOAT | 0.1 | Zeroes out grays below this value to drop faint segmentation noise. |
| `context_factor` | FLOAT | 1.2 | Total-size multiplier: 1.2 makes width and height 1.2x (10% per side). Growth is clipped at the image border. |
| `resize_to_target` | BOOLEAN | **off** | Off keeps the raw crop pixels and only pads the size to the alignment multiple. |
| `target_width` | INT | 1024 | Only used when resizing. |
| `target_height` | INT | 1024 | Only used when resizing. |
| `align_multiple` | COMBO | 8 | Output size is padded up to this multiple. |

## Outputs

| Output | Type | Notes |
| --- | --- | --- |
| `stitcher` | STITCHER | Required by LN-Stitcher. |
| `cropped_image` | IMAGE | Patch sent to inpainting or upscaling. |
| `cropped_mask` | MASK | Mask at the cropped size. |

## Mask parameters, in execution order

```
input mask
 ├─ hipass        zero out grays below the threshold (by intensity, not by pixels)
 ├─ fill holes    lift enclosed holes, keep the outer soft edge
 ├─ expand        grow outwards, hard edge
 ├─ invert        optional
 └─ feather       gaussian, creates a translucent band
```

The order matters: filtering noise before hole detection keeps stray dots from taking part
in the fill.

The crop box is calculated before blur. Expansion adds repaint area; the context factor adds surrounding image content. Crop-side blur affects only the mask sent to inpainting. The stitcher stores a separate blend mask in original crop pixels, avoiding resize round trips. Adjust paste transitions in LN-Stitcher.

## How the output size is decided

| Case | Output size |
| --- | --- |
| `resize_to_target` off (default) | Raw crop pixels, padded up to the alignment multiple by cropping a little more — never stretched |
| `resize_to_target` on | Crop box fitted to the target aspect ratio, then resized to the target size |

With the default, output pixels map 1:1 to the original, so a small mask is not blown up
into a blurry 1024 patch.

## Notes

- The whole batch shares one crop box so all frames keep the same size.
- An all-empty mask falls back to the full frame.
- A mask with a different size is resized automatically.
- Masks are resized with area/bilinear, images with area/bicubic: bicubic overshoot
  would inflate the crop box by a few pixels.
- The stitcher also carries per-frame canvases, padding offsets and blend masks for Inpaint Crop interoperability.
