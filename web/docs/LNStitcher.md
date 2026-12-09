# LN-Stitcher

Pastes a repair by mask or whole crop rectangle, with independent edge blending. The original comes from the stitcher, or connect a background image to replace it. Dropdowns: Blend Mode Mask pastes back following the mask shape (outside the mask keeps the original), Bounding Box pastes back the whole crop rectangle.

## Paste modes

- **Mask** (`遮罩`, default): use the stored blend mask.
- **Bounding box** (`边界框`): replace the entire stored crop rectangle.
- Both modes resize the complete repair image to the stored dimensions, clip padding, and keep the original output size.
- An optional mask override controls coverage in either mode without changing position.

## Inputs

| Input | Default | Behaviour |
| --- | --- | --- |
| `inpainted_image` | Required | Processed crop, RGB, RGBA or grayscale. |
| `stitcher` | Required | Original image, crop rectangle and blend mask; supports LN-Mask Crop and per-frame Inpaint Crop data. |
| `background_image` | Disconnected | Replaces the base, resized to original dimensions. |
| `mask` | Disconnected | Must describe the complete crop image. Any mask is resized to the crop dimensions, so a full-image mask in original coordinates would be silently misread — always pass a crop-space mask. |
| `expand_pixels` | 0 | Grows the mask in original-image pixels, limited to the crop. |
| `feather_pixels` | 0 | Feathers inward within existing coverage. Original-image edges are not faded. |
| `color_match_strength` | 0 | Matches slight drift using reliable unchanged context. Skips when insufficient context exists. |
| `blend_mode` | `遮罩` | Mask or entire stored crop rectangle. |

## Feathering and outpainting

Zero feathering adds no transition; existing soft mask values remain. Resizing an override can also introduce intermediate values through interpolation.

Crop-side blur affects the mask sent to inpainting. Connecting that output as an override brings its existing blur into the stitcher. Without an override, the separately stored blend mask is used.

For outpainting, expand the crop-side mask into the original picture to create overlap, then feather inward at stitching time. For example, a 20-pixel expansion and 20-pixel feather keep the transition inside the original-image overlap and fully replace the new region. Feathering beyond the overlap can mix gray fill back into generated pixels.

## Color matching

Fit per-channel gain and offset only from reliable, opaque context outside the original repaint mask and any mask override. Reject inconsistent structure and large differences, then use robust weighted fitting. Bounding-box mode still uses the original mask to identify context.

Generated subjects, gray fill and areas exposed only by feathering are excluded from estimation. Insufficient or unstable samples leave the repair unchanged. Correction may still affect deliberate grading, so it defaults to zero.

RGBA repairs preserve the background where transparent; premultiplied resizing avoids dark fringes. Image and mask batches cycle independently, and third-party crops keep per-frame canvases and coordinates.

## Existing workflows

The separate `bbox` input and `mask_space` selector have been removed. Remove old box connections and select the paste mode instead. Overrides must describe the crop. Feather and color strength identifiers and saved values are retained, but feathering now works inward and color estimation uses unchanged context only.
