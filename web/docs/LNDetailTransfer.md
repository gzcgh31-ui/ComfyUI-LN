# LN-Detail Transfer

Transfers texture detail from a detail image onto a target image: the target provides color and lighting (low frequency), the detail image provides texture, combined by blend mode — a frequency-separation style effect. Output size matches the detail image; the target is resized automatically when sizes differ. An optional mask limits the transfer area. Behavior references Easy-Use's Image Detail Transfer with the same parameters and blend modes; the node shows its own preview.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Target` | IMAGE | – | **Required**. Provides color and lighting (low frequency), e.g. an upscaled/restored image. Resized to the detail image size when different; output size matches the detail image. Alpha is preserved. |
| `Detail Image` | IMAGE | – | **Required**. Provides texture detail, e.g. the original or an HD image. Output size matches this image. |
| `Blend Mode` | COMBO | Add | **Required**. Add = target low frequency + detail high frequency (standard detail transfer, most common); Multiply darkens overall; Screen brightens; Overlay boosts contrast by target brightness; Soft Light is a gentle contrast boost; Hard Light is a strong one; Color Dodge blows out highlights; Color Burn crushes shadows; Difference brightens where the images differ; Exclusion is a low-contrast inverted blend; Divide corrects the target by the detail image's local brightness ratio. When unsure, use Add. |
| `Blur Sigma` | FLOAT | 1.0 | **Required**. Blur radius separating low frequency from detail: small (e.g. 1) transfers only the finest texture; large also transfers local light/shade variation. Typically 1–3. |
| `Blend Factor` | FLOAT | 1.0 | **Required**. Transfer strength: 1 = full transfer, 0 = original target (resized), between weakens, above 1 strengthens (may clip), negative reverses the detail. |
| `Mask (optional)` | MASK | – | Optional. Limits the transfer area: 1 = full transfer, 0 = keep target, in between blends. Resized automatically when its size differs from the detail image. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `Image` | IMAGE | The result, same size as the detail image; the node also previews it. |

## Notes

- Batches broadcast: a single image/mask on one side applies to every frame of the other side.
- Color Dodge / Color Burn / Divide are guarded against division by zero, so pure black/white areas do not produce NaN.
- Runs on GPU when available, like the original.
