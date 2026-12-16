# LN-Mask Grow & Blur

Grows/shrinks a mask with optional edge blur (parameters match KJ GrowMaskWithBlur; runs on GPU like KJ, with a CPU distance-transform fallback when no GPU is available): positive expand grows, negative shrinks; incremental_expandrate accumulates per frame (video masks); lerp_alpha/decay_factor smooth across frames; fill_holes fills enclosed holes. Outputs the processed mask and its inverse.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `遮罩` | MASK | - | **Required**. Mask to grow/shrink; batches are processed frame by frame. |
| `生长像素` | INT | `0` | **Required**. Pixels to grow (positive) or shrink (negative), ±1024 max. |
| `逐帧累加` | FLOAT | `0` | **Required**. Extra growth added each frame on top of the previous frame. |
| `圆角生长` | BOOLEAN | `true` | **Required**. On: Euclidean distance, rounded corners. Off: square kernel, sharp corners. |
| `反转输入` | BOOLEAN | `false` | **Required**. Invert the input mask before processing. |
| `模糊半径` | FLOAT | `0` | **Required**. Gaussian edge blur radius; 0 disables. |
| `帧间插值` | FLOAT | `1` | **Required**. Blend with the previous frame result; 1 uses only the current frame. |
| `帧间衰减` | FLOAT | `1` | **Required**. Previous frame added back at this ratio then normalized; 1 disables. |
| `填补孔洞` | BOOLEAN | `false` | Optional. Fill enclosed holes in the mask. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `遮罩` | MASK | Processed mask. |
| `反转遮罩` | MASK | Inverted mask (1 - mask). |

## Notes

- Differences from the KJ original: growth uses a distance transform (Euclidean for rounded corners, Chebyshev for square) instead of per-pixel iterated dilation, so corners are rounder than KJ's cross kernel; blur is a batched torch Gaussian instead of per-frame PIL; soft masks keep their gradient via grey-level morphology; fill_holes preserves soft values outside holes instead of binarizing everything; expand is capped at ±1024.
