# LN-Preview Bridge (Latent)

Edit a mask over a latent preview with the mask editor and pass latent + mask downstream (same usage as Impact Pack's PreviewBridgeLatent). The mask is written into the latent's noise_mask; with block set to if_empty_mask, an empty mask blocks downstream execution.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Latent` | LATENT | - | **Required**. Latent to preview and edit a mask over. |
| `预览图` | STRING | `` | **Required**. Internal preview image id maintained by the mask editor; normally do not edit. |
| `预览方式` | COMBO | `Latent2RGB-FLUX.1` | **Required**. How the latent is decoded for preview: Latent2RGB-* fast approximations per model type (channel count must match), TAE* TAESD decoders for better quality. Ignored when a VAE is connected. |
| `VAE（可选）` | VAE | - | Optional. Decode the preview with this VAE for best quality. |
| `空遮罩阻断` | BOOLEAN | `never` | Optional. if_empty_mask blocks downstream when the mask is empty; never never blocks and returns a white mask instead. |
| `恢复遮罩` | COMBO | `never` | Optional. Restore the last saved mask when the input latent changes: never / always / if_same_size. Takes priority over block; not applied when the latent already carries a mask. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `Latent` | LATENT | The latent, with the mask in noise_mask when present. |
| `遮罩` | MASK | The edited mask. |

## Notes

- Behavior matches Impact Pack PreviewBridgeLatent; server routes use the /ln/ prefix and no Impact Pack dependency is required.
