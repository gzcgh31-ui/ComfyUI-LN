# LN-Preview Bridge (Image)

Edit a mask over the input image with the mask editor and pass image + mask downstream (same usage as Impact Pack's PreviewBridge). Right-click the node to open the mask editor; with block set to if_empty_mask, an empty mask blocks downstream execution.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `图像` | IMAGE | - | **Required**. Image to preview and edit a mask over. |
| `预览图` | STRING | `` | **Required**. Internal preview image id maintained by the mask editor; normally do not edit. |
| `空遮罩阻断` | BOOLEAN | `never` | Optional. if_empty_mask blocks downstream when the mask is empty; never never blocks. |
| `恢复遮罩` | COMBO | `never` | Optional. Restore the last saved mask when the input image changes: never / always / if_same_size (only when sizes match). Takes priority over block. |
| `Alpha 作遮罩` | BOOLEAN | `disabled` | Optional. How RGBA alpha is read: disabled keeps alpha as part of the image (checkerboard preview); enabled treats alpha as the editable mask and writes the current mask back as alpha. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `图像` | IMAGE | The image (with mask as alpha when alpha_as_mask is enabled). |
| `遮罩` | MASK | The edited mask. |

## Notes

- Behavior matches Impact Pack PreviewBridge; server routes use the /ln/ prefix and no Impact Pack dependency is required.
