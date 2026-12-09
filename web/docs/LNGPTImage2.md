# LN-GPT Image 2

Generates or edits GPT Image pictures through an OpenAI-compatible custom image service. Requests may consume credits. Dropdowns: Model selects the GPT Image model; Size Auto lets the service decide, a pixel size fixes the output size, Custom uses the custom width/height below (only on models that support custom dimensions; multiples of 16); Background Auto lets the model decide, Opaque forces a solid background, Transparent keeps the Alpha channel (model permitting); Quality runs Low to Max (higher is slower and costs more); Client Spoofing Auto enables spoofing only for known restricted domains, Force always, Off never.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Prompt` | STRING | `` | Describe the picture to generate; with reference images, explain what to keep and what to change. **Required.** |
| `API Base URL` | STRING | – | Root URL of an OpenAI-compatible image service; /v1 is appended automatically when missing. **Required.** |
| `Access Token` | STRING | `` | Token for API authentication; saved with the workflow, clear it before sharing. **Required.** |
| `Model` | COMBO | `gpt-image-2` | Model used for generation or editing. **Required.** |
| `Size` | COMBO | `自动` | Output size; Custom only works on models that support custom dimensions. **Required.** |
| `Custom Width` | INT | `1024` | Width for Custom size; multiple of 16. **Required.** |
| `Custom Height` | INT | `1024` | Height for Custom size; multiple of 16. **Required.** |
| `Background` | COMBO | `自动` | Auto, opaque or transparent; depends on the model. **Required.** |
| `Quality` | COMBO | `低` | Generation quality; higher costs more time and credits. **Required.** |
| `Reference Images` | IMAGE (dynamic) | – | Optional reference images; batches flattened, up to 16. **Required.** |
| `Mask` | MASK | – | White is regenerated, black kept; needs exactly one same-size reference. |
| `Image Count` | INT | `1` | Images to return (1-8); missing ones are re-requested automatically. **Required.** |
| `Seed` | INT | `0` | Generation seed; -1 randomizes. **Required.** |
| `Client Spoofing` | COMBO | `自动` | For relays that only accept specific clients: Auto matches known domains, Force always, Off never. **Required.** |

## Outputs

| Output | Type | Notes |
| --- | --- | --- |
| `Image` | IMAGE | Generated or edited IMAGE batch. |

## Notes

- Requests may consume credits on the connected service. Keep the access token empty in shared workflows.
- When the proxy ignores the requested count and returns one image, the node re-requests the rest; transient errors (429/502/...) are retried, and the final error message reports how many images had already succeeded.
- If the returned size has a different aspect ratio than requested, the image is scaled and edge-replicated to the requested size instead of being cropped.
- Transparent background keeps the Alpha channel in the IMAGE output; opaque output is composited on white.
- Reference images are ordered by their numeric suffix (参考图_2 before 参考图_10).
