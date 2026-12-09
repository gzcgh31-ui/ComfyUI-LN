# LN-GPT Image 2

Generates or edits GPT Image pictures through an OpenAI-compatible custom image service. Requests may consume credits.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Prompt` | STRING | `` | **Required**. Describe the picture to generate; with reference images, explain what to keep and what to change. |
| `API Base URL` | STRING | – | **Required**. Root URL of an OpenAI-compatible image service; /v1 is appended automatically when missing. |
| `Access Token` | STRING | `` | **Required**. Token used for API authentication. The token is saved with the workflow; leave it empty to send no auth header, and clear it before sharing the workflow. |
| `Model` | COMBO | `gpt-image-2` | **Required**. Choose the GPT Image model to call; the model determines available size and background options. |
| `Size` | COMBO | `自动` | **Required**. Output size: "Auto" lets the service decide; a specific pixel size is fixed; "Custom" uses the custom width/height below (only models with custom-size support; width/height must be multiples of 16). |
| `Custom Width` | INT | `1024` | **Required**. Width used when Size is Custom; must be a multiple of 16. |
| `Custom Height` | INT | `1024` | **Required**. Height used when Size is Custom; must be a multiple of 16. |
| `Background` | COMBO | `自动` | **Required**. Output background: "Auto" lets the model decide; "Opaque" forces a solid background; "Transparent" keeps the alpha channel (when the model supports it). |
| `Quality` | COMBO | `低` | **Required**. Generation quality from Low to Max (Low/Medium/High/XHigh/Max): higher usually means better detail but more time and quota. |
| `Reference Images` | IMAGE (dynamic) | – | **Required**. Optional reference images; batches are flattened, up to 16 images. |
| `Mask` | MASK | – | White areas are regenerated, black areas kept; requires exactly one reference image of the same size. |
| `Image Count` | INT | `1` | **Required**. Number of images to return (1-8). If the proxy returns only one, the node re-requests and merges them into an IMAGE batch. |
| `Seed` | INT | `0` | **Required**. Seed for generation; -1 uses a random seed. |
| `Client Spoofing` | COMBO | `自动` | **Required**. For relays that only accept specific clients: Auto matches known relay domains, Force always spoofs, Off never does. |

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
