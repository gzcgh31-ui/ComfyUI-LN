# LN-Krea2 Edit Patch

Patches a Krea 2 model so it consumes the reference latents carried in the conditioning (index_timestep_zero method, matching ai-toolkit edit training), faithfully replicating ostris's Krea 2 Ostris Edit Model Patch. Reference images are attached to the conditioning by an encode node (e.g. Text Encode Krea 2 Ostris Edit or the official ReferenceLatent); this node only takes the model wire. With no reference latents the patched model behaves exactly like stock, so it is safe to leave in the graph. Recent ComfyUI core supports reference latents natively (joint attention) but has no kv_cache isolated geometry; LoRAs trained with kv_cache must use this node with KV Cache on.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Model` | MODEL | – | **Required**. The Krea 2 model, after the edit LoRA: Load Diffusion Model → Load LoRA → this node → KSampler. Reference images do not connect here; an encode node attaches them to the conditioning. |
| `KV Cache` | BOOLEAN | off | **Required**. The original `kv_cache` toggle: reference K/V are precomputed in one t=0 pass (refs attend only to each other) and injected every step, so refs never ride along in the per-step sequence. Only for LoRAs trained with ai-toolkit's kv_cache option; leave off for normal edit LoRAs or the output will be wrong. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `Model` | MODEL | The patched model; feed it to the sampler. |

## Notes

- Each reference is appended to the image token sequence at RoPE axis-0 index 1, 2, 3… and conditioned at timestep 0; the prediction covers only the target tokens — identical to the original node.
- The KV cache is cleared at the start of each sampling run, so LoRA/weight changes between runs never serve stale K/V.
- Normal ai-toolkit edit LoRAs: KV Cache off (or use the official core nodes). kv_cache-trained LoRAs: this node with KV Cache on is required.
