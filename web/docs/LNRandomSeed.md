# LN-Random Seed

Recreates the rgthree Seed node: randomize every queue, fixed random, or previous queued value plus/minus one.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Seed` | INT | `0` | -1 randomize every queue; -2 previous +1; -3 previous -1; other negatives map by modulo; non-negative stays fixed. **Required.** |

## Outputs

| Output | Type | Notes |
| --- | --- | --- |
| `Seed` | INT | Seed for downstream nodes. |

## Notes

- -1 randomizes on every queue, -2/-3 reuse the previous queued value plus/minus one; other negatives are mapped into the non-negative range by modulo.
- The queued workflow and API prompt store the actual seed used, while the canvas keeps showing -1/-2/-3, so saved PNG workflows stay reproducible.
- Random values are generated as integers within the node property range (default 0 to the schema maximum).
