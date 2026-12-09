# LN-Random Seed

Recreates the rgthree Seed node: randomize every queue, fixed random, or previous queued value plus/minus one.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Seed` | INT | `0` | **Required**. -1 randomizes every queue; -2 uses the previous queued value +1; -3 uses it -1; other negatives are mapped into the non-negative range by modulo; non-negative values stay fixed. |

## Outputs

| Output | Type | Notes |
| --- | --- | --- |
| `Seed` | INT | Seed for downstream nodes. |

## Notes

- -1 randomizes on every queue, -2/-3 reuse the previous queued value plus/minus one; other negatives are mapped into the non-negative range by modulo.
- The queued workflow and API prompt store the actual seed used, while the canvas keeps showing -1/-2/-3, so saved PNG workflows stay reproducible.
- Random values are generated as integers within the node property range (default 0 to the schema maximum).
