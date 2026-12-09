# LN-Is Empty

Checks whether any input is empty: outputs true when unconnected or empty, false when it has content.

## Inputs

| Input | Type | Default | Notes |
| --- | --- | --- | --- |
| `Input` | * | – | Any type. Unconnected or empty content outputs true; whitespace-only strings count as non-empty. |

## Outputs

| Output | Type | Notes |
| --- | --- | --- |
| `Boolean` | BOOLEAN | true when empty. |

## Notes

- Unconnected input, empty string and empty containers output true; the number 0, boolean false and whitespace-only strings count as non-empty.
