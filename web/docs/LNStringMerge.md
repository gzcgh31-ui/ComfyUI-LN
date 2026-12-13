# LN-String Merge

Merges multiple strings in connection order into one string. Inputs grow dynamically (connect one and the next appears, up to 50); the separator box sets what is inserted between strings (empty = direct concatenation); empty strings are skipped so no extra separators appear.

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `字符串组` | STRING (dynamic) | - | Strings to merge, in top-to-bottom socket order. |
| `分隔符` | STRING | `` | **Required**. Inserted between adjacent strings, e.g. a comma or space; empty concatenates directly. Use `\n` for a newline. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `合并文本` | STRING | The merged string. |
