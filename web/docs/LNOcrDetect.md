# LN-OCR Detect

Recognizes text in an image (Chinese, English, punctuation) with positions: the OCR Text output uses the <ref>text</ref><box>coords</box> format (0-1000 relative coordinates) and connects directly to LN-Text Redraw; also outputs a text mask, an annotated image (boxes + numbers, previewed in the node) and plain text. Engine: RapidOCR (PP-OCR models, CPU inference, models bundled with the package — no download).

## Inputs (top to bottom)

| Input | Type | Default | Description |
| --- | --- | --- | --- |
| `Image` | IMAGE | – | **Required**. Image to recognize. Batches are processed frame by frame; mask and annotated image stay batch-aligned; OCR text is concatenated per frame. |
| `Confidence Threshold` | FLOAT | 0.5 | **Required**. Results below this confidence are dropped: higher is cleaner but may miss text, lower keeps more but may include errors. Default 0.5; lower to 0.3 for small text. |

## Outputs (top to bottom)

| Output | Type | Description |
| --- | --- | --- |
| `OCR Text` | STRING | `<ref>text</ref><box><x1><y1><x2><y2></box>` lines in reading order, 0-1000 relative coordinates; connect to LN-Text Redraw. |
| `Text Mask` | MASK | All text box regions (polygon filled). |
| `Annotated Image` | IMAGE | Original image with red boxes and numbers; also previewed in the node. |
| `Plain Text` | STRING | Text content only, line by line, for prompts. |

## Notes

- Requires the `rapidocr` and `onnxruntime` packages (installed via requirements); the node reports a clear install hint if missing, without breaking plugin loading.
- CPU inference; the engine is cached in-process so repeated runs do not reload models.
