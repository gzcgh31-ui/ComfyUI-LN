# LN-Stitcher Bounding Box

Reads an LN-Mask Crop or Inpaint Crop stitcher and outputs the crop rectangle in **original-image coordinates**.

Outputs are X, Y, Width, Height and a `BOUNDING_BOX` dictionary (`{x, y, width, height}`). Use it with other crop, drawing or composite nodes. LN-Stitcher reads its rectangle directly from the stitcher and needs no separate box.

Native stitchers use `crop_x/y/width/height`. Third-party stitchers use `cropped_to_canvas_*` minus the `canvas_to_orig_x/y` padding offsets. Width and height stay in original-image pixels.

Only the first frame's rectangle is returned. Missing fields, empty lists and non-positive dimensions raise an error.
