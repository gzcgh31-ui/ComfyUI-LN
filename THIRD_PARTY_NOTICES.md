# Third-party notices

## MediaPipe FaceLandmarker model (Apache License 2.0)

The LN face nodes primarily use `models/face_landmarker.task`, the
FaceLandmarker model from Google's MediaPipe project (478-point face
mesh). The model file is not stored in this repository; install.py (or
the node on first use) downloads it from the official MediaPipe model
storage below, after which the nodes work offline. MediaPipe and its
models are licensed under the Apache License 2.0.

Source: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
(MediaPipe project: https://github.com/google-ai-edge/mediapipe)


## rgthree-comfy

The LN-随机种 node includes code adapted from rgthree-comfy's Seed node.
The adapted implementation is in `nodes/random_seed.py` and `web/random_seed.js`.

Source: https://github.com/rgthree/rgthree-comfy

License: https://github.com/rgthree/rgthree-comfy/blob/main/LICENSE

```text
MIT License

Copyright (c) 2023 Regis Gaughan, III (rgthree)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Bundled fonts (SIL Open Font License 1.1)

The `fonts/` directory may contain the following open-source fonts,
downloaded by `_download_fonts.py`. All of them are licensed under the
SIL Open Font License, Version 1.1 (https://openfontlicense.org),
which permits use, study, modification and redistribution.

- Noto Sans CJK SC / Noto Serif CJK SC — Copyright 2014-2021 Adobe
  (http://www.adobe.com/), with Reserved Font Name "Source".
  Source: https://github.com/notofonts/noto-cjk
- LXGW WenKai — Copyright 2021-2024 LXGW
  (https://github.com/lxgw/LxgwWenKai), with Reserved Font Name "霞鹜"
  and "LXGW". Source: https://github.com/lxgw/LxgwWenKai
- ZCOOL KuaiLe, Ma Shan Zheng, Zhi Mang Xing — via Google Fonts
  (https://fonts.google.com), SIL Open Font License 1.1.
- Inter — Copyright 2020 The Inter Project Authors
  (https://github.com/rsms/inter), SIL Open Font License 1.1.
- Bebas Neue — Copyright 2014 The Bebas Neue Project Authors
  (https://github.com/dharmatype/Bebas-Neue), SIL Open Font License 1.1.

## Detection / segmentation libraries and models (v3.6.0)

- **ultralytics** (YOLO inference library): AGPL-3.0, installed as a Python
  dependency; no ultralytics code is included in this plugin.
- **segment-anything** (SAM inference library): Apache License 2.0.
- **SAM model weights** (sam_vit_b/vit_l/vit_h, downloaded on first use from
  Meta's public URLs): Apache License 2.0.
- **MobileSAM weights**: Apache License 2.0.
- **YOLO default weights** (face_yolov8m.pt, hand_yolov8s.pt,
  person_yolov8m-seg.pt, downloaded on first use from the Bingsu/adetailer
  Hugging Face repository): AGPL-3.0 (Ultralytics YOLOv8 weights).
- Node behavior and data contracts (BBOX_DETECTOR / SEGM_DETECTOR /
  SAM_MODEL / SEGS) follow ComfyUI-Impact-Pack / ComfyUI-Impact-Subpack
  (GPL-3.0) for interoperability; the implementation in this plugin is
  written independently and contains no Impact Pack code.

## ComfyUI-Easy-Use (behavior reference)

The LN-细节迁移 node replicates the behavior of ComfyUI-Easy-Use's
Image Detail Transfer node (frequency-separation style detail transfer
with 11 standard blend modes). The blend formulas are standard image
compositing mathematics; the implementation in `nodes/detail_transfer.py`
is original code written for this pack, not copied from Easy-Use.

Source: https://github.com/yolain/ComfyUI-Easy-Use

## ComfyUI-Krea2-Ostris-Edit (MIT)

The LN-Krea2编辑补丁 node (`nodes/krea2_ostris_patch.py`) is a faithful
replication of the `Krea2OstrisEditModelPatch` node from ostris's
ComfyUI-Krea2-Ostris-Edit, adapted only in node naming, category and
tooltips. ComfyUI-Krea2-Ostris-Edit is MIT licensed.

Source: https://github.com/ostris/ComfyUI-Krea2-Ostris-Edit

```text
MIT License

Copyright (c) 2026 Ostris, LLC

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The model dropdown hover preview (`nodes/model_preview.py`,
`web/model_hover_preview.js`) follows the same-name preview image lookup and
menu hover popup behavior of ComfyUI-LoRA-Preview, adapted to LN routes and
generic dropdown detection. ComfyUI-LoRA-Preview is MIT licensed.

Source: https://github.com/shhostweb-beep/ComfyUI-LoRA-Preview

## ComfyUI-KJNodes (GPL-3.0)

The LN-设置点 / LN-获取点 frontend implementation (`web/set_get.js`) is
adapted from ComfyUI-KJNodes' SetNode/GetNode and context-menu code
(`web/js/setgetnodes.js`, `web/js/contextmenu.js`, `connectById` from
`web/js/utility.js`), with only node type names, titles, menu wording and
settings namespace changed to LN. ComfyUI-KJNodes is licensed under the
GNU General Public License v3.0; `web/set_get.js` is therefore distributed
under GPL-3.0. KJNodes' Set/Get in turn was originally based on diffus3's
SetGet (https://github.com/diffus3/ComfyUI-extensions).

Source: https://github.com/kijai/ComfyUI-KJNodes
License: https://github.com/kijai/ComfyUI-KJNodes/blob/main/LICENSE (GPL-3.0)
