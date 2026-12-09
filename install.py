"""ComfyUI-LN 安装脚本：ComfyUI-Manager 安装/更新时自动运行。

下载人脸节点需要的 5 点关键点模型与默认中文字体（思源黑体-常规）。
GitHub 仓库不随包分发二进制文件；手动 git clone 安装时也可以手动运行
本脚本，或在首次使用人脸节点时由节点自动下载模型。
"""

import bz2
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODEL_URLS = (
    "https://github.com/davisking/dlib-models/raw/master/shape_predictor_5_face_landmarks.dat.bz2",
    "http://dlib.net/files/shape_predictor_5_face_landmarks.dat.bz2",
)
FONT_URLS = (
    "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf",
    "https://cdn.jsdelivr.net/gh/notofonts/noto-cjk@main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf",
)


def _download(urls, destination: Path, *, decompress_bz2: bool = False) -> bool:
    if destination.is_file() and destination.stat().st_size > 0:
        print(f"[ComfyUI-LN] 已存在，跳过：{destination.name}")
        return True
    destination.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        try:
            print(f"[ComfyUI-LN] 下载 {destination.name} <- {url}")
            with urllib.request.urlopen(url, timeout=180) as response:
                data = response.read()
            if decompress_bz2:
                data = bz2.decompress(data)
            if len(data) < 100_000:
                raise ValueError(f"文件异常（{len(data)} 字节）")
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_bytes(data)
            temporary.replace(destination)
            print(f"[ComfyUI-LN] 完成：{destination}")
            return True
        except Exception as error:  # noqa: BLE001 - 逐个镜像重试
            print(f"[ComfyUI-LN] 失败：{error}")
    return False


def main() -> int:
    ok_model = _download(
        MODEL_URLS,
        ROOT / "models" / "shape_predictor_5_face_landmarks.dat",
        decompress_bz2=True,
    )
    ok_font = _download(FONT_URLS, ROOT / "fonts" / "思源黑体-常规.otf")
    if not ok_model:
        print("[ComfyUI-LN] 人脸模型下载失败：首次使用人脸节点时会自动重试下载")
    if not ok_font:
        print("[ComfyUI-LN] 默认字体下载失败：可稍后运行 _download_fonts.py 补齐")
    return 0


if __name__ == "__main__":
    sys.exit(main())
