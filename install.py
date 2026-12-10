"""ComfyUI-LN 安装脚本：ComfyUI-Manager 安装/更新时自动运行。

下载人脸节点需要的模型（MediaPipe FaceLandmarker 与 dlib 5 点关键点）
与默认中文字体（思源黑体-常规）。GitHub 仓库不随包分发二进制文件；
手动 git clone 安装时也可以手动运行本脚本，或在首次使用人脸节点时
由节点自动下载模型。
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
MP_MODEL_URLS = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
)
FONT_URLS = (
    "https://cdn.jsdelivr.net/gh/notofonts/noto-cjk@main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf",
    "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf",
)
FONT_EXTENSIONS = {".ttf", ".otf", ".ttc", ".otc"}


def _has_font(fonts_dir: Path) -> bool:
    """fonts/ 里已有任意字体文件时，不再下载默认字体。"""
    if not fonts_dir.is_dir():
        return False
    return any(
        path.is_file() and path.suffix.lower() in FONT_EXTENSIONS and path.stat().st_size > 0
        for path in fonts_dir.iterdir()
    )


def _download(urls, destination: Path, *, decompress_bz2: bool = False) -> bool:
    if destination.is_file() and destination.stat().st_size > 0:
        print(f"[ComfyUI-LN] 已存在，跳过：{destination.name}")
        return True
    destination.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        try:
            print(f"[ComfyUI-LN] 下载 {destination.name} <- {url}", flush=True)
            chunks = []
            downloaded = 0
            next_report = 2_000_000
            with urllib.request.urlopen(url, timeout=180) as response:
                while True:
                    chunk = response.read(262144)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        print(f"[ComfyUI-LN] {destination.name} 已下载 {downloaded / 1e6:.1f} MB", flush=True)
                        next_report += 2_000_000
            data = b"".join(chunks)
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
    ok_mp = _download(MP_MODEL_URLS, ROOT / "models" / "face_landmarker.task")
    ok_model = _download(
        MODEL_URLS,
        ROOT / "models" / "shape_predictor_5_face_landmarks.dat",
        decompress_bz2=True,
    )
    if _has_font(ROOT / "fonts"):
        print("[ComfyUI-LN] fonts/ 已有字体，跳过默认字体下载")
        ok_font = True
    else:
        ok_font = _download(FONT_URLS, ROOT / "fonts" / "思源黑体-常规.otf")
    if not ok_mp:
        print("[ComfyUI-LN] MediaPipe 人脸模型下载失败：首次使用人脸节点时会自动重试，期间回退 dlib 路径")
    if not ok_model:
        print("[ComfyUI-LN] 人脸模型下载失败：首次使用人脸节点时会自动重试下载")
    if not ok_font:
        print("[ComfyUI-LN] 默认字体下载失败：可稍后运行 _download_fonts.py 补齐")
    return 0


if __name__ == "__main__":
    sys.exit(main())
