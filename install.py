"""ComfyUI-LN 安装脚本：ComfyUI-Manager 安装/更新时自动运行。

下载人脸节点需要的 MediaPipe FaceLandmarker 模型
与默认中文字体（思源黑体-常规）。GitHub 仓库不随包分发二进制文件；
手动 git clone 安装时也可以手动运行本脚本，或在首次使用人脸节点时
由节点自动下载模型。
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MP_MODEL_URLS = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
)
FONT_URLS = (
    "https://cdn.jsdelivr.net/gh/notofonts/noto-cjk@main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf",
    "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf",
)
FONT_EXTENSIONS = {".ttf", ".otf", ".ttc", ".otc"}
# 下载后校验 sha256，不匹配即丢弃，避免拿到损坏/被替换的文件。
MP_MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
FONT_SHA256 = "2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b"


def _has_font(fonts_dir: Path) -> bool:
    """fonts/ 里已有任意字体文件时，不再下载默认字体。"""
    if not fonts_dir.is_dir():
        return False
    return any(
        path.is_file() and path.suffix.lower() in FONT_EXTENSIONS and path.stat().st_size > 0
        for path in fonts_dir.iterdir()
    )


def _download(urls, destination: Path, sha256: str | None = None) -> bool:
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
            if len(data) < 100_000:
                raise ValueError(f"文件异常（{len(data)} 字节）")
            if sha256 and hashlib.sha256(data).hexdigest() != sha256:
                raise ValueError("文件校验失败（sha256 不匹配），已丢弃")
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_bytes(data)
            temporary.replace(destination)
            print(f"[ComfyUI-LN] 完成：{destination}")
            return True
        except Exception as error:  # noqa: BLE001 - 逐个镜像重试
            print(f"[ComfyUI-LN] 失败：{error}")
    return False


def main() -> int:
    ok_mp = _download(MP_MODEL_URLS, ROOT / "models" / "face_landmarker.task", MP_MODEL_SHA256)
    if _has_font(ROOT / "fonts"):
        print("[ComfyUI-LN] fonts/ 已有字体，跳过默认字体下载")
        ok_font = True
    else:
        ok_font = _download(FONT_URLS, ROOT / "fonts" / "思源黑体-常规.otf", FONT_SHA256)
    if not ok_mp:
        print("[ComfyUI-LN] MediaPipe 人脸模型下载失败：首次使用人脸节点时会自动重试下载")
    if not ok_font:
        print("[ComfyUI-LN] 默认字体下载失败：可稍后运行 _download_fonts.py 补齐")
    # 下载失败时返回非 0，让 Manager 把安装记为未完成而不是成功。
    return 0 if (ok_mp and ok_font) else 1


if __name__ == "__main__":
    sys.exit(main())
