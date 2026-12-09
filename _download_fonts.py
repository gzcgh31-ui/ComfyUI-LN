"""
LN-TextAdder 字体下载器 — 为「LN-TextAdder」节点准备随包字体
==========================================================
把一批开源可商用中英文字体下载到本目录 (ComfyUI-LN/fonts/)，
LN-TextAdder 会自动扫描该目录并出现在字体下拉框里，无需手输路径。
（节点同时也会扫描系统字体目录，这里只放"想随包携带"的字体。）

用法:
    python _download_fonts.py            # 下载缺失的字体
    python _download_fonts.py --force    # 全部重新下载

也可以删掉不想要的字体文件，只留常用的几个，节点会自动适配。
"""

import os
import sys
import time
import urllib.request
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(HERE, "fonts")

# (保存文件名, 说明, [候选下载地址...])  前面的镜像失败会自动换下一个
FONT_ASSETS = [
    ("思源黑体-常规.otf", "Noto Sans SC Regular — 通用无衬线中文",
     ["https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf",
      "https://cdn.jsdelivr.net/gh/notofonts/noto-cjk@main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf",
      "https://github.com/notofonts/noto-cjk/raw/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf"]),

    ("思源黑体-粗体.otf", "Noto Sans SC Bold — 强调/标题",
     ["https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Bold.otf",
      "https://cdn.jsdelivr.net/gh/notofonts/noto-cjk@main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Bold.otf",
      "https://github.com/notofonts/noto-cjk/raw/main/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Bold.otf"]),

    ("思源宋体-常规.otf", "Noto Serif SC Regular — 旁白/正文衬线",
     ["https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf",
      "https://cdn.jsdelivr.net/gh/notofonts/noto-cjk@main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf",
      "https://github.com/notofonts/noto-cjk/raw/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf"]),

    ("霞鹜文楷-Regular.ttf", "LXGW WenKai — 手写感楷体，漫画对白常用",
     ["https://github.com/lxgw/LxgwWenKai/releases/download/v1.522/LXGWWenKai-Regular.ttf",
      "https://raw.githubusercontent.com/lxgw/LxgwWenKai/main/fonts/TTF/LXGWWenKai-Regular.ttf",
      "https://cdn.jsdelivr.net/gh/lxgw/LxgwWenKai@main/fonts/TTF/LXGWWenKai-Regular.ttf"]),

    ("霞鹜文楷-Medium.ttf", "LXGW WenKai Medium — 手写感偏粗",
     ["https://github.com/lxgw/LxgwWenKai/releases/download/v1.522/LXGWWenKai-Medium.ttf",
      "https://github.com/lxgw/LxgwWenKai/releases/download/v1.520/LXGWWenKai-Regular.ttf"]),

    ("站酷快乐体.ttf", "ZCOOL KuaiLe — 圆润可爱，气泡对白",
     ["https://raw.githubusercontent.com/google/fonts/main/ofl/zcoolkuaile/ZCOOLKuaiLe-Regular.ttf",
      "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/zcoolkuaile/ZCOOLKuaiLe-Regular.ttf"]),

    ("马善政毛笔体.ttf", "Ma Shan Zheng — 毛笔书法，拟声词/标题",
     ["https://raw.githubusercontent.com/google/fonts/main/ofl/mashanzheng/MaShanZheng-Regular.ttf",
      "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/mashanzheng/MaShanZheng-Regular.ttf"]),

    ("志莽行书.ttf", "Zhi Mang Xing — 行书手写，题字/签名",
     ["https://raw.githubusercontent.com/google/fonts/main/ofl/zhimangxing/ZhiMangXing-Regular.ttf",
      "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/zhimangxing/ZhiMangXing-Regular.ttf"]),

    ("Inter-Bold.ttf", "Inter Bold — 现代无衬线西文(数字/标题)",
     ["https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",
      "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf"]),

    ("BebasNeue-Regular.ttf", "Bebas Neue — 高瘦大写，漫画拟声词",
     ["https://raw.githubusercontent.com/google/fonts/main/ofl/bebasneue/BebasNeue-Regular.ttf",
      "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/bebasneue/BebasNeue-Regular.ttf"]),
]

MIN_FONT_BYTES = 20 * 1024          # 小于 20KB 基本是错误页/占位，直接判定失败
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) XB-ToolBox-FontFetcher/1.0"}


def _is_valid_font(path):
    """用 PIL 真正打开一次，确认是可用字体文件"""
    if not os.path.isfile(path) or os.path.getsize(path) < MIN_FONT_BYTES:
        return False
    try:
        from PIL import ImageFont
        f = ImageFont.truetype(path, 24)
        f.getbbox("国A")           # 能取到字形框才算通过
        return True
    except Exception:
        return False


def _download(url, dest):
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            fh.write(chunk)
    size = os.path.getsize(tmp)
    if size < MIN_FONT_BYTES:
        os.remove(tmp)
        raise IOError(f"下载内容过小 ({size} 字节)，可能不是字体文件")
    os.replace(tmp, dest)
    return size


def fetch_all(force=False, quiet=False):
    """下载全部缺失字体，返回 (成功数, 失败列表)"""
    os.makedirs(FONT_DIR, exist_ok=True)
    ok, failed = 0, []

    def say(msg):
        if not quiet:
            print(msg, flush=True)

    for fname, desc, urls in FONT_ASSETS:
        dest = os.path.join(FONT_DIR, fname)
        if not force and _is_valid_font(dest):
            say(f"  [跳过] 已存在  {fname}")
            ok += 1
            continue

        say(f"  [下载] {fname}  ({desc})")
        done = False
        for url in urls:
            try:
                size = _download(url, dest)
                if _is_valid_font(dest):
                    say(f"         OK  {size / 1048576:.1f} MB")
                    ok += 1
                    done = True
                    break
                os.remove(dest)
                say("         文件校验失败，换下一个镜像")
            except (urllib.error.URLError, urllib.error.HTTPError, IOError, OSError) as e:
                say(f"         失败: {e}")
                continue
        if not done:
            failed.append(fname)
            say(f"  [失败] {fname} 所有镜像均不可用")

    return ok, failed


def main():
    # 控制台可能是 GBK 代码页，强制 stdout/stderr 用 UTF-8，避免中文/符号报 UnicodeEncodeError
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    force = "--force" in sys.argv
    print("=" * 62)
    print("  LN-TextAdder 字体下载器 — 下载到: " + FONT_DIR)
    print("=" * 62)
    t0 = time.time()
    ok, failed = fetch_all(force=force)
    print("-" * 62)
    print(f"  完成: 成功 {ok} / {len(FONT_ASSETS)}，耗时 {time.time() - t0:.0f}s")
    if failed:
        print("  以下字体下载失败(不影响节点使用，可稍后重试):")
        for f in failed:
            print("    - " + f)
    print("  提示: 重新执行本脚本会自动跳过已下载成功的字体。")
    print("=" * 62)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
