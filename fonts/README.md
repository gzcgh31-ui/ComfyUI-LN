# 随包字体

本目录存放 LN-文字添加（LN-TextAdder）节点使用的字体。
节点只扫描本目录：文件夹里有什么字体，字体下拉框里就列什么字体，
以「字体名 (随包)」的形式出现；不读取系统字体。
想用自己的字体，把字体文件（.ttf/.otf/.ttc/.otc）放进本目录后重启 ComfyUI 即可。
本目录为空时，首次使用 LN-文字添加会自动下载默认字体（思源黑体-常规，约 16MB）到本目录；下载失败才回退 PIL 内置默认字体（中文可能显示为方框），请至少保留一个中文字体；
旧工作流里选定的字体若已不在本目录中，会自动改用本目录中的第一个字体。

## 获取字体

在插件根目录运行下载脚本（使用 ComfyUI 的 Python 环境）：

```powershell
python _download_fonts.py
```

脚本会下载以下开源字体，已存在的会自动跳过：

| 文件 | 字体 | 用途 |
| --- | --- | --- |
| 思源黑体-常规.otf | Noto Sans SC Regular | 通用无衬线中文 |
| 思源黑体-粗体.otf | Noto Sans SC Bold | 强调/标题 |
| 思源宋体-常规.otf | Noto Serif SC Regular | 旁白/正文衬线 |
| 霞鹜文楷-Regular.ttf | LXGW WenKai | 手写感楷体 |
| 霞鹜文楷-Medium.ttf | LXGW WenKai Medium | 手写感偏粗 |
| 站酷快乐体.ttf | ZCOOL KuaiLe | 圆润可爱 |
| 马善政毛笔体.ttf | Ma Shan Zheng | 毛笔书法 |
| 志莽行书.ttf | Zhi Mang Xing | 行书手写 |
| Inter-Bold.ttf | Inter Bold | 现代无衬线西文 |
| BebasNeue-Regular.ttf | Bebas Neue | 高瘦大写西文 |

也可以手动把任意 `.ttf` / `.ttc` / `.otf` / `.otc` 字体文件放进本目录，
重启 ComfyUI 后即可在下拉框中选择。不想要的字体文件可以直接删除。

## 许可

随包字体均为开源字体，许可信息见插件根目录的 `THIRD_PARTY_NOTICES.md`。
其中 Noto Sans/Serif CJK 与 LXGW WenKai、ZCOOL KuaiLe、Ma Shan Zheng、
Zhi Mang Xing、Inter、Bebas Neue 均采用 SIL Open Font License 1.1。
