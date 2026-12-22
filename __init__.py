try:
    from typing import override
except ImportError:  # Python < 3.12：typing_extensions 由 ComfyUI 环境自带，实在没有也不影响运行
    try:
        from typing_extensions import override
    except ImportError:
        def override(func):
            return func

from comfy_api.latest import ComfyExtension, io

from .nodes import NODE_CLASSES

try:
    from .nodes import model_preview as _model_preview

    _model_preview.register_routes()
except Exception:
    pass


WEB_DIRECTORY = "./web"


class ComfyUILNExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return list(NODE_CLASSES)


async def comfy_entrypoint() -> ComfyUILNExtension:
    return ComfyUILNExtension()


__all__ = ["WEB_DIRECTORY", "comfy_entrypoint"]
