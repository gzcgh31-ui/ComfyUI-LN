from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .nodes import NODE_CLASSES


WEB_DIRECTORY = "./web"


class ComfyUILNExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return list(NODE_CLASSES)


async def comfy_entrypoint() -> ComfyUILNExtension:
    return ComfyUILNExtension()


__all__ = ["WEB_DIRECTORY", "comfy_entrypoint"]
