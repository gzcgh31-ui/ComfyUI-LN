from comfy_api.latest import io

from .face_align import LNFaceAlign
from .face_rectify import LNFaceRectify
from .gpt_image import LNGPTImage2
from .image_compare import LNImageCompare
from .image_concat import LNImageConcat
from .image_title import LNImageTitle
from .is_empty import LNIsEmpty
from .mask_area_condition import LNMaskAreaCondition
from .mask_bounding_box import LNMaskBoundingBox
from .mask_crop import LNMaskCrop
from .outpaint_board import LNOutpaintBoard
from .random_seed import LNRandomSeed
from .remove_solid_color_background import LNRemoveSolidColorBackground
from .stitcher import LNStitcher
from .stitcher_bounding_box import LNStitcherBoundingBox
from .text_adder import LNTextAdder


NODE_CLASSES: tuple[type[io.ComfyNode], ...] = (
    LNFaceAlign,
    LNFaceRectify,
    LNGPTImage2,
    LNImageCompare,
    LNImageConcat,
    LNImageTitle,
    LNIsEmpty,
    LNMaskAreaCondition,
    LNMaskBoundingBox,
    LNMaskCrop,
    LNOutpaintBoard,
    LNRandomSeed,
    LNRemoveSolidColorBackground,
    LNStitcher,
    LNStitcherBoundingBox,
    LNTextAdder,
)


__all__ = [
    "LNFaceAlign",
    "LNFaceRectify",
    "LNGPTImage2",
    "LNImageCompare",
    "LNImageConcat",
    "LNImageTitle",
    "LNIsEmpty",
    "LNMaskAreaCondition",
    "LNMaskBoundingBox",
    "LNMaskCrop",
    "LNOutpaintBoard",
    "LNRandomSeed",
    "LNRemoveSolidColorBackground",
    "LNStitcher",
    "LNStitcherBoundingBox",
    "LNTextAdder",
    "NODE_CLASSES",
]
