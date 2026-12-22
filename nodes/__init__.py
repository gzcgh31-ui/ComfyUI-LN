from comfy_api.latest import io

from .detail_transfer import LNDetailTransfer
from .detector_loader import LNDetectorLoader
from .float_value import LNFloatValue
from .face_align import LNFaceAlign
from .face_rectify import LNFaceRectify
from .face_restore import LNFaceRestore
from .gpt_image import LNGPTImage2
from .image_compare import LNImageCompare
from .image_mask_preview import LNImageMaskPreview
from .image_concat import LNImageConcat
from .image_title import LNImageTitle
from .is_empty import LNIsEmpty
from .krea2_ostris_patch import LNKrea2OstrisEditPatch
from .mask_area_condition import LNMaskAreaCondition
from .mask_bounding_box import LNMaskBoundingBox
from .mask_crop import LNMaskCrop
from .mask_grow_blur import LNMaskGrowBlur
from .ocr_detect import LNOcrDetect
from .outpaint_board import LNOutpaintBoard
from .preview_as_text import LNPreviewAsTextNode
from .preview_bridge import LNPreviewBridge, LNPreviewBridgeLatent
from .random_seed import LNRandomSeed
from .remove_solid_color_background import LNRemoveSolidColorBackground
from .sam_loader import LNSamLoader
from .simple_seg_detector import LNSimpleSegDetector
from .slider import LNSlider
from .stitcher import LNStitcher
from .string_merge import LNStringMerge
from .stitcher_bounding_box import LNStitcherBoundingBox
from .text_adder import LNTextAdder
from .text_redraw import LNTextRedraw
from .watermark import LNWatermark


NODE_CLASSES: tuple[type[io.ComfyNode], ...] = (
    LNDetailTransfer,
    LNDetectorLoader,
    LNFaceAlign,
    LNFaceRectify,
    LNFaceRestore,
    LNGPTImage2,
    LNImageCompare,
    LNImageConcat,
    LNImageTitle,
    LNIsEmpty,
    LNKrea2OstrisEditPatch,
    LNMaskAreaCondition,
    LNMaskBoundingBox,
    LNMaskCrop,
    LNOcrDetect,
    LNOutpaintBoard,
    LNRandomSeed,
    LNRemoveSolidColorBackground,
    LNSamLoader,
    LNSimpleSegDetector,
    LNSlider,
    LNStitcher,
    LNStitcherBoundingBox,
    LNTextAdder,
    LNTextRedraw,
    LNWatermark,
    LNFloatValue,
    LNImageMaskPreview,
    LNStringMerge,
    LNMaskGrowBlur,
    LNPreviewBridge,
    LNPreviewBridgeLatent,
    LNPreviewAsTextNode,
)


__all__ = [
    "LNDetailTransfer",
    "LNDetectorLoader",
    "LNFaceAlign",
    "LNFaceRectify",
    "LNFaceRestore",
    "LNGPTImage2",
    "LNImageCompare",
    "LNImageConcat",
    "LNImageTitle",
    "LNIsEmpty",
    "LNKrea2OstrisEditPatch",
    "LNMaskAreaCondition",
    "LNMaskBoundingBox",
    "LNMaskCrop",
    "LNOcrDetect",
    "LNOutpaintBoard",
    "LNRandomSeed",
    "LNRemoveSolidColorBackground",
    "LNSamLoader",
    "LNSimpleSegDetector",
    "LNSlider",
    "LNStitcher",
    "LNStitcherBoundingBox",
    "LNTextAdder",
    "LNTextRedraw",
    "LNWatermark",
    "LNStringMerge",
    "LNPreviewBridgeLatent",
    "LNPreviewBridge",
    "LNMaskGrowBlur",
    "LNImageMaskPreview",
    "LNFloatValue",
    "LNPreviewAsTextNode",
    "NODE_CLASSES",
]
