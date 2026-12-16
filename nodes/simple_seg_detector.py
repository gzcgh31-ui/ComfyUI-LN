"""LN-简易Seg检测: Impact SimpleDetectorForEach behavior plus mask outputs."""

from __future__ import annotations

from comfy_api.latest import io

from .detect_common import (
    dilate_segs,
    is_real_segm_detector,
    make_sam_mask,
    segs_bitwise_and_mask,
    segs_to_combined_mask,
    segs_to_mask_batch,
    segs_to_mask_list,
)

BBoxDetectorType = io.Custom("BBOX_DETECTOR")
SegmDetectorType = io.Custom("SEGM_DETECTOR")
SamModelType = io.Custom("SAM_MODEL")
SegsType = io.Custom("SEGS")


class LNSimpleSegDetector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LNSimpleSegDetector",
            display_name="LN-简易Seg检测",
            category="LN/检测分割",
            description=(
                "简易 Seg 检测（与 Impact Pack 的 SimpleDetectorForEach 相同流程）：先用 bbox 检测器出框生成 SEGS，"
                "再按连接情况细化遮罩——连了 SAM 模型就用 SAM 按框出像素级遮罩；没连 SAM 但连了 segm 检测器就用 segm 遮罩细化；"
                "bbox 与 segm 来自同一个 segm 模型时直接用 segm 结果。输出 SEGS（与 Impact Pack 的 SEGS 格式一致，可接 Detailer）、"
                "合并遮罩、遮罩批量和遮罩列表（每个目标一张全图遮罩，逐个处理用）。不支持批量图像（与 Impact 相同）。"
            ),
            search_aliases=["简易Seg检测", "SimpleDetector", "Seg检测", "检测分割"],
            inputs=[
                BBoxDetectorType.Input(
                    "bbox_detector",
                    display_name="bbox检测器",
                    tooltip="由 LN-检测加载器（或 Impact 的 UltralyticsDetectorProvider）输出的 bbox 检测器，负责在图像中找目标框。",
                ),
                io.Image.Input("image", display_name="图像", tooltip="要检测的图像。不支持批量图像，批量输入会报错（与 Impact Pack 相同）。"),
                io.Float.Input(
                    "bbox_threshold",
                    default=0.5,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_name="框置信度",
                    tooltip="bbox 检测的置信度下限，低于此值的框丢弃。脸部/人体检测常用 0.3~0.5，误检多时调高，漏检时调低。",
                ),
                io.Int.Input(
                    "bbox_dilation",
                    default=0,
                    min=-512,
                    max=512,
                    step=1,
                    display_name="框扩张",
                    tooltip="对 bbox 阶段的矩形遮罩做扩张（正数）或收缩（负数）的像素数，按方形核计算，实际每边约扩张该值的一半。连了 SAM 时此扩张作用在 SAM 细化之前。",
                ),
                io.Float.Input(
                    "crop_factor",
                    default=3.0,
                    min=1.0,
                    max=100.0,
                    step=0.1,
                    display_name="裁切系数",
                    tooltip="每个 SEG 的裁切区域相对检测框的放大倍数：3.0 表示裁切宽高为框的 3 倍（以框中心为中心，超出图像部分自动收回）。下游 Detailer 修复时用这个区域取图。",
                ),
                io.Int.Input(
                    "drop_size",
                    default=10,
                    min=1,
                    max=16384,
                    step=1,
                    display_name="最小尺寸",
                    tooltip="宽或高不大于此像素数的检测框会被丢弃，用来过滤过小的误检。",
                ),
                io.Float.Input(
                    "sub_threshold",
                    default=0.5,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_name="分割阈值",
                    tooltip="第二阶段（SAM 或 segm）的阈值：用 SAM 时是 SAM 遮罩的评分下限（低于下限时取评分最高的一张）；用 segm 时是 segm 检测的置信度下限；bbox 与 segm 同模型时也是 segm 检测的置信度下限。",
                ),
                io.Int.Input(
                    "sub_dilation",
                    default=0,
                    min=-512,
                    max=512,
                    step=1,
                    display_name="分割扩张",
                    tooltip="第二阶段遮罩的扩张（正数）或收缩（负数）像素数：SAM 路径作用在 SAM 合并遮罩上，segm 路径作用在 segm 检测的遮罩上。",
                ),
                io.Int.Input(
                    "sub_bbox_expansion",
                    default=0,
                    min=0,
                    max=1000,
                    step=1,
                    display_name="SAM框扩张",
                    tooltip="只对 SAM 路径生效：送给 SAM 的提示框在检测框基础上每边外扩的像素数。框太紧切掉目标边缘时调大。",
                ),
                io.Float.Input(
                    "sam_mask_hint_threshold",
                    default=0.7,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_name="SAM提示阈值",
                    tooltip="SAM 提示相关参数（与 Impact SimpleDetector 相同）：本节点的 SAM 提示方式固定为中心点加框，此值保留与 Impact 一致的接口，当前不影响结果。",
                ),
                io.Int.Input(
                    "post_dilation",
                    default=0,
                    min=-512,
                    max=512,
                    step=1,
                    display_name="后扩张",
                    optional=True,
                    tooltip="对最终每个 SEG 的遮罩再做一次扩张（正数）或收缩（负数），在裁切区域内进行。修复时想多覆盖一点边缘就调大。",
                ),
                SamModelType.Input(
                    "sam_model_opt",
                    display_name="SAM模型（可选）",
                    optional=True,
                    tooltip="可选：由 LN-SAM加载器输出的 SAM 模型。连上后用 SAM 按检测框出像素级遮罩细化结果（优先级高于 segm 检测器）。不连则只用检测器自身的遮罩。",
                ),
                SegmDetectorType.Input(
                    "segm_detector_opt",
                    display_name="segm检测器（可选）",
                    optional=True,
                    tooltip="可选：由 LN-检测加载器输出的 segm 检测器。没连 SAM 时用它细化遮罩；若它与 bbox 检测器来自同一个 segm 模型，则直接采用 segm 检测结果。连了 SAM 时此输入不生效。",
                ),
            ],
            outputs=[
                SegsType.Output("segs", display_name="segs"),
                io.Mask.Output("combined_mask", display_name="合并遮罩"),
                io.Mask.Output("mask_batch", display_name="遮罩批量"),
                io.Mask.Output(
                    "mask_list",
                    display_name="遮罩列表",
                    is_output_list=True,
                    tooltip="每个检测目标一张全图尺寸遮罩组成的列表，下游节点会逐个处理（如逐个修复/保存）；没有检测到目标时为空列表。",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        bbox_detector,
        image,
        bbox_threshold,
        bbox_dilation,
        crop_factor,
        drop_size,
        sub_threshold,
        sub_dilation,
        sub_bbox_expansion,
        sam_mask_hint_threshold,
        post_dilation=0,
        sam_model_opt=None,
        segm_detector_opt=None,
    ):
        if bbox_detector is None or not callable(getattr(bbox_detector, "detect", None)):
            raise ValueError("bbox检测器无效：请连接 LN-检测加载器输出的 bbox 检测器")
        if len(image) > 1:
            raise ValueError("LN-简易Seg检测不支持批量图像（与 Impact Pack 相同），请逐张处理")
        segm_detector = segm_detector_opt if is_real_segm_detector(segm_detector_opt) else None
        if segm_detector is not None and getattr(segm_detector, "bbox_detector", None) is bbox_detector:
            segs = segm_detector.detect(image, sub_threshold, sub_dilation, crop_factor, drop_size)
        else:
            segs = bbox_detector.detect(image, bbox_threshold, bbox_dilation, crop_factor, drop_size)
            if sam_model_opt is not None:
                mask = make_sam_mask(
                    sam_model_opt,
                    segs,
                    image,
                    "center-1",
                    sub_dilation,
                    sub_threshold,
                    sub_bbox_expansion,
                    sam_mask_hint_threshold,
                    "False",
                )
                segs = segs_bitwise_and_mask(segs, mask)
            elif segm_detector is not None:
                segm_segs = segm_detector.detect(image, sub_threshold, sub_dilation, crop_factor, drop_size)
                mask = segs_to_combined_mask(segm_segs)
                segs = segs_bitwise_and_mask(segs, mask)
        segs = dilate_segs(segs, post_dilation or 0)
        return io.NodeOutput(segs, segs_to_combined_mask(segs), segs_to_mask_batch(segs), segs_to_mask_list(segs))
