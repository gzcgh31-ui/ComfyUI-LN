from __future__ import annotations

import logging
import random
from typing import Any

from comfy_api.latest import io


MAX_SEED = 1125899906842624
SPECIAL_SEEDS = frozenset((-1, -2, -3))

# 使用系统随机源，避免以启动时间戳播种的伪随机序列可预测。
_SERVER_RANDOM = random.SystemRandom()

# 服务端上一次实际使用的种子，供 API 直连时 -2/-3 增减。
_last_server_seed: int | None = None


def new_random_seed() -> int:
    """生成不受其他扩展全局 random 状态影响的服务端随机种，范围与前端一致。"""
    return _SERVER_RANDOM.randint(0, MAX_SEED)


def _normalize_fixed_seed(seed: int) -> int:
    """把非特殊负种子取模映射到 [0, MAX_SEED]，避免下游节点拒绝负种子。"""
    return seed % (MAX_SEED + 1) if seed < 0 else seed


def _find_workflow_node_deep(value: Any, node_id: str) -> dict[str, Any] | None:
    if isinstance(value, dict):
        if str(value.get("id")) == node_id and isinstance(value.get("widgets_values"), list):
            return value
        for child in value.values():
            result = _find_workflow_node_deep(child, node_id)
            if result is not None:
                return result
    elif isinstance(value, list):
        for child in value:
            result = _find_workflow_node_deep(child, node_id)
            if result is not None:
                return result
    return None


def _find_workflow_node(value: Any, node_id: str) -> dict[str, Any] | None:
    """先在顶层 nodes 列表按 id 查找，避免误改子图定义里的同 id 节点。"""
    if isinstance(value, dict):
        nodes = value.get("nodes")
        if isinstance(nodes, list):
            for node in nodes:
                if (
                    isinstance(node, dict)
                    and str(node.get("id")) == node_id
                    and isinstance(node.get("widgets_values"), list)
                ):
                    return node
    return _find_workflow_node_deep(value, node_id)


def _save_server_seed_to_metadata(
    original_seed: int,
    actual_seed: int,
    prompt: Any,
    extra_pnginfo: Any,
    unique_id: Any,
) -> None:
    if unique_id is None:
        logging.warning("LN-随机种无法写回元数据：没有收到节点 ID。")
        return

    full_id = str(unique_id)
    local_id = full_id.rsplit(":", 1)[-1]

    if isinstance(extra_pnginfo, dict):
        workflow = extra_pnginfo.get("workflow", extra_pnginfo)
        workflow_node = _find_workflow_node(workflow, local_id)
        if workflow_node is not None:
            values = workflow_node["widgets_values"]
            if original_seed in values:
                workflow_node["widgets_values"] = [
                    actual_seed if value == original_seed else value
                    for value in values
                ]
            else:
                print(
                    f"[LN-随机种] 警告：工作流节点 {full_id} 的当前种子值不是"
                    f"特殊值 {original_seed}，未写回随机种 {actual_seed}。"
                )
        else:
            logging.warning("LN-随机种无法写回工作流元数据：未找到节点 %s。", full_id)
    else:
        logging.warning("LN-随机种无法写回工作流元数据：没有收到工作流。")

    prompt_node = prompt.get(full_id) if isinstance(prompt, dict) else None
    prompt_inputs = prompt_node.get("inputs") if isinstance(prompt_node, dict) else None
    if isinstance(prompt_inputs, dict) and "seed" in prompt_inputs:
        prompt_inputs["seed"] = actual_seed
    else:
        logging.warning("LN-随机种无法写回 API 提示词元数据：未找到节点 %s。", full_id)


def resolve_server_seed(
    seed: int,
    *,
    prompt: Any = None,
    extra_pnginfo: Any = None,
    unique_id: Any = None,
) -> int:
    """处理直接 API 调用传入特殊值时的 rgthree 兼容回退。

    -2/-3 按本进程上一次实际使用的种子 ±1（前端排队路径由前端计算，
    不会走到这里）；没有上次记录时先随机生成一个作为起点。
    """
    global _last_server_seed
    seed = int(seed)
    if seed not in SPECIAL_SEEDS:
        resolved = _normalize_fixed_seed(seed)
        _last_server_seed = resolved
        return resolved

    original_seed = seed
    if seed == -2 and _last_server_seed is not None:
        seed = (_last_server_seed + 1) % (MAX_SEED + 1)
    elif seed == -3 and _last_server_seed is not None:
        seed = (_last_server_seed - 1) % (MAX_SEED + 1)
    else:
        seed = new_random_seed()
    _last_server_seed = seed
    logging.warning(
        "LN-随机种在服务端收到特殊值 %s；已生成随机种 %s。",
        original_seed,
        seed,
    )
    _save_server_seed_to_metadata(
        original_seed,
        seed,
        prompt,
        extra_pnginfo,
        unique_id,
    )
    return seed


class LNRandomSeed(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNRandomSeed",
            display_name="LN-随机种",
            category="LN/工具",
            description="复现 rgthree 随机种：支持每次随机、固定随机及上次排队值增减。",
            search_aliases=["随机种", "随机种子", "Seed", "Random Seed", "rgthree Seed"],
            inputs=[
                io.Int.Input(
                    "seed",
                    display_name="随机种",
                    default=0,
                    min=-MAX_SEED,
                    max=MAX_SEED,
                    step=1,
                    control_after_generate=False,
                    display_mode=io.NumberDisplay.number,
                    tooltip=(
                        "-1 每次随机；-2 使用上次排队值加一；-3 使用上次排队值减一；"
                        "其他负数会取模映射到非负范围；非负值固定。"
                    ),
                ),
            ],
            outputs=[io.Int.Output("SEED", display_name="随机种")],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo, io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, seed: int) -> int:
        seed = int(seed)
        return new_random_seed() if seed in SPECIAL_SEEDS else _normalize_fixed_seed(seed)

    @classmethod
    def execute(cls, seed: int) -> io.NodeOutput:
        actual_seed = resolve_server_seed(
            seed,
            prompt=cls.hidden.prompt,
            extra_pnginfo=cls.hidden.extra_pnginfo,
            unique_id=cls.hidden.unique_id,
        )
        return io.NodeOutput(actual_seed)
