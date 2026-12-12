import { app } from "../../scripts/app.js";

const NODE_ID = "LNImageConcat";
// Autogrow 模板生成的动态槽位名形如 image_1、image_2…（或 image1…）。
const AUTOGROW_SLOT_PATTERN = /^image_?\d+$/;

function isAutogrowSlot(input) {
    return AUTOGROW_SLOT_PATTERN.test(input?.name ?? "");
}

/**
 * ComfyUI 前端把 Autogrow 动态槽位追加在静态输入之后渲染，
 * 导致图片接入口排在几个控件行下面。这里把动态槽位移到输入列表最前，
 * 并同步修正已连接连线的 target_slot 索引，保证旧工作流连线不断。
 */
function moveAutogrowSlotsToFront(node) {
    if (!node?.inputs?.length) return;

    const slots = node.inputs.filter(isAutogrowSlot);
    if (!slots.length) return;
    // 槽位已构成输入列表开头的连续区块时无需调整（前端新增槽位可能被追加到末尾）。
    const alreadyFront = slots.every((slot, index) => node.inputs[index] === slot);
    if (alreadyFront) return;

    const rest = node.inputs.filter((input) => !isAutogrowSlot(input));
    node.inputs = [...slots, ...rest];

    const graph = node.graph ?? app.graph;
    node.inputs.forEach((input, index) => {
        if (input.link == null) return;
        // 新版前端 graph.links 是 Map，旧版是普通对象，两种都兼容。
        const links = graph?.links;
        const link = typeof links?.get === "function" ? links.get(input.link) : links?.[input.link];
        if (link) link.target_slot = index;
    });

    if (typeof node.computeSize === "function" && typeof node.setSize === "function") {
        node.setSize(node.computeSize());
    }
    graph?.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "ComfyUI-LN.ImageConcat",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_ID) return;

        const originalOnCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            originalOnCreated?.apply(this, arguments);
            moveAutogrowSlotsToFront(this);
        };

        const originalOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            originalOnConfigure?.apply(this, arguments);
            moveAutogrowSlotsToFront(this);
        };

        const originalOnConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            originalOnConnectionsChange?.apply(this, arguments);
            // 前端新增 Autogrow 槽位可能在本回调之后发生，下一帧再校正顺序。
            requestAnimationFrame(() => moveAutogrowSlotsToFront(this));
        };
    },
});
