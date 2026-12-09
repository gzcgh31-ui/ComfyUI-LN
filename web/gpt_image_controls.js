import { app } from "../../scripts/app.js";

const NODE_ID = "LNGPTImage2";
const GPT_IMAGE_2_SIZES = [
    "自动",
    "1024x1024",
    "1024x1536",
    "1536x1024",
    "2048x2048",
    "2048x1152",
    "1152x2048",
    "3840x2160",
    "2160x3840",
    "自定义",
];
const GPT_IMAGE_2_BACKGROUNDS = ["自动", "不透明"];
const GPT_IMAGE_25_BACKGROUNDS = ["自动", "不透明", "透明"];
const GPT_IMAGE_2_QUALITIES = ["低", "中", "高"];
const GPT_IMAGE_25_QUALITIES = ["低", "中", "高", "超高", "最高"];

function findWidget(node, name) {
    return node.widgets?.find((widget) => widget.name === name);
}

function removeLegacyMaskOutput(node) {
    if (!Array.isArray(node.outputs)) return;

    for (let index = node.outputs.length - 1; index >= 0; index -= 1) {
        const output = node.outputs[index];
        const isLegacyMask =
            output?.name === "MASK" ||
            output?.type === "MASK" ||
            output?.label === "透明区域遮罩" ||
            output?.localized_name === "透明区域遮罩";
        if (!isLegacyMask) continue;

        if (typeof node.removeOutput === "function") {
            node.removeOutput(index);
        } else {
            // 子图内节点的链接挂在子图上，优先用节点自己所在的图删链接。
            const graph = node.graph ?? app.graph;
            for (const linkId of output.links || []) {
                graph?.removeLink?.(linkId);
            }
            node.outputs.splice(index, 1);
        }
    }
    (node.graph ?? app.graph)?.setDirtyCanvas?.(true, true);
}

/** 递归收集一个图及其所有子图里的节点（子图挂在图上或子图节点上，两种形态都兼容）。 */
function collectGraphNodes(graph, collected = [], seen = new Set()) {
    if (!graph || seen.has(graph)) return collected;
    seen.add(graph);
    for (const node of graph._nodes || graph.nodes || []) {
        collected.push(node);
        if (node.subgraph) collectGraphNodes(node.subgraph, collected, seen);
    }
    const subgraphs = graph.subgraphs;
    if (subgraphs) {
        const list =
            subgraphs instanceof Map
                ? subgraphs.values()
                : Array.isArray(subgraphs)
                  ? subgraphs
                  : Object.values(subgraphs);
        for (const subgraph of list) collectGraphNodes(subgraph, collected, seen);
    }
    return collected;
}

function ensureControls(node) {
    node.lnUpdateGPTImageControls ??= () => updateModelControls(node);
    chainWidgetCallback(findWidget(node, "model"), node.lnUpdateGPTImageControls);
    chainWidgetCallback(findWidget(node, "size"), node.lnUpdateGPTImageControls);
    node.lnUpdateGPTImageControls();
}

function setComboValues(widget, values) {
    if (!widget) return;

    widget.options ??= {};
    widget.options.values = [...values];
    if (!values.includes(widget.value)) {
        widget.value = values[0];
    }
}

function setWidgetVisible(widget, visible) {
    if (!widget) return;

    // Nodes 2.0 推荐的隐藏方式：widget.hidden。隐藏控件默认仍参与序列化，
    // 自定义宽高在非「自定义」尺寸下切回来时数值还在。
    widget.hidden = !visible;
}

function resizeToWidgets(node) {
    const computed = node.computeSize?.();
    if (!computed) return;

    node.setSize([Math.max(node.size?.[0] || 0, computed[0]), computed[1]]);
    app.graph?.setDirtyCanvas(true, true);
}

function updateModelControls(node) {
    const model = findWidget(node, "model");
    const size = findWidget(node, "size");
    const background = findWidget(node, "background");
    const quality = findWidget(node, "quality");
    const customWidth = findWidget(node, "custom_width");
    const customHeight = findWidget(node, "custom_height");
    if (!model || !size || !background) return;

    const isImage25 = ["gpt-image-2.5-flare", "gpt-image-2.5-sunburst"].includes(model.value);
    setComboValues(size, GPT_IMAGE_2_SIZES);
    setComboValues(
        background,
        isImage25 ? GPT_IMAGE_25_BACKGROUNDS : GPT_IMAGE_2_BACKGROUNDS,
    );
    setComboValues(quality, isImage25 ? GPT_IMAGE_25_QUALITIES : GPT_IMAGE_2_QUALITIES);

    const showCustomSize = size.value === "自定义";
    setWidgetVisible(customWidth, showCustomSize);
    setWidgetVisible(customHeight, showCustomSize);
    resizeToWidgets(node);
}

function chainWidgetCallback(widget, callback) {
    if (!widget || widget.lnCallbackInstalled) return;

    const originalCallback = widget.callback;
    widget.callback = function () {
        const result = originalCallback?.apply(this, arguments);
        callback();
        return result;
    };
    widget.lnCallbackInstalled = true;
}

app.registerExtension({
    name: "ComfyUI-LN.GPTImageControls",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_ID) return;

        const originalOnCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            originalOnCreated?.apply(this, arguments);
            removeLegacyMaskOutput(this);
            ensureControls(this);
        };

        const originalOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            originalOnConfigure?.apply(this, arguments);
            removeLegacyMaskOutput(this);
            setTimeout(() => removeLegacyMaskOutput(this), 0);
        };
    },

    loadedGraphNode(node) {
        if (node.comfyClass !== NODE_ID) return;
        removeLegacyMaskOutput(node);
        ensureControls(node);
    },

    afterConfigureGraph() {
        // 子图里的 GPT 节点不在根图 _nodes 里，递归收集后再处理旧 MASK 输出。
        for (const node of collectGraphNodes(app.graph)) {
            if (node.comfyClass === NODE_ID) {
                removeLegacyMaskOutput(node);
                node.lnUpdateGPTImageControls?.();
            }
        }
    },
});
