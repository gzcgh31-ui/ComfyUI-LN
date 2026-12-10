import { app } from "../../scripts/app.js";

const NODE_ID = "LNSlider";
const FLOAT_STEP = 0.05;

function widgetOf(node, name) {
    return node.widgets?.find((item) => item.name === name);
}

function numberOf(widget, fallback) {
    const value = Number(widget?.value);
    return Number.isFinite(value) ? value : fallback;
}

/**
 * 让数值滑杆跟随「类型 / 最小值 / 最大值」：
 * 整数类型步进 1、显示整数；浮点类型步进 0.05、显示两位小数；
 * 滑杆范围取最小值/最大值（顺序写反时自动互换），数值钳制进范围。
 */
function syncSlider(node) {
    const typeWidget = widgetOf(node, "value_type");
    const minWidget = widgetOf(node, "min_value");
    const maxWidget = widgetOf(node, "max_value");
    const valueWidget = widgetOf(node, "value");
    if (!typeWidget || !minWidget || !maxWidget || !valueWidget) return;

    const isInt = typeWidget.value === "整数";
    let lo = numberOf(minWidget, 0);
    let hi = numberOf(maxWidget, 1);
    if (lo > hi) [lo, hi] = [hi, lo];

    valueWidget.options ??= {};
    valueWidget.options.min = lo;
    valueWidget.options.max = hi;
    valueWidget.options.step = isInt ? 1 : FLOAT_STEP;
    valueWidget.options.precision = isInt ? 0 : 2;

    let value = Math.min(Math.max(numberOf(valueWidget, lo), lo), hi);
    value = isInt ? Math.round(value) : Math.round(Math.round(value / FLOAT_STEP) * FLOAT_STEP * 100) / 100;
    value = Math.min(Math.max(value, lo), hi);
    if (valueWidget.value !== value) {
        valueWidget.value = value;
    }
    node.setDirtyCanvas?.(true, true);
}

function attachSlider(node) {
    if (!node || (node.comfyClass ?? node.type) !== NODE_ID || node.__lnSliderAttached) return;
    node.__lnSliderAttached = true;

    for (const name of ["value_type", "min_value", "max_value", "value"]) {
        const widget = widgetOf(node, name);
        if (!widget) continue;
        const original = widget.callback;
        widget.callback = function () {
            const result = original?.apply(this, arguments);
            syncSlider(node);
            return result;
        };
    }

    const originalWidgetChanged = node.onWidgetChanged;
    node.onWidgetChanged = function (name) {
        const result = originalWidgetChanged?.apply(this, arguments);
        if (["value_type", "min_value", "max_value", "value"].includes(name)) syncSlider(node);
        return result;
    };

    syncSlider(node);
}

app.registerExtension({
    name: "ComfyUI-LN.Slider",

    nodeCreated(node) {
        attachSlider(node);
    },

    async loadedGraphNode(node) {
        attachSlider(node);
    },

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_ID) return;

        const originalOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            originalOnConfigure?.apply(this, arguments);
            attachSlider(this);
            syncSlider(this);
        };
    },
});
