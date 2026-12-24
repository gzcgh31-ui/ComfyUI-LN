import { app } from "../../scripts/app.js";

// Nodes 2.0 收缩节点统一长度。
// 前端 1.61.5 起，收缩后的节点按标题文字长度收缩，标题长短不同，
// 收缩后的长度就不一样。本功能注入一段样式，把收缩状态的节点宽度
// 固定为设置值，恢复以前一样长的样子。只影响 Nodes 2.0 的显示，
// 节点展开后的原始尺寸不变，旧版画布不受影响。
const ENABLED_SETTING_ID = "ComfyUI-LN.uniformCollapsedWidth";
const WIDTH_SETTING_ID = "ComfyUI-LN.collapsedNodeWidth";
const STYLE_ID = "ln-uniform-collapsed-width-style";
const DEFAULT_WIDTH = 225;
const MIN_WIDTH = 140;
const MAX_WIDTH = 400;

let enabled = true;
let width = DEFAULT_WIDTH;

function normalizeWidth(value) {
    const number = Number(value);
    if (!Number.isFinite(number)) return DEFAULT_WIDTH;
    return Math.min(MAX_WIDTH, Math.max(MIN_WIDTH, Math.round(number)));
}

function applyCollapsedWidth() {
    if (typeof document === "undefined") return;
    let style = document.getElementById(STYLE_ID);
    if (!enabled) {
        style?.remove();
        return;
    }
    if (!style) {
        style = document.createElement("style");
        style.id = STYLE_ID;
        document.head?.appendChild(style);
    }
    const px = `${width}px`;
    style.textContent = `
.lg-node[data-collapsed],
[data-node-id][data-collapsed] {
    --node-width: ${px} !important;
    --node-width-x: ${px} !important;
    width: ${px} !important;
    min-width: ${px} !important;
    max-width: ${px} !important;
}`;
}

app.registerExtension({
    name: "ComfyUI-LN.CollapsedWidth",
    settings: [
        {
            id: ENABLED_SETTING_ID,
            name: "收缩节点统一长度",
            category: ["ComfyUI-LN", "界面", "收缩节点统一长度"],
            tooltip:
                "Nodes 2.0 中节点收缩后统一为同一个长度，不再按标题长短变化。只影响显示，展开后的尺寸不变",
            type: "boolean",
            defaultValue: true,
            onChange: (value) => {
                enabled = value !== false;
                applyCollapsedWidth();
            },
        },
        {
            id: WIDTH_SETTING_ID,
            name: "收缩节点长度",
            category: ["ComfyUI-LN", "界面", "收缩节点长度"],
            tooltip: "收缩节点统一长度打开时，收缩后节点的宽度（像素）",
            type: "slider",
            defaultValue: DEFAULT_WIDTH,
            attrs: { min: MIN_WIDTH, max: MAX_WIDTH, step: 5 },
            onChange: (value) => {
                width = normalizeWidth(value);
                applyCollapsedWidth();
            },
        },
    ],
    setup() {
        try {
            enabled =
                app.ui?.settings?.getSettingValue?.(ENABLED_SETTING_ID, true) !==
                false;
            width = normalizeWidth(
                app.ui?.settings?.getSettingValue?.(WIDTH_SETTING_ID, DEFAULT_WIDTH),
            );
        } catch {
            enabled = true;
            width = DEFAULT_WIDTH;
        }
        applyCollapsedWidth();
    },
});

// 供测试 harness 直接验证样式注入逻辑
if (typeof window !== "undefined") {
    window.__lnCollapsedWidth = {
        applyCollapsedWidth,
        normalizeWidth,
        setState(nextEnabled, nextWidth) {
            enabled = nextEnabled !== false;
            width = normalizeWidth(nextWidth);
            applyCollapsedWidth();
        },
    };
}
