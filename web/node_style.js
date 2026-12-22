import { app } from "../../scripts/app.js";

const GPT_IMAGE_NODE_ID = "LNGPTImage2";
const SHORT_PACKAGE_BADGE_NAME = "LN";
// 全部 34 个 LN 节点：32 个后端节点与 nodes/*.py 的 node_id 一一对应，
// 另加前端虚拟节点 LNSetNode/LNGetNode（web/set_get.js）。
const BRANDED_NODE_IDS = new Set([
    GPT_IMAGE_NODE_ID,
    "LNFaceAlign",
    "LNFaceRectify",
    "LNFaceRestore",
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
    "LNSlider",
    "LNDetectorLoader",
    "LNSamLoader",
    "LNSimpleSegDetector",
    "LNStitcher",
    "LNStitcherBoundingBox",
    "LNTextAdder",
    "LNWatermark",
    "LNFloatValue",
    "LNImageMaskPreview",
    "LNMaskGrowBlur",
    "LNPreviewBridge",
    "LNPreviewBridgeLatent",
    "LNStringMerge",
    "LNTextRedraw",
    "LNDetailTransfer",
    "LNKrea2OstrisEditPatch",
    "LNOcrDetect",
    "LNSetNode",
    "LNGetNode",
]);
const wrappedBadgeGetters = new WeakSet();
// 标题 LN 徽章：香槟金底 + 深色字，与 LN Premium 主题协调，深色标题栏上对比清楚。
const LN_BADGE_BG = "#e8c476";
const LN_BADGE_FG = "#201503";

function styleLnBadge(badge) {
    if (!badge || typeof badge !== "object") return badge;
    badge.text = SHORT_PACKAGE_BADGE_NAME;
    // 不同前端版本的徽章字段名不一，多写几个别名，无害。
    badge.fgColor = LN_BADGE_FG;
    badge.bgColor = LN_BADGE_BG;
    badge.color = LN_BADGE_FG;
    badge.backgroundColor = LN_BADGE_BG;
    badge.textColor = LN_BADGE_FG;
    return badge;
}

// 画布降级：没有原生徽章机制时，在标题栏右端自绘金色圆角徽章。
// 只绘制不拦截事件，不影响拖拽/折叠/改名。
function installCanvasLnBadge(node) {
    if (node.__lnCanvasBadge) return;
    node.__lnCanvasBadge = true;
    const original = node.onDrawForeground;
    node.onDrawForeground = function (ctx, ...args) {
        original?.call(this, ctx, ...args);
        try {
            const width = this.size?.[0] ?? 0;
            if (!width || this.flags?.collapsed) return;
            const pillW = 30;
            const pillH = 16;
            const x = width - pillW - 6;
            const y = -23;
            ctx.save();
            ctx.beginPath();
            if (typeof ctx.roundRect === "function") {
                ctx.roundRect(x, y, pillW, pillH, 8);
            } else {
                ctx.rect(x, y, pillW, pillH);
            }
            ctx.fillStyle = LN_BADGE_BG;
            ctx.fill();
            ctx.fillStyle = LN_BADGE_FG;
            ctx.font = "bold 10px sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(SHORT_PACKAGE_BADGE_NAME, x + pillW / 2, y + pillH / 2 + 0.5);
            ctx.restore();
        } catch {
            // 徽章只是装饰，绘制失败不能影响节点本身。
        }
    };
}

// 标题只显示中文名，LN 只以金色徽章出现一次：画布标题去掉 LN 后缀
// （display_name 保留「中文名 LN」用于搜索/菜单），徽章文本只写 LN，
// 不出现 ComfyUI-LN 字样、不挂第二个徽章。
function isBrandedNode(node) {
    return BRANDED_NODE_IDS.has(node.comfyClass ?? node.type);
}

function stripLnTitleSuffix(node) {
    if (!isBrandedNode(node) || typeof node.title !== "string") return;
    const suffix = ` ${SHORT_PACKAGE_BADGE_NAME}`;
    if (node.title.endsWith(suffix) && node.title.length > suffix.length) {
        node.title = node.title.slice(0, -suffix.length);
    }
}

function resolveBadge(entry) {
    try {
        return typeof entry === "function" ? entry() : entry;
    } catch {
        return null;
    }
}

// 前端原生包徽章（深色 LN）就地改成金色 LN，不再另加；重复的 LN /
// ComfyUI-LN 徽章去掉，只留一个。徽章是 getter 函数时包一层，
// 每次取徽章都套金色样式，防止前端重建徽章后变回深色。
function applyLnBadge(node, final = false) {
    if (!isBrandedNode(node)) return;
    stripLnTitleSuffix(node);
    if (!Array.isArray(node.badges)) node.badges = [];
    let kept = false;
    let changed = false;
    const next = [];
    for (const entry of node.badges) {
        const badge = resolveBadge(entry);
        const text = badge && typeof badge.text === "string" ? badge.text : null;
        const isLnBadge = text === SHORT_PACKAGE_BADGE_NAME || text === "ComfyUI-LN";
        if (isLnBadge && kept) {
            changed = true;
            continue;
        }
        if (isLnBadge) {
            kept = true;
            if (typeof entry === "function") {
                if (wrappedBadgeGetters.has(entry)) {
                    next.push(entry);
                } else {
                    const originalGetter = entry;
                    const styledGetter = function (...args) {
                        return styleLnBadge(originalGetter.apply(this, args));
                    };
                    wrappedBadgeGetters.add(styledGetter);
                    next.push(styledGetter);
                    changed = true;
                }
            } else {
                styleLnBadge(entry);
                next.push(entry);
                changed = true;
            }
            continue;
        }
        next.push(entry);
    }
    node.badges = next;
    if (kept) {
        node.__lnBadgeAdded = true;
        if (changed) app.graph?.setDirtyCanvas(true, true);
        return;
    }
    if (node.__lnBadgeAdded) return;
    try {
        const BadgeCtor = globalThis.LGraphBadge ?? globalThis.window?.LGraphBadge;
        if (typeof BadgeCtor === "function") {
            node.badges.push(styleLnBadge(new BadgeCtor({
                text: SHORT_PACKAGE_BADGE_NAME,
                fgColor: LN_BADGE_FG,
                bgColor: LN_BADGE_BG,
            })));
            node.__lnBadgeAdded = true;
            app.graph?.setDirtyCanvas(true, true);
            return;
        }
    } catch {
        // 落到画布降级。
    }
    if (!final) return;
    node.__lnBadgeAdded = true;
    installCanvasLnBadge(node);
}

function scheduleLnBadge(node) {
    queueMicrotask(() => applyLnBadge(node));
    if (typeof requestAnimationFrame === "function") {
        requestAnimationFrame(() => applyLnBadge(node, true));
    } else {
        applyLnBadge(node, true);
    }
}

function applyNodeStyle(node) {
    if (node.comfyClass !== GPT_IMAGE_NODE_ID) return;
    if (node.color === "#28506f" && node.bgcolor === "#172b3a") return;

    node.color = "#28506f";
    node.bgcolor = "#172b3a";
    app.graph?.setDirtyCanvas(true, true);
}

app.registerExtension({
    name: "ComfyUI-LN.NodeStyle",

    nodeCreated(node) {
        applyNodeStyle(node);
        scheduleLnBadge(node);
    },

    loadedGraphNode(node) {
        applyNodeStyle(node);
        scheduleLnBadge(node);
    },
});
