import { app } from "../../scripts/app.js";

const GPT_IMAGE_NODE_ID = "LNGPTImage2";
const PACKAGE_BADGE_NAME = "ComfyUI-LN";
const SHORT_PACKAGE_BADGE_NAME = "LN";
// 全部 35 个 LN 节点：33 个后端节点与 nodes/*.py 的 node_id 一一对应，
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
    "LNPreviewAsTextNode",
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

// 给 LN 节点加金色 LN 徽章：优先前端原生 LGraphBadge（画布与 Nodes 2.0
// Vue 标题都渲染，位置在标题栏右上）；没有构造器时克隆已有徽章对象改字改色；
// 两者都没有才降级为画布自绘（Vue 下无徽章，标题后缀 LN 仍在）。
function applyLnBadge(node, final = false) {
    if (!isBrandedNode(node) || node.__lnBadgeAdded) return;
    node.__lnBadgeAdded = true;
    try {
        if (!Array.isArray(node.badges)) node.badges = [];
        const BadgeCtor = globalThis.LGraphBadge ?? globalThis.window?.LGraphBadge;
        if (typeof BadgeCtor === "function") {
            node.badges.push(styleLnBadge(new BadgeCtor({
                text: SHORT_PACKAGE_BADGE_NAME,
                fgColor: LN_BADGE_FG,
                bgColor: LN_BADGE_BG,
            })));
            return;
        }
        const existing = node.badges
            .map((entry) => {
                try {
                    return typeof entry === "function" ? entry() : entry;
                } catch {
                    return null;
                }
            })
            .find((badge) => badge && typeof badge === "object");
        if (existing) {
            const clone = styleLnBadge(
                Object.assign(Object.create(Object.getPrototypeOf(existing)), existing),
            );
            node.badges.push(() => clone);
            return;
        }
    } catch {
        // 落到画布降级。
    }
    if (!final) {
        // 核心徽章可能还没挂上，等 schedule 的第二次调用再决定降级。
        node.__lnBadgeAdded = false;
        return;
    }
    installCanvasLnBadge(node);
}

function isBrandedNode(node) {
    return BRANDED_NODE_IDS.has(node.comfyClass ?? node.type);
}

function replacePackageBadgeText(badge) {
    if (!badge || typeof badge.text !== "string") return badge;

    const suffix = ` ${SHORT_PACKAGE_BADGE_NAME}`;
    if (badge.text === SHORT_PACKAGE_BADGE_NAME) {
        badge.text = PACKAGE_BADGE_NAME;
    } else if (badge.text.endsWith(suffix)) {
        badge.text = `${badge.text.slice(0, -suffix.length)} ${PACKAGE_BADGE_NAME}`;
    }
    return badge;
}

function applyPackageBadgeName(node) {
    if (!isBrandedNode(node) || !Array.isArray(node.badges)) return;

    // 只在真的改了徽标时才重绘画布：schedulePackageBadgeName 会调两次，
    // 第二次通常无变化，不该再触发一次全画布重绘。
    let changed = false;
    for (let index = 0; index < node.badges.length; index += 1) {
        const badgeEntry = node.badges[index];
        if (typeof badgeEntry !== "function") {
            const before = badgeEntry?.text;
            replacePackageBadgeText(badgeEntry);
            if (badgeEntry?.text !== before) changed = true;
            continue;
        }
        if (wrappedBadgeGetters.has(badgeEntry)) continue;

        const originalGetter = badgeEntry;
        const brandedGetter = function (...args) {
            return replacePackageBadgeText(originalGetter.apply(this, args));
        };
        wrappedBadgeGetters.add(brandedGetter);
        node.badges[index] = brandedGetter;
        changed = true;
    }

    if (changed) app.graph?.setDirtyCanvas(true, true);
}

function schedulePackageBadgeName(node) {
    queueMicrotask(() => {
        applyPackageBadgeName(node);
        applyLnBadge(node);
    });
    if (typeof requestAnimationFrame === "function") {
        requestAnimationFrame(() => {
            applyPackageBadgeName(node);
            applyLnBadge(node, true);
        });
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
        schedulePackageBadgeName(node);
    },

    loadedGraphNode(node) {
        applyNodeStyle(node);
        schedulePackageBadgeName(node);
    },
});
