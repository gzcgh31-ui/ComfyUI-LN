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

// 标题呈现：「中文名 + 紧跟其后的 LN 徽章」，如「图像与遮罩预览 [LN]」。
// 标题文本只含中文名（去 LN 后缀），徽章由本文件绘制/注入，紧贴名字右侧；
// display_name 保留「中文名 LN」用于搜索/菜单。
// 前端原生来源徽章（标题栏上方右侧、深色 LN）必须抑制，否则两个 LN：
// 画布路径覆盖 node.drawBadges 只画扩展徽章（原生 id/生命周期/来源行不画；
// id 徽章默认关、LN 节点无生命周期文本，实际只去掉来源 LN）；
// Vue 路径隐藏 core 组里文字为 LN 的徽章元素。
const BADGE_BG = "#f5f5f0";
const BADGE_FG = "#14323e";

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

// 清掉旧版本（v3.15.0–v3.15.2）加进 node.badges 的金色 LN 徽章，
// 只删我们自己加的（金底 #e8c476），其他扩展徽章保留。
const OLD_GOLD_BADGE_BG = "#e8c476";
function removeOwnGoldBadge(node) {
    if (!isBrandedNode(node) || !Array.isArray(node.badges)) return;
    const next = node.badges.filter((entry) => {
        let badge = entry;
        try {
            if (typeof entry === "function") badge = entry();
        } catch {
            return true;
        }
        const isOwnGold =
            badge &&
            (badge.text === SHORT_PACKAGE_BADGE_NAME || badge.text === "ComfyUI-LN") &&
            badge.bgColor === OLD_GOLD_BADGE_BG;
        return !isOwnGold;
    });
    if (next.length !== node.badges.length) {
        node.badges = next;
        app.graph?.setDirtyCanvas(true, true);
    }
}

// ---- 画布（litegraph）路径 ----
// LGraphCanvas 在 drawTitleText 之后调用 node.onDrawTitle(ctx)，坐标系为
// 节点本地坐标：标题栏高 30（LiteGraph.NODE_TITLE_HEIGHT），标题文字从
// x=30 起、基线 y=-10，字号 14。徽章紧跟标题文字右侧绘制。
const TITLE_HEIGHT = 30;
const TITLE_TEXT_BASELINE_Y = -10;
const BADGE_FONT = "bold 10px Inter, sans-serif";
const BADGE_HEIGHT = 16;
const BADGE_PAD_X = 5;
const BADGE_GAP = 6;

function drawLnTitleBadge(node, ctx) {
    const title = node.getTitle?.() ?? node.title ?? "";
    if (!title) return;
    ctx.save();
    try {
        ctx.font = node.titleFontStyle || "14px Inter, sans-serif";
        const titleWidth = ctx.measureText(title).width;
        ctx.font = BADGE_FONT;
        const badgeWidth = ctx.measureText(SHORT_PACKAGE_BADGE_NAME).width + BADGE_PAD_X * 2;
        let x = TITLE_HEIGHT + titleWidth + BADGE_GAP;
        const nodeWidth = node.size?.[0] ?? 0;
        if (nodeWidth > 0 && x + badgeWidth > nodeWidth - 4) {
            x = Math.max(TITLE_HEIGHT, nodeWidth - badgeWidth - 4);
        }
        const y = TITLE_TEXT_BASELINE_Y - BADGE_HEIGHT / 2 - 4;
        ctx.fillStyle = BADGE_BG;
        ctx.beginPath();
        if (typeof ctx.roundRect === "function") {
            ctx.roundRect(x, y, badgeWidth, BADGE_HEIGHT, 4);
        } else {
            ctx.rect(x, y, badgeWidth, BADGE_HEIGHT);
        }
        ctx.fill();
        ctx.fillStyle = BADGE_FG;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(SHORT_PACKAGE_BADGE_NAME, x + badgeWidth / 2, y + BADGE_HEIGHT / 2 + 0.5);
    } finally {
        ctx.restore();
    }
}

function installCanvasTitleBadge(node) {
    if (!isBrandedNode(node) || node.__lnTitleBadgeInstalled) return;
    node.__lnTitleBadgeInstalled = true;

    const prevOnDrawTitle = node.onDrawTitle;
    node.onDrawTitle = function (ctx) {
        prevOnDrawTitle?.call(this, ctx);
        drawLnTitleBadge(this, ctx);
    };

    // 抑制原生来源徽章：只画 node.badges 里的扩展徽章，
    // 布局与前端 LGraphNode.drawBadges 一致（标题栏上方右对齐）。
    node.drawBadges = function (ctx, { gap = 2 } = {}) {
        const badgeInstances = (this.badges ?? []).map((badge) =>
            typeof badge === "function" ? badge() : badge,
        );
        if (!badgeInstances.length) return;
        let currentX =
            this.width -
            badgeInstances.reduce((acc, badge) => acc + badge.getWidth(ctx) + gap, 0);
        const y = -(TITLE_HEIGHT + gap);
        for (const badge of badgeInstances) {
            badge.draw(ctx, currentX, y - badge.height);
            currentX += badge.getWidth(ctx) + gap;
        }
    };
}

// ---- Nodes 2.0 Vue 路径 ----
// 节点根元素带 data-node-type，标题在 [data-part="node-title"] 内，
// 原生徽章在 [data-testid="node-badges"] 的 core 组里。
// 无官方注入钩子，用 MutationObserver 限定在 LN 节点范围内处理。
const VUE_BADGE_CLASS = "ln-title-badge";
let vueObserverStarted = false;

function ensureVueBadgeStyle() {
    if (document.getElementById("ln-title-badge-style")) return;
    const style = document.createElement("style");
    style.id = "ln-title-badge-style";
    style.textContent = `
.${VUE_BADGE_CLASS} {
    display: inline-flex;
    align-items: center;
    flex-shrink: 0;
    padding: 1px 5px;
    border-radius: 4px;
    background: ${BADGE_BG};
    color: ${BADGE_FG};
    font-size: 10px;
    font-weight: 700;
    line-height: 14px;
    pointer-events: none;
}`;
    document.head?.appendChild(style);
}

function processVueNodeRoot(root) {
    const type = root.getAttribute?.("data-node-type");
    if (!BRANDED_NODE_IDS.has(type)) return;

    // 注入紧贴标题的 LN 徽章（防重复）
    const titleEl = root.querySelector?.('[data-part="node-title"]');
    if (titleEl && !titleEl.querySelector(`.${VUE_BADGE_CLASS}`)) {
        const textEl = titleEl.firstElementChild;
        if (textEl) {
            // 标题文字容器默认 flex-1 占满宽度，徽章会被推到最右；
            // 改为按内容宽度，徽章才紧贴名字。
            textEl.style.flex = "0 1 auto";
            const badge = document.createElement("span");
            badge.className = VUE_BADGE_CLASS;
            badge.textContent = SHORT_PACKAGE_BADGE_NAME;
            titleEl.appendChild(badge);
        }
    }

    // 隐藏原生 core 来源徽章（文字 LN），组内全隐藏则连组一起隐藏
    const badgesEl = root.querySelector?.('[data-testid="node-badges"]');
    if (badgesEl) {
        for (const group of badgesEl.querySelectorAll('[data-testid^="node-badge-group-"]')) {
            if (group.getAttribute("data-testid") !== "node-badge-group-core") continue;
            let visible = 0;
            for (const badge of group.children) {
                if (badge.textContent?.trim() === SHORT_PACKAGE_BADGE_NAME) {
                    badge.style.display = "none";
                } else if (badge.style.display !== "none") {
                    visible += 1;
                }
            }
            group.style.display = visible ? "" : "none";
        }
    }
}

function scanVueNodes() {
    if (typeof document === "undefined" || !document.querySelectorAll) return;
    for (const root of document.querySelectorAll("[data-node-type]")) {
        processVueNodeRoot(root);
    }
}

function startVueBadgeObserver() {
    if (vueObserverStarted || typeof document === "undefined") return;
    if (typeof MutationObserver === "undefined" || !document.body) return;
    vueObserverStarted = true;
    ensureVueBadgeStyle();
    let scheduled = false;
    const observer = new MutationObserver(() => {
        if (scheduled) return;
        scheduled = true;
        queueMicrotask(() => {
            scheduled = false;
            observer.disconnect();
            try {
                scanVueNodes();
            } finally {
                observer.observe(document.body, { childList: true, subtree: true });
            }
        });
    });
    observer.observe(document.body, { childList: true, subtree: true });
    scanVueNodes();
}

function applyNodeStyle(node) {
    if (node.comfyClass !== GPT_IMAGE_NODE_ID) return;
    if (node.color === "#28506f" && node.bgcolor === "#172b3a") return;

    node.color = "#28506f";
    node.bgcolor = "#172b3a";
    app.graph?.setDirtyCanvas(true, true);
}

function onNode(node) {
    applyNodeStyle(node);
    stripLnTitleSuffix(node);
    removeOwnGoldBadge(node);
    installCanvasTitleBadge(node);
    // 标题可能在 nodeCreated 之后才赋值，下一帧再处理一次。
    queueMicrotask(() => {
        stripLnTitleSuffix(node);
        removeOwnGoldBadge(node);
        installCanvasTitleBadge(node);
    });
    if (typeof requestAnimationFrame === "function") {
        requestAnimationFrame(() => {
            stripLnTitleSuffix(node);
            removeOwnGoldBadge(node);
            installCanvasTitleBadge(node);
        });
    }
}

app.registerExtension({
    name: "ComfyUI-LN.NodeStyle",

    setup() {
        startVueBadgeObserver();
    },

    nodeCreated(node) {
        onNode(node);
    },

    loadedGraphNode(node) {
        onNode(node);
    },
});

// 供测试 harness 直接验证 Vue 处理逻辑
if (typeof window !== "undefined") {
    window.__lnNodeStyle = { processVueNodeRoot, scanVueNodes, BRANDED_NODE_IDS };
}
