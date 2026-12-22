import { app } from "../../scripts/app.js";

const GPT_IMAGE_NODE_ID = "LNGPTImage2";
const PACKAGE_BADGE_NAME = "ComfyUI-LN";
const SHORT_PACKAGE_BADGE_NAME = "LN";
// 全部 32 个 LN 节点，与 nodes/*.py 的 node_id 一一对应。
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
]);
const wrappedBadgeGetters = new WeakSet();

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
    queueMicrotask(() => applyPackageBadgeName(node));
    if (typeof requestAnimationFrame === "function") {
        requestAnimationFrame(() => applyPackageBadgeName(node));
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
