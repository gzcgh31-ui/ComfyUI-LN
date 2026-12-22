import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// 模型下拉悬停预览：在任意 LoRA / Checkpoint / 扩散模型下拉列表
// （官方 LoraLoader、CheckpointLoaderSimple、UNETLoader 等）里把鼠标
// 停在某个模型名字上，旁边浮出与该模型同目录同名的预览图。
// 不依赖单一前端版本的 DOM：靠「文本恰好等于某个模型相对路径」+
// 「位于下拉/菜单类容器内」双重识别，Vue 下拉与 litegraph 菜单都适用。
// 行为参考 ComfyUI-LoRA-Preview（MIT）的菜单悬停浮层，识别方式为 LN 自行实现。

const SETTING_ID = "ComfyUI-LN.ModelHoverPreview";
const FLOAT_SIZE = 300;
const HOVER_DELAY_MS = 250;
const LIST_TTL_MS = 60_000;
const MENU_CLASS_RE = /dropdown|menu|select|popover|overlay|litecontextmenu|listbox|combo/i;
const MENU_ROLES = new Set(["listbox", "menu", "option", "menuitem", "combobox"]);

let enabled = true;
let nameKinds = null; // Map<相对路径, 类别数组> 三类模型（loras/checkpoints/diffusion_models）
let basenameMap = null; // 唯一 basename -> 相对路径（下拉只显示文件名时兜底）
let listLoadedAt = 0;
let listPromise = null;
let listFailedAt = 0;

let floatBox = null;
let floatImg = null;
let floatToken = 0;
let hoverTimer = null;
let currentItem = null;
let currentName = null;
let watchTimer = null;

function classText(el) {
    const cls = el.className;
    return typeof cls === "string" ? cls : "";
}

function isMenuish(el) {
    const role = el.getAttribute?.("role");
    if (role && MENU_ROLES.has(role)) return true;
    return MENU_CLASS_RE.test(classText(el));
}

// 从命中项向上找下拉容器（定位浮层用）；找不到就用命中项本身。
function menuAnchor(item) {
    let el = item.parentElement;
    let anchor = item;
    for (let depth = 0; el && depth < 12; depth++, el = el.parentElement) {
        if (el === document.body) break;
        const role = el.getAttribute?.("role");
        if (role === "listbox" || role === "menu" || /litecontextmenu|dropdown|popover|overlay/i.test(classText(el))) {
            anchor = el;
            // 继续向上找更外层的菜单容器，但别越过整页
            const rect = el.getBoundingClientRect();
            if (rect.height > window.innerHeight * 0.95) break;
        }
    }
    return anchor;
}

function hasMenuAncestor(el) {
    for (let node = el, depth = 0; node && depth < 14; depth++, node = node.parentElement) {
        if (node === document.body) break;
        if (isMenuish(node)) return true;
    }
    return false;
}

async function ensureList() {
    const now = Date.now();
    if (nameKinds && now - listLoadedAt < LIST_TTL_MS) return true;
    if (!nameKinds && now - listFailedAt < LIST_TTL_MS) return false;
    if (listPromise) return listPromise;
    listPromise = (async () => {
        try {
            const response = await api.fetchApi("/ln/model_preview_list");
            if (!response.ok) throw new Error(String(response.status));
            const grouped = await response.json();
            if (!grouped || typeof grouped !== "object") throw new Error("bad list");
            nameKinds = new Map();
            for (const [kind, names] of Object.entries(grouped)) {
                if (!Array.isArray(names)) continue;
                for (const name of names) {
                    if (typeof name !== "string") continue;
                    if (!nameKinds.has(name)) nameKinds.set(name, []);
                    nameKinds.get(name).push(kind);
                }
            }
            basenameMap = new Map();
            for (const name of nameKinds.keys()) {
                const base = name.split(/[\\/]/).pop();
                basenameMap.set(base, basenameMap.has(base) ? null : name);
            }
            listLoadedAt = Date.now();
            return true;
        } catch {
            listFailedAt = Date.now();
            return false;
        } finally {
            listPromise = null;
        }
    })();
    return listPromise;
}

// 返回 {name, kind}：名字只属于一个类别时 kind 就是该类别；同名文件
// 跨类别冲突时前端拿不到下拉所在节点类型，用 kind=auto 让后端按
// loras > checkpoints > diffusion_models 取第一个有预览图的。
function matchName(text) {
    if (!text || !nameKinds) return null;
    let name = null;
    if (nameKinds.has(text)) name = text;
    else {
        // 下拉只显示文件名（不带子目录）时，唯一 basename 才兜底，避免认错
        name = basenameMap?.get(text) || null;
    }
    if (!name) return null;
    const kinds = nameKinds.get(name) || [];
    return { name, kind: kinds.length === 1 ? kinds[0] : "auto" };
}

function findItem(target) {
    if (!(target instanceof Element)) return null;
    let el = target;
    for (let depth = 0; el && depth < 6; depth++, el = el.parentElement) {
        if (el === document.body) break;
        const text = (el.textContent || "").trim();
        if (!text || text.length > 512) continue;
        const hit = matchName(text);
        if (!hit) continue;
        const rect = el.getBoundingClientRect();
        if (rect.height >= 80 || rect.width <= 40) continue;
        if (!hasMenuAncestor(el)) return null;
        return { item: el, name: hit.name, kind: hit.kind };
    }
    return null;
}

function ensureFloat() {
    if (floatBox) return;
    floatBox = document.createElement("div");
    floatBox.style.cssText =
        `position:fixed;z-index:100000;width:${FLOAT_SIZE}px;height:${FLOAT_SIZE}px;` +
        "box-sizing:border-box;padding:4px;border:2px solid #666;border-radius:10px;" +
        "background:#111;pointer-events:none;display:none;box-shadow:0 4px 18px rgba(0,0,0,0.5);";
    floatImg = document.createElement("img");
    floatImg.alt = "";
    floatImg.style.cssText =
        "width:100%;height:100%;object-fit:contain;display:block;max-width:none;";
    floatBox.appendChild(floatImg);
    document.body.appendChild(floatBox);
}

function positionFloat(anchorRect, itemRect) {
    const boxW = FLOAT_SIZE + 12;
    const spaceRight = window.innerWidth - anchorRect.right;
    const spaceLeft = anchorRect.left;
    let left;
    if (spaceRight >= boxW + 8) left = anchorRect.right + 8;
    else if (spaceLeft >= boxW + 8) left = anchorRect.left - boxW - 8;
    else left = Math.max(8, window.innerWidth - boxW - 8);
    const top = Math.min(
        Math.max(8, itemRect.top),
        Math.max(8, window.innerHeight - boxW - 8),
    );
    floatBox.style.left = `${left}px`;
    floatBox.style.top = `${top}px`;
}

function showFloat(name, kind, item) {
    ensureFloat();
    positionFloat(menuAnchor(item).getBoundingClientRect(), item.getBoundingClientRect());
    const token = ++floatToken;
    floatBox.style.display = "none";
    floatImg.onload = () => {
        if (token === floatToken && currentItem === item) {
            floatBox.style.display = "block";
        }
    };
    floatImg.onerror = () => {
        if (token === floatToken) floatBox.style.display = "none";
    };
    floatImg.src = api.apiURL(
        `/ln/model_preview?kind=${encodeURIComponent(kind)}&name=${encodeURIComponent(name)}`,
    );
    // 菜单被关掉（节点移除）时兜底隐藏，别留残影
    clearInterval(watchTimer);
    watchTimer = setInterval(() => {
        if (!currentItem || !currentItem.isConnected) hideFloat();
    }, 250);
}

function hideFloat() {
    floatToken++;
    clearTimeout(hoverTimer);
    hoverTimer = null;
    clearInterval(watchTimer);
    watchTimer = null;
    currentItem = null;
    currentName = null;
    if (floatBox) floatBox.style.display = "none";
}

function scheduleShow(item, name, kind) {
    clearTimeout(hoverTimer);
    hoverTimer = setTimeout(() => {
        if (enabled && currentItem === item && item.isConnected) {
            showFloat(name, kind, item);
        }
    }, HOVER_DELAY_MS);
}

async function onMouseOver(event) {
    if (!enabled) return;
    const target = event.target;
    if (!(target instanceof Element)) return;
    if (floatBox && floatBox.contains(target)) return;
    if (!nameKinds || Date.now() - listLoadedAt >= LIST_TTL_MS) {
        // 还没拉到列表：只在菜单类容器内才去拉，拉到后若鼠标还停在原处再匹配
        if (!hasMenuAncestor(target)) return;
        const ok = await ensureList();
        if (!ok || !enabled || !target.isConnected || !target.matches(":hover")) return;
    }
    const hit = findItem(target);
    if (!hit) {
        if (currentItem && !currentItem.contains(target)) hideFloat();
        return;
    }
    const key = `${hit.kind}:${hit.name}`;
    if (hit.item === currentItem && key === currentName) return;
    currentItem = hit.item;
    currentName = key;
    scheduleShow(hit.item, hit.name, hit.kind);
}

function onMouseOut(event) {
    if (!currentItem) return;
    const to = event.relatedTarget;
    if (to instanceof Element && currentItem.contains(to)) return;
    if (currentItem.contains(event.target)) hideFloat();
}

let attached = false;

function attach() {
    if (attached) return;
    attached = true;
    document.addEventListener("mouseover", onMouseOver, { passive: true });
    document.addEventListener("mouseout", onMouseOut, { passive: true });
    document.addEventListener("click", hideFloat, { passive: true, capture: true });
    document.addEventListener("scroll", hideFloat, { passive: true, capture: true });
    document.addEventListener("keydown", (event) => {
        if (event.key === "Escape") hideFloat();
    });
    window.addEventListener("blur", hideFloat);
    window.addEventListener("resize", hideFloat);
}

app.registerExtension({
    name: "ComfyUI-LN.ModelHoverPreview",
    settings: [
        {
            id: SETTING_ID,
            name: "LN 模型悬停预览",
            type: "boolean",
            defaultValue: true,
            tooltip: "在 LoRA / Checkpoint / 扩散模型下拉列表里悬停时，显示与模型同目录同名的预览图",
            onChange: (value) => {
                enabled = value !== false;
                if (!enabled) hideFloat();
            },
        },
    ],
    async setup() {
        try {
            enabled = app.ui?.settings?.getSettingValue?.(SETTING_ID, true) !== false;
        } catch {
            enabled = true;
        }
        attach();
    },
});
