import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
    RATIOS,
    clamp,
    constrain,
    limitCrops,
    outputGeometry,
    padsFromWidgets,
    toArray,
    toValues,
} from "./lib/outpaint_geometry.js";

const NODE_ID = "LNOutpaintBoard";
const WIDGET_NAME = "ln_outpaint_board";
const LAYOUT_NAME = "layout";
const STYLE_ID = "comfyui-ln-outpaint-board-style";
const MIN_WIDTH = 340;
const MIN_HEIGHT = 440;

/** 正在编辑的画板，用于接收执行事件。 */
const BOARDS = new Set();

/** 上游节点最近一次执行输出的图像，key 为「图 id:节点 id」，避免不同工作流里同 id 节点串图。 */
const IMAGE_CACHE = new Map();

function graphKeyOf(graph) {
    return String(graph?.id ?? "root");
}

function cacheKey(graph, nodeId) {
    return `${graphKeyOf(graph)}:${nodeId}`;
}

/** 按「本图 → 根图 → 子图复合 id 后缀」的顺序找上游节点的执行缓存。 */
function findCachedImages(graph, originId) {
    const own = IMAGE_CACHE.get(cacheKey(graph, originId));
    if (own) return own;
    const root = IMAGE_CACHE.get(cacheKey(app.graph, originId));
    if (root) return root;
    // 子图内节点的执行事件 node id 是「父节点:子节点」复合形态，这里按后缀兜底匹配。
    const prefix = `${graphKeyOf(app.graph)}:`;
    const suffix = `:${originId}`;
    for (const [key, value] of IMAGE_CACHE) {
        if (key.startsWith(prefix) && key.endsWith(suffix)) return value;
    }
    return undefined;
}

/** 已经订阅过 selector 变化的上游控件，避免重复包装。 */
const PATCHED_LOADER_WIDGETS = new WeakSet();

function ensureStyles() {
    if (document.getElementById(STYLE_ID)) return;

    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
        .ln-outpaint {
            display: flex;
            flex-direction: column;
            width: 100%;
            height: 100%;
            min-width: 0;
            min-height: 0;
            /* 节点底部是圆角，面板贴到底会从圆角外露出来，留出一点余量。 */
            padding: 0 0 10px;
            overflow: hidden;
            box-sizing: border-box;
            color: #dddddd;
            font: 12px/1.4 sans-serif;
            user-select: none;
        }
        .ln-outpaint__toolbar {
            display: flex;
            flex: 0 0 auto;
            gap: 6px;
            align-items: center;
            padding: 3px 0;
        }
        .ln-outpaint__button,
        .ln-outpaint__select {
            padding: 3px 8px;
            border: 1px solid #59616d;
            border-radius: 3px;
            background: #30343c;
            color: #dddddd;
            font: inherit;
            line-height: normal;
            box-sizing: border-box;
        }
        .ln-outpaint__button {
            cursor: pointer;
        }
        .ln-outpaint__button[disabled] {
            cursor: default;
            opacity: 0.55;
        }
        .ln-outpaint__select {
            max-width: 104px;
        }
        .ln-outpaint__info {
            margin-left: auto;
            overflow: hidden;
            color: #aaaaaa;
            font-variant-numeric: tabular-nums;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .ln-outpaint__viewport {
            position: relative;
            flex: 1 1 0;
            width: 100%;
            height: 0;
            min-height: 0;
            overflow: hidden;
            border: 1px solid #59616d;
            border-radius: 4px;
            background: #20242b;
            box-sizing: border-box;
            cursor: crosshair;
            touch-action: none;
        }
        .ln-outpaint__canvas {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
        }
    `;
    document.head.appendChild(style);
}

function imageUrl(filename, type = "input", subfolder = "") {
    const query = new URLSearchParams({
        filename: String(filename || ""),
        type,
        rand: String(Date.now()),
    });
    if (subfolder) query.set("subfolder", subfolder);
    return api.apiURL(`/view?${query.toString()}`);
}

const IMAGE_EXTENSION = /\.(png|jpe?g|webp|gif|bmp|tiff?|avif)$/i;
const LOADER_CLASSES = ["LoadImage", "LoadImageOutput", "LoadImageGoohai"];

/** 解析加载图像类控件的值：支持 `[input]` 标注、子目录、clipspace 与 blake3 资源哈希。 */
function splitImageValue(value, defaultType = "input") {
    let raw = String(value || "").trim().replaceAll("\\", "/");
    if (!raw || raw === "无") return null;
    if (raw.startsWith("blake3:")) {
        return { type: defaultType, subfolder: "", filename: raw, hash: true };
    }
    const annotated = raw.match(/\[(input|output|temp)\]\s*$/);
    const type = annotated?.[1] || defaultType;
    if (annotated) raw = raw.slice(0, annotated.index).trim();
    const parts = raw.split("/");
    const filename = parts.pop();
    const subfolder = parts.join("/");
    if (!filename || !IMAGE_EXTENSION.test(filename)) return null;
    return { type, subfolder, filename, hash: false };
}

/** 孤海加载图像的 crop 控件：{"image": <控件原值>, "rect": [x, y, w, h]}（归一化）。 */
function cropRectOf(loader, rawValue) {
    const widget = loader?.widgets?.find((item) => item.name === "crop");
    if (!widget?.value) return null;
    try {
        const settings = JSON.parse(widget.value);
        if (!settings || typeof settings !== "object" || settings.image !== rawValue) return null;
        const rect = settings.rect;
        if (!Array.isArray(rect) || rect.length !== 4 || !rect.every(Number.isFinite)) return null;
        if (!(rect[2] > 0) || !(rect[3] > 0)) return null;
        return rect;
    } catch (_) {
        return null;
    }
}

/**
 * 从上游节点解析出可预览的图像文件。
 * 不限于 LoadImage：任何带 image 控件且值是图片路径的节点都能预览（含孤海加载器与 clipspace）。
 */
function loaderImage(loader) {
    const className = loader?.comfyClass ?? loader?.type;
    const widget = loader?.widgets?.find((item) => ["image", "图像"].includes(item.name));
    if (!widget) return null;
    const value = String(widget.value ?? "");
    const isLoader = LOADER_CLASSES.includes(className) || /LoadImage|加载图像/i.test(String(className || ""));
    if (!value || value === "无") return isLoader ? { empty: true } : null;
    const file = splitImageValue(value, className === "LoadImageOutput" ? "output" : "input");
    if (!file) return null;
    const crop = cropRectOf(loader, value);
    return {
        key: `${file.type}|${file.subfolder}|${file.filename}|${JSON.stringify(crop)}`,
        url: imageUrl(file.filename, file.type, file.subfolder),
        crop,
        empty: false,
    };
}

function subscribeCache() {
    api.addEventListener("executed", ({ detail }) => {
        const images = detail?.output?.images;
        if (!Array.isArray(images) || !images.length) return;
        IMAGE_CACHE.set(cacheKey(app.graph, detail.node), { images, stamp: Date.now() });
        for (const board of BOARDS) board.onExecutedNode(String(detail.node));
    });
    api.addEventListener("execution_success", ({ detail }) => {
        const promptId = detail?.prompt_id;
        if (!promptId) return;
        for (const board of BOARDS) board.onPromptFinished(promptId);
    });
}

subscribeCache();

function createBoard(node) {
    ensureStyles();

    const root = document.createElement("div");
    root.className = "ln-outpaint";

    const toolbar = document.createElement("div");
    toolbar.className = "ln-outpaint__toolbar";

    const loadButton = document.createElement("button");
    loadButton.type = "button";
    loadButton.className = "ln-outpaint__button";
    loadButton.textContent = "载入上游";
    loadButton.title = "重新读取上游图像（加载图像节点直接读文件，其他上游读最近一次执行结果）";

    const resetButton = document.createElement("button");
    resetButton.type = "button";
    resetButton.className = "ln-outpaint__button";
    resetButton.textContent = "复位";
    resetButton.title = "把四条边清零";

    const ratioSelect = document.createElement("select");
    ratioSelect.className = "ln-outpaint__select";
    ratioSelect.title = "扩展后的输出宽高比";
    ratioSelect.setAttribute("aria-label", "输出宽高比");
    for (const label of RATIOS) {
        const option = document.createElement("option");
        option.value = label;
        option.textContent = label;
        ratioSelect.append(option);
    }

    const info = document.createElement("span");
    info.className = "ln-outpaint__info";

    toolbar.append(loadButton, resetButton, ratioSelect, info);

    const viewport = document.createElement("div");
    viewport.className = "ln-outpaint__viewport";
    const canvas = document.createElement("canvas");
    canvas.className = "ln-outpaint__canvas";
    viewport.append(canvas);
    root.append(toolbar, viewport);

    const state = {
        node,
        root,
        viewport,
        canvas,
        loadButton,
        resetButton,
        ratioSelect,
        info,
        widget: null,
        image: null,
        imageKey: "",
        imageToken: 0,
        hint: "",
        pads: { left: 0, right: 0, top: 0, bottom: 0 },
        translated: false,
        zoom: 1,
        pan: { x: 0, y: 0 },
        pointer: null,
        anchor: null,
        anchorSample: null,
        hoverFrame: 0,
        drag: null,
        move: null,
        panDrag: null,
        layout: null,
        displayFrame: 0,
        writing: false,
        disposed: false,
        promptId: "",
        historyPrompt: "",
        signature: "",
        snapped: null,
    };

    const widgetOf = (name) => node.widgets?.find((item) => item.name === name);
    const unitOf = () => (widgetOf("unit")?.value === "像素" ? "像素" : "百分比");
    const numberValue = (name) => {
        const value = Number(widgetOf(name)?.value);
        return Number.isFinite(value) ? value : 0;
    };
    const maxSide = () => Math.max(0, Math.round(numberValue("max_side")));
    const multiple = () => Math.max(0, Math.round(numberValue("multiple")));
    const imageWidth = () => state.image?.naturalWidth || state.image?.width || 0;
    const imageHeight = () => state.image?.naturalHeight || state.image?.height || 0;

    function setWidget(name, value) {
        const item = widgetOf(name);
        if (!item) return;
        const next = Math.round(Number(value) || 0);
        if (item.value === next) return;
        item.value = next;
        item.callback?.(next);
    }

    function writeWidgets(values) {
        const unit = unitOf();
        const iw = imageWidth();
        const ih = imageHeight();
        for (const key of Object.keys(state.pads)) {
            const base = key === "left" || key === "right" ? iw : ih;
            const pixels = Math.round(values[key]);
            setWidget(key, unit === "百分比" ? Math.round((pixels * 100) / Math.max(1, base)) : pixels);
        }
    }

    function writeLayout(values, translated) {
        const item = widgetOf(LAYOUT_NAME);
        if (!item) return;
        item.value = JSON.stringify({
            source: [imageWidth(), imageHeight()],
            ratio: ratioSelect.value,
            unit: unitOf(),
            pads: toArray(values),
            translated: !!translated,
        });
    }

    function readLayout() {
        try {
            const data = JSON.parse(widgetOf(LAYOUT_NAME)?.value || "null");
            if (!data || typeof data !== "object") return null;
            const pads = data.pads;
            if (!Array.isArray(pads) || pads.length !== 4 || !pads.every((value) => Number.isFinite(value))) {
                return null;
            }
            const source = Array.isArray(data.source) ? data.source.map(Number) : null;
            return {
                pads,
                source,
                translated: data.translated === true,
                ratio: RATIOS.includes(data.ratio) ? data.ratio : "自由比例",
            };
        } catch (_) {
            return null;
        }
    }

    function layoutMatches(layout) {
        if (!layout?.source || layout.source.length !== 2) return false;
        return Math.round(layout.source[0]) === imageWidth() && Math.round(layout.source[1]) === imageHeight();
    }

    function padsFromControls() {
        const [left, right, top, bottom] = padsFromWidgets(
            unitOf(),
            [numberValue("left"), numberValue("right"), numberValue("top"), numberValue("bottom")],
            imageWidth(),
            imageHeight(),
        );
        return { left, right, top, bottom };
    }

    function current() {
        const layout = readLayout();
        if (layout && layoutMatches(layout)) {
            return { values: toValues(layout.pads.map((value) => Math.round(value))), translated: layout.translated };
        }
        return { values: padsFromControls(), translated: false };
    }

    /** 后端实际会用的 pads：未平移时还会套一层 90% 保底裁剪。 */
    function displayValues() {
        const { values, translated } = current();
        if (translated) return { ...values };
        return limitCrops(values, imageWidth(), imageHeight());
    }

    function applyPads(values, translated, { sync = false } = {}) {
        if (!state.image || state.disposed) return;
        const rounded = {
            left: Math.round(values.left),
            right: Math.round(values.right),
            top: Math.round(values.top),
            bottom: Math.round(values.bottom),
        };
        state.writing = true;
        try {
            writeLayout(rounded, translated);
            if (sync) writeWidgets(rounded);
            state.pads = rounded;
            state.translated = !!translated;
            state.signature = JSON.stringify([unitOf(), toArray(rounded), ratioSelect.value, !!translated]);
        } finally {
            state.writing = false;
        }
        node.setDirtyCanvas?.(true, true);
        draw();
    }

    function commit(values, translated = false, options = {}) {
        applyPads(values, translated, { sync: true, ...options });
    }

    function syncFromControls() {
        if (state.writing || state.disposed || !state.image) return;
        const values = padsFromControls();
        const constrained = constrain(values, imageWidth(), imageHeight(), { ratio: ratioSelect.value });
        const signature = JSON.stringify([unitOf(), toArray(constrained), ratioSelect.value, false]);
        // 控件回调和 onWidgetChanged 会先后各触发一次，这里去重，避免重复写布局。
        if (signature === state.signature) return;
        // 不跳过被改的控件：比例约束修正后的实际值要回写，控件数字才与后端 pads 一致。
        // 回写发生在 writing 保护期内、且控件回调是提交时触发，不会打断用户输入。
        applyPads(constrained, false, { sync: true });
    }

    function handleWidgetChange(name) {
        if (["unit", "left", "right", "top", "bottom"].includes(name)) {
            syncFromControls();
        } else if (["max_side", "multiple", "color"].includes(name)) {
            draw();
        }
    }

    function restore() {
        const layout = readLayout();
        if (layout && layoutMatches(layout)) {
            ratioSelect.value = layout.ratio;
            state.pads = toValues(layout.pads.map((value) => Math.round(value)));
            state.translated = layout.translated;
            state.hint = "";
        } else {
            ratioSelect.value = ratioSelect.value || "自由比例";
            state.pads = padsFromControls();
            state.translated = false;
            state.hint = layout ? "预览尺寸与布局不一致，已按控件值显示" : "";
        }
        draw();
    }

    /** 把孤海加载器的归一化裁剪框应用到预览图上，尺寸与后端裁完的结果一致。 */
    function cropCanvas(img, rect) {
        const iw = img.naturalWidth || img.width;
        const ih = img.naturalHeight || img.height;
        const left = clamp(Math.floor(rect[0] * iw), 0, iw - 1);
        const top = clamp(Math.floor(rect[1] * ih), 0, ih - 1);
        const right = clamp(Math.floor((rect[0] + rect[2]) * iw + 0.5), left + 1, iw);
        const bottom = clamp(Math.floor((rect[1] + rect[3]) * ih + 0.5), top + 1, ih);
        const cropped = document.createElement("canvas");
        cropped.width = right - left;
        cropped.height = bottom - top;
        cropped
            .getContext("2d")
            .drawImage(img, left, top, cropped.width, cropped.height, 0, 0, cropped.width, cropped.height);
        return cropped;
    }

    async function setImage(url, key = "", crop = null, message = "", force = false) {
        if (state.disposed) return;
        if (!url) {
            state.image = null;
            state.imageKey = "";
            state.hint = message || "把「加载图像」的图像输出连到 图像 输入";
            draw();
            return;
        }
        // force 来自「载入上游」按钮：同名文件被覆盖时 key 不变，必须绕过守卫重新加载。
        if (!force && key && key === state.imageKey && state.image) return;
        const token = (state.imageToken += 1);
        await new Promise((resolve) => {
            const img = new Image();
            img.onload = () => {
                if (state.disposed || token !== state.imageToken) return resolve();
                let source = img;
                if (crop) {
                    try {
                        source = cropCanvas(img, crop);
                    } catch (error) {
                        console.error("[LNOutpaintBoard] 裁剪预览失败", error);
                    }
                }
                state.image = source;
                state.imageKey = key;
                state.anchor = null;
                state.anchorSample = null;
                state.drag = null;
                state.move = null;
                state.pan = { x: 0, y: 0 };
                state.hint = "";
                restore();
                resolve();
            };
            img.onerror = () => {
                if (state.disposed || token !== state.imageToken) return resolve();
                state.image = null;
                state.imageKey = "";
                state.hint = "预览加载失败：检查上游图像是否已被移动或删除";
                draw();
                resolve();
            };
            img.src = url;
        });
    }

    function originNode() {
        const input = node.inputs?.find((item) => ["image", "图像"].includes(item.name));
        const link = input?.link ?? input?.links?.[0];
        if (link == null) return null;
        // 优先在节点自己所在的图里查（子图内的链接不在根图上），查不到再回退根图。
        const graph = node.graph ?? app.graph;
        const linkInfo =
            graph?.getLink?.(link) ?? graph?.links?.[link] ??
            app.graph?.getLink?.(link) ?? app.graph?.links?.[link];
        const originId = linkInfo?.origin_id;
        if (originId == null) return null;
        return graph?.getNodeById?.(originId) ?? app.graph?.getNodeById?.(originId) ?? null;
    }

    /** 用户在上游换图/改裁剪时自动刷新预览（每个控件只包装一次回调）。 */
    function watchLoader(loader) {
        for (const name of ["image", "图像", "crop"]) {
            const widget = loader?.widgets?.find((item) => item.name === name);
            if (!widget || PATCHED_LOADER_WIDGETS.has(widget)) continue;
            PATCHED_LOADER_WIDGETS.add(widget);
            const original = widget.callback;
            widget.callback = function (...args) {
                const result = original?.apply(this, args);
                refresh();
                return result;
            };
        }
    }

    async function refresh(force = false) {
        if (state.disposed) return;
        const origin = originNode();
        if (!origin) {
            await setImage(null, "", null, "把「加载图像」的图像输出连到 图像 输入");
            return;
        }
        watchLoader(origin);
        const file = loaderImage(origin);
        if (file?.empty) {
            await setImage(null, "", null, "上游「加载图像」还没有选择图片");
            return;
        }
        if (file) {
            await setImage(file.url, `file|${file.key}`, file.crop, "", force);
            return;
        }
        const cached = findCachedImages(node.graph, origin.id);
        if (cached?.images?.length) {
            const reference = cached.images[0];
            await setImage(
                imageUrl(reference.filename, reference.type || "temp", reference.subfolder || ""),
                `exec|${origin.id}|${reference.type || "temp"}|${reference.subfolder || ""}|${reference.filename}`,
                null,
                "",
                force,
            );
            return;
        }
        if (state.promptId && state.historyPrompt !== state.promptId) {
            state.historyPrompt = state.promptId;
            try {
                const response = await api.fetchApi(`/history/${encodeURIComponent(state.promptId)}`);
                if (response.ok) {
                    const history = await response.json();
                    const images = history?.[state.promptId]?.outputs?.[origin.id]?.images;
                    if (Array.isArray(images) && images.length) {
                        IMAGE_CACHE.set(cacheKey(node.graph, origin.id), { images, stamp: Date.now() });
                        await refresh(force);
                        return;
                    }
                }
            } catch (_) {
                /* 历史读取失败时保留下面的提示，不打断编辑。 */
            }
        }
        await setImage(null, "", null, "上游不是加载图像节点：运行一次工作流后会显示它的结果");
    }

    function drawHint(ctx, rect, text) {
        ctx.fillStyle = "#9aa4af";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(text, rect.width / 2, rect.height / 2);
    }

    function draw() {
        try {
            paint();
        } catch (error) {
            // 画布异常不应该连累节点本身，留一条可排查的日志。
            console.error("[LNOutpaintBoard] 绘制失败", error);
        }
    }

    function paint() {
        if (state.disposed) return;
        const ctx = canvas.getContext("2d");
        const rect = viewport.getBoundingClientRect();
        if (!root.isConnected || rect.width <= 0 || rect.height <= 0) return;

        const dpr = Math.max(1, window.devicePixelRatio || 1);
        // 给 canvas.width/height 赋值会清空并重分配后备缓冲，只在尺寸真的变化时才赋值。
        const targetWidth = Math.max(1, Math.round(rect.width * dpr));
        const targetHeight = Math.max(1, Math.round(rect.height * dpr));
        if (canvas.width !== targetWidth) canvas.width = targetWidth;
        if (canvas.height !== targetHeight) canvas.height = targetHeight;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, rect.width, rect.height);
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";

        const img = state.image;
        if (!img) {
            state.layout = null;
            info.textContent = "—";
            drawHint(ctx, rect, state.hint || "把「加载图像」的图像输出连到 图像 输入");
            return;
        }

        const iw = imageWidth();
        const ih = imageHeight();
        const values = state.move ? { ...state.pads } : displayValues();
        const geometry = outputGeometry(iw, ih, toArray(values), maxSide(), multiple());
        const totalW = iw + values.left + values.right;
        const totalH = ih + values.top + values.bottom;

        const fit = Math.min(rect.width / Math.max(1, iw * 1.4), rect.height / Math.max(1, ih * 1.4));
        const outputFit = Math.min(
            Math.max(1, rect.width - 4) / Math.max(1, totalW),
            Math.max(1, rect.height - 4) / Math.max(1, totalH),
        );
        let scale = Math.min(fit * state.zoom, outputFit);
        let x = (rect.width - totalW * scale) / 2;
        let y = (rect.height - totalH * scale) / 2;

        if (state.move) {
            // 拖动源图时保持输出框不动，才能看出各边 padding 的变化。
            ({ x, y, scale } = state.move.layout);
        } else {
            const anchor = state.anchor;
            if (anchor) {
                const cx = anchor.u * rect.width;
                const cy = anchor.v * rect.height;
                // 以源图中心为锚点，单独扩某条边时输出框只朝那一侧生长。
                const limit = Math.min(
                    outputFit,
                    Math.max(1, cx - 2) / Math.max(1, values.left + iw / 2),
                    Math.max(1, rect.width - cx - 2) / Math.max(1, values.right + iw / 2),
                    Math.max(1, cy - 2) / Math.max(1, values.top + ih / 2),
                    Math.max(1, rect.height - cy - 2) / Math.max(1, values.bottom + ih / 2),
                );
                scale = Math.min(scale, limit);
                x = cx - (values.left + iw / 2) * scale;
                y = cy - (values.top + ih / 2) * scale;
            }
            x += (state.pan.x || 0) * rect.width;
            y += (state.pan.y || 0) * rect.height;
        }

        x = clamp(x, 2, Math.max(2, rect.width - 2 - totalW * scale));
        y = clamp(y, 2, Math.max(2, rect.height - 2 - totalH * scale));

        const color = outpaintColor();
        ctx.save();
        ctx.beginPath();
        ctx.rect(x, y, totalW * scale, totalH * scale);
        ctx.clip();
        ctx.fillStyle = color;
        ctx.fillRect(x, y, totalW * scale, totalH * scale);
        ctx.drawImage(img, x + values.left * scale, y + values.top * scale, iw * scale, ih * scale);
        ctx.restore();

        // 源图区域的细描边：外补色块和原图一眼能分开（裁掉的部分不画）。
        const sourceLeft = Math.max(x, x + values.left * scale);
        const sourceTop = Math.max(y, y + values.top * scale);
        const sourceRight = Math.min(x + totalW * scale, x + (values.left + iw) * scale);
        const sourceBottom = Math.min(y + totalH * scale, y + (values.top + ih) * scale);
        if (sourceRight > sourceLeft && sourceBottom > sourceTop) {
            ctx.strokeStyle = "rgba(255,255,255,0.28)";
            ctx.lineWidth = 1;
            ctx.strokeRect(sourceLeft, sourceTop, sourceRight - sourceLeft, sourceBottom - sourceTop);
        }

        // 青色边框 = 最终输出边界，外扩和裁剪都算在内。
        ctx.strokeStyle = "#4dd0e1";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x, y, totalW * scale, totalH * scale);

        info.textContent = `${geometry.width} × ${geometry.height}`;
        info.title = `源图 ${iw} × ${ih}｜外补后 ${totalW} × ${totalH}`;
        state.layout = {
            x,
            y,
            scale,
            fit,
            zoomLimit: outputFit / Math.max(1e-6, fit),
            iw,
            ih,
            totalW,
            totalH,
            left: values.left,
            right: values.right,
            top: values.top,
            bottom: values.bottom,
        };

        drawSideValues(ctx, rect, values, iw, ih);
        drawAnchor(ctx, x + (totalW * scale) / 2, y + (totalH * scale) / 2, dpr);
        drawPointer(ctx, rect, values);
        state.zoom = Math.min(state.zoom, state.layout.zoomLimit);
    }

    function drawSideValues(ctx, rect, values, iw, ih) {
        const layout = state.layout;
        if (!layout) return;
        const percent = unitOf() === "百分比";
        const centerX = layout.x + (layout.totalW * layout.scale) / 2;
        const centerY = layout.y + (layout.totalH * layout.scale) / 2;
        const bounds = {
            left: layout.x,
            right: layout.x + layout.totalW * layout.scale,
            top: layout.y,
            bottom: layout.y + layout.totalH * layout.scale,
        };
        ctx.save();
        ctx.font = "10px sans-serif";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "rgb(200, 200, 200)";
        ctx.strokeStyle = "#20242b";
        ctx.lineWidth = 3;
        ctx.lineJoin = "round";
        for (const [side, pixels] of Object.entries(values)) {
            const horizontal = side === "left" || side === "right";
            const value = Math.round(percent ? (pixels * 100) / Math.max(1, horizontal ? iw : ih) : pixels);
            if (!value) continue;
            const text = String(value);
            const half = ctx.measureText(text).width / 2;
            let sideX = centerX;
            let sideY = centerY;
            if (side === "left") sideX = bounds.left - 7 - half;
            else if (side === "right") sideX = bounds.right + 7 + half;
            else if (side === "top") sideY = bounds.top - 12;
            else sideY = bounds.bottom + 12;
            sideX = clamp(sideX, half + 2, Math.max(half + 2, rect.width - half - 2));
            sideY = clamp(sideY, 8, Math.max(8, rect.height - 8));
            ctx.textAlign = "center";
            ctx.strokeText(text, sideX, sideY);
            ctx.fillText(text, sideX, sideY);
        }
        ctx.restore();
    }

    function drawAnchor(ctx, x, y, dpr) {
        // getImageData 是同步 GPU 读回，悬停重绘时每帧都读很浪费；
        // 按（图像、画布尺寸、采样点、pads、外补色）缓存明暗结果，画面没变就复用。
        const sampleX = clamp(Math.round(x * dpr), 0, canvas.width - 1);
        const sampleY = clamp(Math.round(y * dpr), 0, canvas.height - 1);
        const sampleKey = [
            state.imageKey,
            `${canvas.width}x${canvas.height}`,
            `${sampleX},${sampleY}`,
            `${state.pads.left},${state.pads.top}`,
            outpaintColor(),
        ].join("|");
        let light = false;
        if (state.anchorSample?.key === sampleKey) {
            light = state.anchorSample.light;
        } else {
            try {
                const sample = ctx.getImageData(sampleX, sampleY, 1, 1).data;
                light = sample[0] * 0.2126 + sample[1] * 0.7152 + sample[2] * 0.0722 > 145;
            } catch (_) {
                /* 取不到像素时用双色描边，两种底色都能看清。 */
            }
            state.anchorSample = { key: sampleKey, light };
        }
        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, Math.PI * 2);
        for (const [dx, dy] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
            ctx.moveTo(x + dx * 6, y + dy * 6);
            ctx.lineTo(x + dx * 10, y + dy * 10);
        }
        ctx.strokeStyle = light ? "rgba(255,255,255,.85)" : "rgba(0,0,0,.85)";
        ctx.lineWidth = 3;
        ctx.stroke();
        ctx.strokeStyle = light ? "#111111" : "#ffffff";
        ctx.lineWidth = 1.25;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(x, y, 1, 0, Math.PI * 2);
        ctx.fillStyle = ctx.strokeStyle;
        ctx.fill();
        ctx.restore();
    }

    function drawPointer(ctx, rect, values) {
        if (!state.pointer || state.move || state.panDrag || !state.layout) return;
        const px = state.pointer.clientX - rect.left;
        const py = state.pointer.clientY - rect.top;
        // 只有贴着输出边界时才预览候选框；否则在空白处悬停会冒出一个看起很怪的大框。
        const edges = edgesAt(pointOf(state.pointer), true);
        if (edges.length && !state.drag) {
            const candidate = constrain(valuesWithPointer(state.pointer, edges), imageWidth(), imageHeight(), {
                ratio: ratioSelect.value,
                edges,
                symmetric: state.pointer.shiftKey,
            });
            const layout = state.layout;
            const sourceLeft = layout.x + values.left * layout.scale;
            const sourceTop = layout.y + values.top * layout.scale;
            const sourceRight = sourceLeft + layout.iw * layout.scale;
            const sourceBottom = sourceTop + layout.ih * layout.scale;
            ctx.save();
            ctx.strokeStyle = "#4dd0e1";
            ctx.lineWidth = 1;
            ctx.setLineDash([4, 3]);
            ctx.strokeRect(
                sourceLeft - candidate.left * layout.scale,
                sourceTop - candidate.top * layout.scale,
                (candidate.left + layout.iw + candidate.right) * layout.scale,
                (candidate.top + layout.ih + candidate.bottom) * layout.scale,
            );
            ctx.restore();
        }
        ctx.save();
        ctx.globalCompositeOperation = "difference";
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(px - 7, py);
        ctx.lineTo(px + 7, py);
        ctx.moveTo(px, py - 7);
        ctx.lineTo(px, py + 7);
        ctx.stroke();
        ctx.restore();
    }

    function outpaintColor() {
        const value = widgetOf("color")?.value;
        return /^#[0-9a-f]{6}([0-9a-f]{2})?$/i.test(String(value || "")) ? String(value) : "#808080";
    }

    function pointOf(event) {
        const rect = viewport.getBoundingClientRect();
        const layout = state.layout;
        return {
            x: (event.clientX - rect.left - layout.x) / layout.scale,
            y: (event.clientY - rect.top - layout.y) / layout.scale,
        };
    }

    function edgesAt(point, boundaryOnly = false) {
        const layout = state.layout;
        if (!layout) return [];
        const tolerance = 6 / layout.scale;
        const nearLeft = Math.abs(point.x) <= tolerance;
        const nearRight = Math.abs(point.x - layout.totalW) <= tolerance;
        const nearTop = Math.abs(point.y) <= tolerance;
        const nearBottom = Math.abs(point.y - layout.totalH) <= tolerance;
        const insideY = point.y >= -tolerance && point.y <= layout.totalH + tolerance;
        const insideX = point.x >= -tolerance && point.x <= layout.totalW + tolerance;
        const found = [];
        if ((nearLeft || nearRight) && insideY) found.push(nearLeft ? "left" : "right");
        if ((nearTop || nearBottom) && insideX) found.push(nearTop ? "top" : "bottom");
        if (found.length || boundaryOnly) return found;
        // 外补色块本身也能抓住：只要指针落在这条边的色块里。
        if (point.x < Math.max(0, layout.left)) found.push("left");
        if (point.x > Math.min(layout.totalW, layout.left + layout.iw)) found.push("right");
        if (point.y < Math.max(0, layout.top)) found.push("top");
        if (point.y > Math.min(layout.totalH, layout.top + layout.ih)) found.push("bottom");
        return found;
    }

    function valuesWithPointer(event, edges) {
        const layout = state.layout;
        const point = pointOf(event);
        const values = { ...state.pads };
        if (edges.includes("left")) values.left = Math.round(layout.left - point.x);
        if (edges.includes("right")) values.right = Math.round(point.x - layout.left - layout.iw);
        if (edges.includes("top")) values.top = Math.round(layout.top - point.y);
        if (edges.includes("bottom")) values.bottom = Math.round(point.y - layout.top - layout.ih);
        return values;
    }

    function snap(values, edges, scale) {
        const snapped = new Set();
        for (const side of edges) {
            const threshold = state.snapped?.has(side) ? 14 : 6;
            if (Math.abs(values[side]) * scale <= threshold) {
                values[side] = 0;
                snapped.add(side);
            }
        }
        state.snapped = snapped.size ? snapped : null;
        return values;
    }

    function startDrag(event, edges) {
        const layout = state.layout;
        state.anchor = {
            u: (layout.x + (layout.left + layout.iw / 2) * layout.scale) / Math.max(1, viewport.getBoundingClientRect().width),
            v: (layout.y + (layout.top + layout.ih / 2) * layout.scale) / Math.max(1, viewport.getBoundingClientRect().height),
        };
        state.drag = {
            edges,
            x0: event.clientX,
            y0: event.clientY,
            scale: layout.scale,
            values: { ...state.pads },
            current: { ...state.pads },
        };
        state.snapped = null;
        viewport.setPointerCapture?.(event.pointerId);
    }

    function moveDrag(event) {
        const drag = state.drag;
        const dx = (event.clientX - drag.x0) / drag.scale;
        const dy = (event.clientY - drag.y0) / drag.scale;
        const values = { ...drag.values };
        if (drag.edges.includes("left")) values.left = Math.round(drag.values.left - dx);
        if (drag.edges.includes("right")) values.right = Math.round(drag.values.right + dx);
        if (drag.edges.includes("top")) values.top = Math.round(drag.values.top - dy);
        if (drag.edges.includes("bottom")) values.bottom = Math.round(drag.values.bottom + dy);
        let next = constrain(values, imageWidth(), imageHeight(), {
            ratio: ratioSelect.value,
            edges: drag.edges,
            symmetric: event.shiftKey,
        });
        next = constrain(snap(next, drag.edges, drag.scale), imageWidth(), imageHeight(), {
            ratio: ratioSelect.value,
            edges: drag.edges,
            symmetric: event.shiftKey,
        });
        drag.current = next;
        // 拖动过程中只写布局，不刷控件，避免数字控件重绘拖慢手感。
        applyPads(next, false);
    }

    function startMove(event) {
        const layout = state.layout;
        // 按轴独立判断：某轴有外补或裁剪可重新分配时该轴可拖，单轴外补也能平移。
        const movableH = layout.left !== 0 || layout.right !== 0;
        const movableV = layout.top !== 0 || layout.bottom !== 0;
        if (!movableH && !movableV) return;
        state.move = {
            x0: event.clientX,
            y0: event.clientY,
            scale: layout.scale,
            values: { left: layout.left, right: layout.right, top: layout.top, bottom: layout.bottom },
            layout: { x: layout.x, y: layout.y, scale: layout.scale },
            horizontal: layout.totalW - layout.iw,
            vertical: layout.totalH - layout.ih,
            movableH,
            movableV,
        };
        viewport.setPointerCapture?.(event.pointerId);
    }

    function moveSource(event) {
        const move = state.move;
        const dx = (event.clientX - move.x0) / move.scale;
        const dy = (event.clientY - move.y0) / move.scale;
        // 单轴平移：总量（slack）不变，只在两侧间重新分配。
        // 下限保留负值：单边最多裁掉 90% 源图（至少保留 10% 且至少 1px），
        // 已有的裁剪不会因为一拖就被清零；上限由对侧同样的保留量决定。
        const axis = (first, slack, size, delta, movable) => {
            if (!movable) return first;
            const retain = Math.max(1, Math.floor(size * 0.1));
            const lower = -(size - retain);
            const upper = slack - lower;
            return clamp(Math.round(first + delta), lower, upper);
        };
        const left = axis(move.values.left, move.horizontal, imageWidth(), dx, move.movableH);
        const top = axis(move.values.top, move.vertical, imageHeight(), dy, move.movableV);
        applyPads(
            {
                left,
                right: move.horizontal - left,
                top,
                bottom: move.vertical - top,
            },
            true,
        );
    }

    function startPan(event) {
        const rect = viewport.getBoundingClientRect();
        state.panDrag = {
            pointerId: event.pointerId,
            x0: event.clientX,
            y0: event.clientY,
            pan: { ...state.pan },
            width: rect.width,
            height: rect.height,
            layout: state.layout ? { ...state.layout } : null,
        };
        viewport.setPointerCapture?.(event.pointerId);
        viewport.style.cursor = "grabbing";
    }

    function movePan(event) {
        const pan = state.panDrag;
        if (!pan.layout) return;
        const dx = clamp(
            event.clientX - pan.x0,
            2 - pan.layout.x,
            pan.width - 2 - pan.layout.x - pan.layout.totalW * pan.layout.scale,
        );
        const dy = clamp(
            event.clientY - pan.y0,
            2 - pan.layout.y,
            pan.height - 2 - pan.layout.y - pan.layout.totalH * pan.layout.scale,
        );
        state.pan = { x: (pan.pan.x || 0) + dx / pan.width, y: (pan.pan.y || 0) + dy / pan.height };
        draw();
    }

    function endPan() {
        if (!state.panDrag) return;
        const pointerId = state.panDrag.pointerId;
        state.panDrag = null;
        viewport.style.cursor = "";
        if (viewport.hasPointerCapture?.(pointerId)) viewport.releasePointerCapture(pointerId);
        draw();
    }

    viewport.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || !state.layout || !state.image) return;
        state.pointer = { clientX: event.clientX, clientY: event.clientY, shiftKey: event.shiftKey };
        const point = pointOf(event);
        const layout = state.layout;
        const onImage =
            point.x >= Math.max(0, layout.left) &&
            point.x <= Math.min(layout.totalW, layout.left + layout.iw) &&
            point.y >= Math.max(0, layout.top) &&
            point.y <= Math.min(layout.totalH, layout.top + layout.ih);
        const boundary = edgesAt(point, true);
        if (onImage && !boundary.length) {
            startMove(event);
            event.preventDefault();
            return;
        }
        const edges = edgesAt(point);
        if (!edges.length) return;
        startDrag(event, edges);
        event.preventDefault();
    });

    /** 悬停重绘节流：同一帧内多次 pointermove 只画一次。 */
    function scheduleHoverDraw() {
        if (state.disposed || state.hoverFrame) return;
        state.hoverFrame = requestAnimationFrame(() => {
            state.hoverFrame = 0;
            if (!state.disposed) draw();
        });
    }

    viewport.addEventListener("pointermove", (event) => {
        state.pointer = { clientX: event.clientX, clientY: event.clientY, shiftKey: event.shiftKey };
        if (state.panDrag) {
            movePan(event);
            event.preventDefault();
            return;
        }
        if (state.drag) {
            moveDrag(event);
            event.preventDefault();
        } else if (state.move) {
            moveSource(event);
            event.preventDefault();
        } else {
            scheduleHoverDraw();
        }
    });

    function finishInteraction() {
        const drag = state.drag;
        const move = state.move;
        state.drag = null;
        state.move = null;
        state.snapped = null;
        if (drag) commit(drag.current, false);
        if (move) commit(state.pads, true);
        // 重新以源图中心为锚点，后续拖拽不会因为输出框变大而跳动。
        if (state.layout) {
            const rect = viewport.getBoundingClientRect();
            state.anchor = {
                u: (state.layout.x + (state.layout.left + state.layout.iw / 2) * state.layout.scale) / Math.max(1, rect.width),
                v: (state.layout.y + (state.layout.top + state.layout.ih / 2) * state.layout.scale) / Math.max(1, rect.height),
            };
        }
        draw();
    }

    viewport.addEventListener("pointerup", (event) => {
        const pointerId = event.pointerId;
        if (viewport.hasPointerCapture?.(pointerId)) viewport.releasePointerCapture(pointerId);
        finishInteraction();
    });
    viewport.addEventListener("pointercancel", () => {
        state.drag = null;
        state.move = null;
        state.panDrag = null;
        viewport.style.cursor = "";
        draw();
    });
    viewport.addEventListener("pointerleave", () => {
        if (state.drag || state.move || state.panDrag) return;
        state.pointer = null;
        draw();
    });

    function zoom(event) {
        if (!state.layout) return;
        const limit = Math.max(0.1, state.layout.zoomLimit || 1);
        const factor = event.deltaY < 0 ? 1.1 : 0.9;
        state.zoom = clamp(state.zoom * factor, limit * 0.25, limit);
        state.anchor = null;
        draw();
    }

    // Vue 节点会把预览区上的滚轮/中键事件转给画布，这里在 document 捕获阶段先拦住。
    const navigationEvents = ["wheel", "pointerdown", "pointermove", "pointerup", "pointercancel"];
    function captureNavigation(event) {
        if (state.disposed || !root.isConnected) return;
        if (!event.composedPath().includes(viewport)) return;
        if (event.type === "wheel") {
            event.preventDefault();
            event.stopImmediatePropagation();
            zoom(event);
            return;
        }
        if (event.type === "pointerdown" && event.button === 1) {
            event.preventDefault();
            event.stopImmediatePropagation();
            startPan(event);
            return;
        }
        if (state.panDrag) {
            event.preventDefault();
            event.stopImmediatePropagation();
            if (event.type === "pointermove") movePan(event);
            else endPan();
        }
    }
    for (const type of navigationEvents) {
        document.addEventListener(type, captureNavigation, { capture: true, passive: false });
    }

    viewport.addEventListener("auxclick", (event) => {
        if (event.button === 1) event.preventDefault();
    });

    loadButton.addEventListener("click", (event) => {
        event.stopPropagation();
        loadButton.disabled = true;
        refresh(true).finally(() => {
            loadButton.disabled = false;
        });
    });

    resetButton.addEventListener("click", (event) => {
        event.stopPropagation();
        state.anchor = null;
        state.zoom = 1;
        state.pan = { x: 0, y: 0 };
        if (state.image) commit({ left: 0, right: 0, top: 0, bottom: 0 }, false);
    });

    ratioSelect.addEventListener("pointerdown", (event) => event.stopPropagation());
    ratioSelect.addEventListener("change", (event) => {
        event.stopPropagation();
        if (!state.image) return;
        const { values, translated } = current();
        if (translated) {
            applyPads(values, true, { sync: true });
        } else {
            commit(constrain(values, imageWidth(), imageHeight(), { ratio: ratioSelect.value }), false);
        }
        node.setDirtyCanvas?.(true, true);
    });

    const resizeObserver = new ResizeObserver(() => {
        scheduleDisplayRefresh();
    });
    resizeObserver.observe(viewport);

    function scheduleDisplayRefresh() {
        if (state.disposed || state.displayFrame) return;
        state.displayFrame = requestAnimationFrame(() => {
            state.displayFrame = 0;
            if (!state.disposed) draw();
        });
    }
    window.addEventListener("resize", scheduleDisplayRefresh);

    const originalConnections = node.onConnectionsChange;
    node.onConnectionsChange = function (type, index) {
        const result = originalConnections?.apply(this, arguments);
        refresh();
        return result;
    };

    const originalWidgetChanged = node.onWidgetChanged;
    node.onWidgetChanged = function (name) {
        const result = originalWidgetChanged?.apply(this, arguments);
        if (!state.writing) handleWidgetChange(name);
        return result;
    };

    // 旧版前端不会调用 onWidgetChanged，只能靠控件 callback 兜底。
    for (const name of ["unit", "left", "right", "top", "bottom", "max_side", "multiple", "color"]) {
        const item = widgetOf(name);
        if (!item) continue;
        const original = item.callback;
        item.callback = function () {
            const result = original?.apply(this, arguments);
            if (!state.writing) handleWidgetChange(name);
            return result;
        };
    }

    const originalRemoved = node.onRemoved;
    node.onRemoved = function () {
        if (!state.disposed) {
            state.disposed = true;
            BOARDS.delete(board);
            for (const type of navigationEvents) document.removeEventListener(type, captureNavigation, true);
            window.removeEventListener("resize", scheduleDisplayRefresh);
            cancelAnimationFrame(state.displayFrame);
            cancelAnimationFrame(state.hoverFrame);
            if (state.mountFrame) cancelAnimationFrame(state.mountFrame);
            resizeObserver.disconnect();
            state.image = null;
            root.remove();
            canvas.width = 0;
            canvas.height = 0;
        }
        return originalRemoved?.apply(this, arguments);
    };

    const board = {
        state,
        refresh,
        draw,
        onExecutedNode(nodeId) {
            const origin = originNode();
            if (!origin) return;
            const originId = String(origin.id);
            // 子图内节点的执行事件 id 是「父节点:子节点」复合形态，后缀命中也算上游已执行。
            if (nodeId === originId || nodeId.endsWith(`:${originId}`) || nodeId === String(node.id)) refresh();
        },
        onPromptFinished(promptId) {
            state.promptId = String(promptId);
            refresh();
        },
    };

    BOARDS.add(board);
    state.widget = node.addDOMWidget(WIDGET_NAME, "外补画板", root, {
        serialize: false,
        hideOnZoom: false,
        margin: 4,
        getMinHeight: () => 150,
        onDraw: () => draw(),
        afterResize: () => draw(),
        // Nodes 2.0 用 Vue 渲染节点；不显式声明 surfaces 时自定义 DOM 控件不一定出现在节点里。
        surfaces: { canvas: "shown", vueNode: "shown", panel: "never" },
    });
    state.widget.serialize = false;

    // 节点创建时 DOM 控件还没挂进文档，getBoundingClientRect 全是 0，先重试几帧再画。
    let mountTries = 0;
    function ensureMounted() {
        if (state.disposed) return;
        draw();
        if (!root.isConnected && mountTries < 180) {
            mountTries += 1;
            state.mountFrame = requestAnimationFrame(ensureMounted);
        }
    }

    refresh();
    scheduleDisplayRefresh();
    ensureMounted();
    return board;
}

/** 画板面板自身要占的最小高度（控件行 + 标题/边距）。 */
function boardFloorHeight(node) {
    const width = Number(node?.size?.[0]) || 360;
    let rows = 0;
    for (const widget of node?.widgets ?? []) {
        if (widget.name === WIDGET_NAME) continue;
        if (widget.type === "hidden" || widget.hidden) continue;
        const height = typeof widget.computeSize === "function" ? widget.computeSize(width)?.[1] : 24;
        rows += Number.isFinite(height) && height > 0 ? height : 24;
    }
    return Math.round(rows + 160);
}

/** 给节点挂上画板；重复调用是安全的（V3 节点的 nodeCreated 与 onNodeCreated 都会走到这里）。 */
function attachBoard(node) {
    if (!node || (node.comfyClass ?? node.type) !== NODE_ID) return null;
    if (node.lnOutpaint) return node.lnOutpaint;

    // 节点还没进图时先别加 DOM 控件：Nodes 2.0 的控件由 widget store 渲染，
    // 进图前加的控件拿不到 graph id，会静默不显示。等 onAdded / 下一个任务再加。
    if (!node.graph) {
        if (!node.__lnOutpaintPending) {
            node.__lnOutpaintPending = true;
            const original = node.onAdded;
            node.onAdded = function (...args) {
                const result = original?.apply(this, args);
                attachBoard(this);
                return result;
            };
            queueMicrotask(() => attachBoard(node));
            if (typeof requestAnimationFrame === "function") requestAnimationFrame(() => attachBoard(node));
        }
        return null;
    }

    hideLayoutWidget(node);
    const width = Math.max(Number(node.size?.[0]) || 0, MIN_WIDTH);
    const height = Math.max(Number(node.size?.[1]) || 0, MIN_HEIGHT, boardFloorHeight(node));
    if (typeof node.setSize === "function") node.setSize([width, height]);
    try {
        node.lnOutpaint = createBoard(node);
    } catch (error) {
        console.error("[LNOutpaintBoard] 创建画板失败", error);
        return null;
    }
    console.info(`[LNOutpaintBoard] 画板已挂载（节点 ${node.id}）`);
    return node.lnOutpaint;
}

app.registerExtension({
    name: "ComfyUI-LN.OutpaintBoard",

    // 切换/重载工作流前清空执行缓存：节点 id 在不同工作流间会重复，
    // 不清的话新工作流的画板可能显示上一个工作流的执行图。
    beforeConfigureGraph() {
        IMAGE_CACHE.clear();
    },

    // V3 节点在构造阶段就会调用扩展级 nodeCreated；从工作流恢复、粘贴、复制也都走这里，
    // 而 LGraphNode.prototype.onNodeCreated 只在菜单新建时被调用。
    nodeCreated(node) {
        attachBoard(node);
    },

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_ID) return;

        const originalOnCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = originalOnCreated?.apply(this, arguments);
            attachBoard(this);
            return result;
        };

        const originalOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = originalOnConfigure?.apply(this, arguments);
            attachBoard(this)?.refresh();
            return result;
        };

        const originalOnResize = nodeType.prototype.onResize;
        nodeType.prototype.onResize = function () {
            const result = originalOnResize?.apply(this, arguments);
            this.lnOutpaint?.draw();
            // 节点被拉得太矮时控件行会顶出节点外框，这里把高度顶回最小可用值。
            if (this.lnOutpaint && Number.isFinite(this.size?.[1])) {
                const floor = boardFloorHeight(this);
                if (this.size[1] < floor) {
                    this.size[1] = floor;
                    this.setDirtyCanvas?.(true, true);
                }
            }
            return result;
        };
    },

    async loadedGraphNode(node) {
        attachBoard(node)?.refresh();
    },
});

function hideLayoutWidget(node) {
    const widget = node.widgets?.find((item) => item.name === LAYOUT_NAME);
    if (!widget) return;
    // 属性写入用 try 包一层：不同前端版本对 widget 字段的可写性不完全一致。
    try {
        widget.type = "hidden";
        widget.hidden = true;
        widget.options ??= {};
        widget.options.socketless = true;
        widget.computeSize = () => [0, 0];
        widget.draw = () => {};
        widget.mouse = () => false;
        widget.serializeValue = () => widget.value;
        if (widget.inputEl) widget.inputEl.style.display = "none";
        if (widget.element) widget.element.style.display = "none";
    } catch (error) {
        console.warn("[LNOutpaintBoard] 隐藏布局控件失败，可忽略：", error);
    }
}
