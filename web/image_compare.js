import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_ID = "LNImageCompare";
const STYLE_ID = "comfyui-ln-image-compare-style";

function ensureStyles() {
    if (document.getElementById(STYLE_ID)) return;

    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
        .ln-image-compare {
            position: relative;
            width: 100%;
            height: 100%;
            min-width: 0;
            min-height: 0;
            overflow: hidden;
            border: 1px solid #ffffff24;
            border-radius: 6px;
            background: #0d0d0e;
            box-sizing: border-box;
            cursor: crosshair;
            user-select: none;
            isolation: isolate;
        }
        .ln-image-compare img,
        .ln-image-compare__reveal {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
        }
        .ln-image-compare img {
            display: none;
            /* ComfyUI 前端的全局样式（Tailwind preflight）给 img 设了 max-width:100%，
               会把图 A 的盒子钳制到裁剪容器宽度，导致拖动分割线时图 A 被缩小而非裁剪；
               必须显式解除。 */
            max-width: none;
            max-height: none;
            object-fit: contain;
            object-position: center;
            pointer-events: none;
        }
        .ln-image-compare__reveal {
            /* 图 A 容器始终与根元素同尺寸，只用 clip-path 裁剪右侧，
               不再靠改容器宽度 + 给图 A 设像素宽度补偿（后者会被全局 max-width 破坏）。 */
            overflow: hidden;
            clip-path: inset(0 50% 0 0);
            pointer-events: none;
        }
        .ln-image-compare__divider {
            position: absolute;
            top: 0;
            bottom: 0;
            left: 50%;
            width: 1px;
            background: #ffffffe6;
            pointer-events: none;
            z-index: 4;
        }
        .ln-image-compare__divider[hidden] {
            display: none;
        }
        .ln-image-compare__range {
            position: absolute;
            inset: 0;
            width: 100%;
            height: 100%;
            margin: 0;
            opacity: 0;
            cursor: crosshair;
            z-index: 6;
        }
        .ln-image-compare__label {
            position: absolute;
            top: 5px;
            padding: 2px 6px;
            border: 1px solid #ffffff1f;
            border-radius: 3px;
            background: #0009;
            color: #f5f5f5;
            font-size: 11px;
            line-height: 16px;
            pointer-events: none;
            z-index: 3;
        }
        .ln-image-compare__label--a { left: 5px; }
        .ln-image-compare__label--b { right: 5px; }
        .ln-image-compare__status {
            position: absolute;
            bottom: 6px;
            left: 50%;
            max-width: calc(100% - 16px);
            padding: 3px 7px;
            overflow: hidden;
            border-radius: 3px;
            background: #000a;
            color: #ddd;
            font-size: 11px;
            line-height: 16px;
            text-align: center;
            text-overflow: ellipsis;
            white-space: nowrap;
            transform: translateX(-50%);
            pointer-events: none;
            z-index: 2;
        }
        .ln-image-compare__status[hidden] {
            display: none;
        }
    `;
    document.head.appendChild(style);
}

function previewUrl(image) {
    if (!image?.filename) return null;

    // 预览文件名每次保存都带递增计数与随机后缀，本身唯一，无需再加时间戳绕过缓存。
    const query = new URLSearchParams();
    query.set("filename", image.filename);
    query.set("type", image.type || "temp");
    query.set("subfolder", image.subfolder || "");
    return api.apiURL(`/view?${query.toString()}`);
}

function createElement(tagName, className) {
    const element = document.createElement(tagName);
    element.className = className;
    return element;
}

function suppressDefaultPreview(node) {
    // 抑制节点默认的图片预览，避免与对比视图重叠；
    // Nodes 2.0 下 imgs 可能是只读访问器，赋值失败时忽略。
    try {
        node.imgs = [];
    } catch {
        /* 忽略 */
    }
    try {
        node.imageIndex = null;
    } catch {
        /* 忽略 */
    }
}

function syncWidgetWidth(widget, node) {
    const width = node?.size?.[0] ?? node?.width;
    if (!Number.isFinite(width)) return;
    try {
        widget.width = width;
    } catch {
        // Nodes 2.0 的 DOM 控件宽度由框架管理时赋值可能被拒绝，忽略即可。
    }
}

function createComparisonView() {
    const root = createElement("div", "ln-image-compare");
    const imageB = createElement("img", "ln-image-compare__image-b");
    const reveal = createElement("div", "ln-image-compare__reveal");
    const imageA = createElement("img", "ln-image-compare__image-a");
    const divider = createElement("div", "ln-image-compare__divider");
    const range = createElement("input", "ln-image-compare__range");
    const labelA = createElement("span", "ln-image-compare__label ln-image-compare__label--a");
    const labelB = createElement("span", "ln-image-compare__label ln-image-compare__label--b");
    const status = createElement("div", "ln-image-compare__status");
    const resizeObserver = typeof ResizeObserver === "undefined"
        ? null
        : new ResizeObserver(updatePosition);

    imageA.alt = "图像 A";
    imageB.alt = "图像 B";
    labelA.textContent = "图像 A";
    labelB.textContent = "图像 B";
    range.type = "range";
    range.min = "0";
    range.max = "100";
    range.step = "0.1";
    range.value = "50";
    range.setAttribute("aria-label", "拖动以对比图像 A 和图像 B");
    range.title = "左右拖动以对比两张图像";
    divider.hidden = true;

    reveal.appendChild(imageA);
    root.append(imageB, reveal, labelA, labelB, divider, range, status);

    function updatePosition() {
        const position = Number(range.value);
        const width = root.clientWidth;
        if (width <= 0) return;

        const clamped = Math.min(Math.max(position, 0), 100);
        const edge = Math.round((clamped / 100) * width);
        const dividerLeft = Math.min(Math.max(edge, 0), width - 1);
        // 只裁剪图 A 容器的右侧，图 A 本身始终满尺寸渲染，拖动时不会缩放。
        reveal.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
        divider.style.left = `${dividerLeft}px`;
    }

    function showDivider() {
        divider.hidden = false;
    }

    function hideDivider() {
        divider.hidden = true;
    }

    function setStatus(message) {
        status.textContent = message;
        status.hidden = !message;
        status.style.display = message ? "flex" : "none";
    }

    let loadToken = 0;

    function setImages(urlA, urlB) {
        const token = ++loadToken;
        if (!urlA || !urlB) {
            imageA.removeAttribute("src");
            imageB.removeAttribute("src");
            imageA.style.display = "none";
            imageB.style.display = "none";
            hideDivider();
            setStatus("暂无预览");
            return;
        }

        let loaded = 0;
        let failed = false;
        const onLoad = () => {
            if (token !== loadToken) return;
            loaded += 1;
            if (loaded === 2 && !failed) {
                imageA.style.display = "block";
                imageB.style.display = "block";
                showDivider();
                setStatus("");
            }
        };
        const onError = () => {
            if (token !== loadToken) return;
            failed = true;
            imageA.style.display = "none";
            imageB.style.display = "none";
            hideDivider();
            setStatus("预览加载失败");
        };

        setStatus("加载中…");
        imageA.onload = onLoad;
        imageB.onload = onLoad;
        imageA.onerror = onError;
        imageB.onerror = onError;
        imageA.src = urlA;
        imageB.src = urlB;
    }

    function forwardWheelToCanvas(event) {
        const canvas = app.canvas?.canvas;
        if (!canvas) return;

        event.preventDefault();
        event.stopPropagation();
        canvas.dispatchEvent(new WheelEvent("wheel", {
            bubbles: true,
            cancelable: true,
            composed: true,
            view: event.view || window,
            detail: event.detail,
            screenX: event.screenX,
            screenY: event.screenY,
            clientX: event.clientX,
            clientY: event.clientY,
            ctrlKey: event.ctrlKey,
            shiftKey: event.shiftKey,
            altKey: event.altKey,
            metaKey: event.metaKey,
            deltaX: event.deltaX,
            deltaY: event.deltaY,
            deltaZ: event.deltaZ,
            deltaMode: event.deltaMode,
        }));
    }

    function destroy() {
        resizeObserver?.disconnect();
        range.removeEventListener("input", handleInput);
        root.removeEventListener("wheel", forwardWheelToCanvas, true);
        imageA.onload = null;
        imageA.onerror = null;
        imageB.onload = null;
        imageB.onerror = null;
        imageA.removeAttribute("src");
        imageB.removeAttribute("src");
    }

    function handleInput() {
        showDivider();
        updatePosition();
    }

    range.addEventListener("input", handleInput);
    resizeObserver?.observe(root);
    root.addEventListener("wheel", forwardWheelToCanvas, {
        capture: true,
        passive: false,
    });
    updatePosition();
    setStatus("");

    return { root, setImages, setStatus, updatePosition, destroy };
}

app.registerExtension({
    name: "ComfyUI-LN.ImageCompare",

    setup() {
        // 执行失败时 onExecuted 不会触发；在节点上给出提示，避免旧预览误导。
        api.addEventListener("execution_error", (event) => {
            const nodeId = event?.detail?.node_id;
            if (nodeId == null) return;
            const node =
                app.graph?.getNodeById?.(nodeId) ??
                app.graph?._nodes?.find((item) => String(item.id) === String(nodeId));
            node?.lnImageCompare?.setStatus("执行失败，请查看 ComfyUI 控制台日志");
        });
    },

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_ID) return;

        const originalOnCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            originalOnCreated?.apply(this, arguments);
            ensureStyles();

            this.lnImageCompare = createComparisonView();
            const comparisonWidget = this.addDOMWidget(
                "ln_image_compare",
                "图像对比预览",
                this.lnImageCompare.root,
                {
                    serialize: false,
                    hideOnZoom: false,
                    margin: 4,
                    // Nodes 2.0 用 Vue 渲染节点；不显式声明 surfaces 时 DOM 控件可能不显示。
                    surfaces: { canvas: "shown", vueNode: "shown", panel: "never" },
                    getMinHeight: () => 200,
                    onDraw(widget) {
                        syncWidgetWidth(widget, widget.node);
                        widget.node?.lnImageCompare?.updatePosition();
                    },
                    afterResize(node) {
                        syncWidgetWidth(this, node);
                        node?.lnImageCompare?.updatePosition();
                    },
                },
            );

            const width = Math.max(this.size?.[0] || 0, 440);
            const height = Math.max(this.size?.[1] || 0, 360);
            this.setSize([width, height]);
            syncWidgetWidth(comparisonWidget, this);
        };

        const originalOnExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output) {
            originalOnExecuted?.apply(this, arguments);
            const payload =
                output?.a_images || output?.b_images ? output : (output?.output ?? output);
            const imagesA = Array.isArray(payload?.a_images) ? payload.a_images : [];
            const imagesB = Array.isArray(payload?.b_images) ? payload.b_images : [];
            suppressDefaultPreview(this);
            this.lnImageCompare?.setImages(
                previewUrl(imagesA[0]),
                previewUrl(imagesB[0]),
            );
            requestAnimationFrame(() => {
                suppressDefaultPreview(this);
                (this.graph ?? app.graph)?.setDirtyCanvas(true, true);
            });
        };

        const originalOnRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            this.lnImageCompare?.destroy();
            this.lnImageCompare = null;
            originalOnRemoved?.apply(this, arguments);
        };
    },
});
