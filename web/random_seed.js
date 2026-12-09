import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

const NODE_ID = "LNRandomSeed";
const MAX_SEED = 1125899906842624;
const SPECIAL_SEED_RANDOM = -1;
const SPECIAL_SEED_INCREMENT = -2;
const SPECIAL_SEED_DECREMENT = -3;
const SPECIAL_SEEDS = new Set([
    SPECIAL_SEED_RANDOM,
    SPECIAL_SEED_INCREMENT,
    SPECIAL_SEED_DECREMENT,
]);
const LAST_SEED_BUTTON_LABEL = "♻️（使用上次排队随机种）";

function findWidget(node, name) {
    return node.widgets?.find((widget) => widget.name === name);
}

function isRandomSeedNode(node) {
    return (node.comfyClass ?? node.type) === NODE_ID;
}

function markWidgetNotSerializable(widget) {
    if (!widget) return;
    widget.serialize = false;
    widget.options ??= {};
    widget.options.serialize = false;
}

function markNodeChanged(node) {
    // 只重绘画布，不调用 graph.change()：排队提交时频繁调用 change() 会把工作流
    // 标记为已修改并污染撤销栈，而种子注入本身不属于用户编辑。
    app.graph?.setDirtyCanvas(true, true);
}

function growNodeToWidgets(node) {
    const computed = node.computeSize?.();
    if (!computed || !node.size) return;
    node.setSize?.([
        Math.max(node.size[0], computed[0]),
        Math.max(node.size[1], computed[1]),
    ]);
}

function generateRandomSeed(state) {
    // 整数步进生成：旧公式乘以 step/10，step=1 时会产生浮点种子，
    // 界面显示值与后端 int() 截断后的实际种子不一致，破坏复现性。
    const step = Math.max(1, Math.round(Number(state.seedWidget.options?.step) || 1));
    const rawMin = Number(state.node.properties.randomMin);
    const rawMax = Number(state.node.properties.randomMax);
    let randomMin = Number.isFinite(rawMin) ? Math.round(rawMin) : 0;
    let randomMax = Number.isFinite(rawMax) ? Math.round(rawMax) : MAX_SEED;
    // 旧工作流里范围可能倒置，生成前先理顺，避免算出负的步数。
    if (randomMin > randomMax) [randomMin, randomMax] = [randomMax, randomMin];
    const steps = Math.floor((randomMax - randomMin) / step);
    let seed = randomMin + Math.floor(Math.random() * (steps + 1)) * step;
    seed = Math.max(randomMin, Math.min(randomMax, Math.round(seed)));
    // 特殊值 -1/-2/-3 不能作为实际种子，落在上面时挪到相邻的普通值。
    while (SPECIAL_SEEDS.has(seed) && seed < randomMax) seed += step;
    while (SPECIAL_SEEDS.has(seed) && seed > randomMin) seed -= step;
    return seed;
}

function getSeedToUse(state) {
    const inputSeed = Number(state.seedWidget.value);
    let seedToUse = null;

    if (SPECIAL_SEEDS.has(inputSeed)) {
        if (typeof state.lastSeed === "number" && !SPECIAL_SEEDS.has(state.lastSeed)) {
            if (inputSeed === SPECIAL_SEED_INCREMENT) {
                seedToUse = state.lastSeed + 1;
            } else if (inputSeed === SPECIAL_SEED_DECREMENT) {
                seedToUse = state.lastSeed - 1;
            }
        }
        if (seedToUse == null || SPECIAL_SEEDS.has(seedToUse)) {
            seedToUse = generateRandomSeed(state);
        }
    }

    return seedToUse ?? inputSeed;
}

function resetLastSeedButton(state) {
    state.lastSeedButton.label = LAST_SEED_BUTTON_LABEL;
    state.lastSeedButton.disabled = true;
}

function updateLastSeedValue(state) {
    if (state.lastSeedValue) {
        state.lastSeedValue.value =
            typeof state.lastSeed === "number" ? `上次随机种：${state.lastSeed}` : "";
    }
}

function commitPendingSeed(state) {
    const pending = state.pending;
    if (!pending || pending.committed) return;

    state.lastSeed = pending.seed;
    pending.committed = true;
    if (pending.seed !== pending.inputSeed) {
        state.lastSeedButton.label = `♻️ ${pending.seed}`;
        state.lastSeedButton.disabled = false;
    } else {
        resetLastSeedButton(state);
    }
    updateLastSeedValue(state);
    markNodeChanged(state.node);
}

function addLastSeedValue(state) {
    if (!state || state.lastSeedValue) return;

    const result = ComfyWidgets.STRING(
        state.node,
        "last_seed",
        ["STRING", { multiline: true }],
        app,
    );
    const widget = result.widget;
    markWidgetNotSerializable(widget);
    if (widget.inputEl) {
        widget.inputEl.readOnly = true;
        widget.inputEl.style.fontSize = "0.75rem";
        widget.inputEl.style.textAlign = "center";
    }
    state.lastSeedValue = widget;
    updateLastSeedValue(state);
    growNodeToWidgets(state.node);
    markNodeChanged(state.node);
}

function removeLastSeedValue(state) {
    if (!state?.lastSeedValue) return;

    const widget = state.lastSeedValue;
    widget.onRemove?.();
    widget.inputEl?.remove?.();
    const index = state.node.widgets?.indexOf(widget) ?? -1;
    if (index >= 0) state.node.widgets.splice(index, 1);
    state.lastSeedValue = null;
    markNodeChanged(state.node);
}

function addButton(node, label, callback) {
    const button = node.addWidget("button", label, "", callback, { serialize: false });
    markWidgetNotSerializable(button);
    return button;
}

function installQueueHooks(state) {
    const { node, seedWidget } = state;

    const originalBeforeQueued = seedWidget.beforeQueued;
    seedWidget.beforeQueued = function () {
        originalBeforeQueued?.apply(this, arguments);
        state.pending = null;
        if (node.mode === 4 || node.mode === globalThis.LiteGraph?.NEVER) return;
        const inputSeed = Number(seedWidget.value);
        state.pending = {
            inputSeed,
            seed: getSeedToUse(state),
            committed: false,
        };
    };

    const originalOnSerialize = node.onSerialize;
    node.onSerialize = function (serializedNode) {
        originalOnSerialize?.apply(this, arguments);
        if (!state.pending) return;

        const widgetIndex = this.widgets?.indexOf(seedWidget) ?? -1;
        if (widgetIndex < 0) return;
        // 幂等写入：排队期间序列化可能发生多次（提示词、PNG 元数据里的 workflow 副本等），
        // 每次都写实际种子，保证每份副本里记录的都是本次真正执行的种子。
        serializedNode.widgets_values ??= [];
        serializedNode.widgets_values[widgetIndex] = state.pending.seed;
    };

    const originalSerializeValue = seedWidget.serializeValue;
    seedWidget.serializeValue = async function () {
        if (!state.pending || arguments.length === 0) {
            return originalSerializeValue
                ? await originalSerializeValue.apply(this, arguments)
                : this.value;
        }

        const executionNode = arguments[0];
        const seedInput = executionNode?.inputs?.find((input) => input.name === seedWidget.name);
        if (seedInput && seedInput.linkId != null) {
            // 种子控件已转成输入并连了上游：上游值才是实际种子，
            // 不注入 pending 随机种、也不断开链接，pending 随 afterQueued 清理。
            return originalSerializeValue
                ? await originalSerializeValue.apply(this, arguments)
                : this.value;
        }
        commitPendingSeed(state);
        return state.pending.seed;
    };

    const originalAfterQueued = seedWidget.afterQueued;
    seedWidget.afterQueued = function () {
        originalAfterQueued?.apply(this, arguments);
        state.pending = null;
    };
}

function createState(node, initializeSeed = false) {
    if (node.lnRandomSeed) return node.lnRandomSeed;

    const seedWidget = findWidget(node, "seed");
    if (!seedWidget) return null;

    node.serialize_widgets = true;
    node.properties ??= {};
    node.addProperty?.("randomMax", MAX_SEED, "number");
    node.addProperty?.("randomMin", 0, "number");
    node.properties.randomMax ??= MAX_SEED;
    node.properties.randomMin ??= 0;

    const state = {
        node,
        seedWidget,
        lastSeed: undefined,
        lastSeedButton: null,
        lastSeedValue: null,
        pending: null,
    };
    node.lnRandomSeed = state;
    if (initializeSeed) seedWidget.value = SPECIAL_SEED_RANDOM;

    addButton(node, "🎲 每次随机", () => {
        seedWidget.value = SPECIAL_SEED_RANDOM;
        markNodeChanged(node);
    });
    addButton(node, "🎲 新建固定随机种", () => {
        seedWidget.value = generateRandomSeed(state);
        markNodeChanged(node);
    });
    state.lastSeedButton = addButton(node, "USE_LAST_SEED", () => {
        if (typeof state.lastSeed === "number") {
            seedWidget.value = state.lastSeed;
        }
        resetLastSeedButton(state);
        markNodeChanged(node);
    });
    resetLastSeedButton(state);
    installQueueHooks(state);
    // 克隆/粘贴的节点会复制 properties.showLastSeed，但不一定走 loadedGraphNode 的补建路径；
    // 在状态创建末尾统一补建，保证「上次随机种」显示不丢失（addLastSeedValue 自带防重复）。
    if (node.properties.showLastSeed) addLastSeedValue(state);
    growNodeToWidgets(node);
    markNodeChanged(node);
    setTimeout(() => {
        growNodeToWidgets(node);
        markNodeChanged(node);
    }, 100);
    return state;
}

function initializeNode(node, { newNode = false, showLastSeed = false } = {}) {
    if (node.lnRandomSeed) {
        if (showLastSeed) addLastSeedValue(node.lnRandomSeed);
        return;
    }

    if (node.lnRandomSeedInitializeDefault === undefined) {
        node.lnRandomSeedInitializeDefault = newNode;
    } else if (!newNode) {
        node.lnRandomSeedInitializeDefault = false;
    }
    node.lnRandomSeedShowLastSeed ||= showLastSeed;
    if (node.lnRandomSeedInitializeScheduled) return;

    node.lnRandomSeedInitializeScheduled = true;
    setTimeout(() => {
        node.lnRandomSeedInitializeScheduled = false;
        node.lnRandomSeedInitializeAttempts =
            (node.lnRandomSeedInitializeAttempts || 0) + 1;
        const state = createState(
            node,
            node.lnRandomSeedInitializeDefault && !node.lnRandomSeedConfigured,
        );
        if (!state) {
            if (node.lnRandomSeedInitializeAttempts < 10) {
                initializeNode(node, {
                    newNode: Boolean(node.lnRandomSeedInitializeDefault),
                    showLastSeed: Boolean(node.lnRandomSeedShowLastSeed),
                });
            }
            return;
        }
        if (node.lnRandomSeedShowLastSeed) addLastSeedValue(state);
        delete node.lnRandomSeedInitializeDefault;
        delete node.lnRandomSeedInitializeAttempts;
        delete node.lnRandomSeedShowLastSeed;
    }, 0);
}

app.registerExtension({
    name: "ComfyUI-LN.RandomSeed",

    nodeCreated(node) {
        if (isRandomSeedNode(node)) initializeNode(node, { newNode: true });
    },

    loadedGraphNode(node) {
        if (!isRandomSeedNode(node)) return;
        initializeNode(node, { showLastSeed: Boolean(node.properties?.showLastSeed) });
    },

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_ID) return;

        const originalOnCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            originalOnCreated?.apply(this, arguments);
            const state = createState(this, true);
            if (!state) initializeNode(this, { newNode: true });
        };

        const originalOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            this.lnRandomSeedConfigured = true;
            originalOnConfigure?.apply(this, arguments);
            initializeNode(this, {
                showLastSeed: Boolean(this.properties?.showLastSeed),
            });
            growNodeToWidgets(this);
        };

        const originalOnPropertyChanged = nodeType.prototype.onPropertyChanged;
        nodeType.prototype.onPropertyChanged = function (property, value) {
            const result = originalOnPropertyChanged?.apply(this, arguments);
            // 交叉钳制：范围两端不能倒置，改一端越过另一端时把另一端同步带过去。
            if (property === "randomMax") {
                const next = Number(value);
                this.properties.randomMax = Number.isFinite(next)
                    ? Math.min(MAX_SEED, Math.round(next))
                    : MAX_SEED;
                const min = Number(this.properties.randomMin);
                if (Number.isFinite(min) && min > this.properties.randomMax) {
                    this.properties.randomMin = this.properties.randomMax;
                }
            } else if (property === "randomMin") {
                const next = Number(value);
                this.properties.randomMin = Number.isFinite(next)
                    ? Math.max(-MAX_SEED, Math.round(next))
                    : 0;
                const max = Number(this.properties.randomMax);
                if (Number.isFinite(max) && max < this.properties.randomMin) {
                    this.properties.randomMax = this.properties.randomMin;
                }
            }
            return result ?? true;
        };

        const originalGetExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (_canvas, options) {
            const result = originalGetExtraMenuOptions?.apply(this, arguments);
            options.splice(Math.max(0, options.length - 1), 0, {
                content: "显示/隐藏上次随机种数值",
                callback: () => {
                    const state = createState(this);
                    this.properties.showLastSeed = !this.properties.showLastSeed;
                    if (this.properties.showLastSeed) {
                        addLastSeedValue(state);
                    } else {
                        removeLastSeedValue(state);
                    }
                },
            });
            return result;
        };

        const originalOnRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this.lnRandomSeed) {
                this.lnRandomSeed.pending = null;
            }
            originalOnRemoved?.apply(this, arguments);
        };
    },
});
