import importlib
import json
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests

_tests.install()

PACKAGE = "ln_nodes_set_get_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

HARNESS = r"""
const fs = require("fs");
const assert = require("assert");

const extensions = [];
const toasts = [];
const settings = {};
let nextId = 1;
let nextLinkId = 1;

class LGraphNode {
  constructor(title) {
    this.id = nextId++;
    this.title = title || "";
    this.widgets = [];
    this.inputs = [];
    this.outputs = [];
    this.pos = [0, 0];
    this.size = [160, 60];
    this.flags = {};
    this.properties = {};
    this.mode = 0;
    this.graph = null;
    this.type = "";
  }
  addWidget(type, name, value, callback, options) {
    const w = { type, name, value, callback, options: options || {} };
    this.widgets.push(w);
    return w;
  }
  addInput(name, type) { this.inputs.push({ name, type, link: null }); }
  addOutput(name, type) { this.outputs.push({ name, type, links: [] }); }
  connect(slot, target, targetSlot) {
    const link = { id: nextLinkId++, origin_id: this.id, origin_slot: slot,
                   target_id: target.id, target_slot: targetSlot,
                   type: this.outputs[slot].type };
    this.graph._links.set(link.id, link);
    this.outputs[slot].links.push(link.id);
    target.inputs[targetSlot].link = link.id;
    return link;
  }
  getInputLink(i) {
    const id = this.inputs[i]?.link;
    return id == null ? null : this.graph.getLink(id);
  }
  getConnectionPos() { return [0, 0]; }
  computeSize() { return [160, 60]; }
  serialize() { return {}; }
  clone() { return Object.assign(Object.create(Object.getPrototypeOf(this)), this); }
}

class Graph {
  constructor() { this._nodes = []; this._links = new Map(); }
  add(node) { node.graph = this; this._nodes.push(node); }
  remove(node) {
    for (const inp of node.inputs) if (inp.link != null) this.removeLink(inp.link);
    for (const out of node.outputs) for (const id of [...(out.links || [])]) this.removeLink(id);
    this._nodes = this._nodes.filter(n => n !== node);
  }
  removeLink(id) {
    const link = this._links.get(id);
    if (!link) return;
    const origin = this.getNodeById(link.origin_id);
    const target = this.getNodeById(link.target_id);
    if (origin) origin.outputs[link.origin_slot].links =
      origin.outputs[link.origin_slot].links.filter(x => x !== id);
    if (target && target.inputs[link.target_slot].link === id)
      target.inputs[link.target_slot].link = null;
    this._links.delete(id);
  }
  getNodeById(id) { return this._nodes.find(n => n.id === id) || null; }
  getLink(id) { return this._links.get(id) || null; }
  change() {}
}

const nodeTypes = {};
global.window = {};
global.document = { addEventListener() {}, querySelector() { return null; },
                    querySelectorAll() { return []; }, createElement() { return {}; } };
global.LGraphCanvas = {
  node_colors: { gray: { color: "#333", bgcolor: "#222" },
                 pale_blue: { color: "#245", bgcolor: "#123" } },
  link_type_colors: {},
  prototype: {},
};
global.LiteGraph = {
  LGraphNode,
  INPUT: 1, OUTPUT: 2, RIGHT: 1, LEFT: 2,
  vueNodesMode: false,
  registerNodeType(name, cls) { nodeTypes[name] = cls; },
  createNode(name) {
    const cls = nodeTypes[name];
    let node;
    if (cls) { node = new cls(); }
    else {
      node = new LGraphNode(name);
      node.addInput("in", "*");
      node.addOutput("out", "*");
    }
    node.type = name;
    return node;
  },
  ContextMenu: class {},
};
const graph = new Graph();
global.app = {
  registerExtension(ext) { extensions.push(ext); },
  configuringGraph: false,
  graph,
  canvas: { graph, selected_nodes: {}, setDirty() {}, selectNode() {},
            default_connection_color_byType: {} },
  ui: { settings: { getSettingValue(id) { return settings[id]; },
                    addSetting() {} } },
  extensionManager: { toast: { add(t) { toasts.push(t); } } },
};

let src = fs.readFileSync(process.argv[2], "utf8");
src = src.replace(/^import \{ app \}.*$/m, "const app = global.app;");
eval(src);

for (const ext of extensions) ext.registerCustomNodes?.();
assert(nodeTypes.LNSetNode, "LNSetNode registered");
assert(nodeTypes.LNGetNode, "LNGetNode registered");

// Set: duplicate name auto-renamed
const set1 = LiteGraph.createNode("LNSetNode"); graph.add(set1);
set1.widgets[0].value = "原图"; set1.validateName(graph);
assert.strictEqual(set1.widgets[0].value, "原图");
assert.strictEqual(set1.title, "设置_原图");
const set2 = LiteGraph.createNode("LNSetNode"); graph.add(set2);
set2.widgets[0].value = "原图"; set2.validateName(graph);
assert.strictEqual(set2.widgets[0].value, "原图_0");

// Get: dropdown lists set names; rename syncs title/type from setter
set1.inputs[0].type = "IMAGE"; set1.inputs[0].name = "IMAGE";
const get1 = LiteGraph.createNode("LNGetNode"); graph.add(get1);
const names = get1.widgets[0].options.values;
assert(names.includes("原图") && names.includes("原图_0"), "combo lists names: " + names);
get1.widgets[0].value = "原图"; get1.onRename();
assert.strictEqual(get1.title, "获取_原图");
assert.strictEqual(get1.outputs[0].type, "IMAGE");

// Get resolves to setter's source link (queue-time resolution, no backend)
const source = LiteGraph.createNode("FakeSource"); graph.add(source);
source.outputs[0].type = "IMAGE"; source.outputs[0].name = "IMAGE";
source.connect(0, set1, 0);
const resolved = get1.getInputLink(0);
assert(resolved && resolved.origin_id === source.id, "get resolves to source");

// Missing setter: null + warning toast
const getMissing = LiteGraph.createNode("LNGetNode"); graph.add(getMissing);
getMissing.widgets[0].value = "不存在";
assert.strictEqual(getMissing.getInputLink(0), null);
assert(toasts.some(t => String(t.detail).includes("不存在")), "missing setter toast");

// Convert all outputs to Set/Get
const srcNode = LiteGraph.createNode("FakeSource"); graph.add(srcNode);
srcNode.outputs[0].type = "MASK"; srcNode.outputs[0].name = "遮罩";
const target = LiteGraph.createNode("FakeTarget"); graph.add(target);
srcNode.connect(0, target, 0);
window.lnSetGet.convertOutputsToSetGet(graph, srcNode);
const targetLink = graph.getLink(target.inputs[0].link);
const getNode = graph.getNodeById(targetLink.origin_id);
assert.strictEqual(getNode.type, "LNGetNode", "target now fed by Get");
const setNode = graph._nodes.find(n => n.type === "LNSetNode" &&
  n.widgets[0].value === getNode.widgets[0].value && n.inputs[0].link != null &&
  graph.getLink(n.inputs[0].link).origin_id === srcNode.id);
assert(setNode, "paired Set fed by source, same name");

// Right-click menu: four Chinese items; Add Preview creates official PreviewAny
const menuExt = extensions.find(e => e.getNodeMenuItems);
assert(menuExt, "context menu extension");
const items = menuExt.getNodeMenuItems(target);
assert.deepStrictEqual(items.map(i => i.content),
  ["添加获取点", "添加设置点", "添加预览任意", "将所有输出转为 Set/Get"]);
const before = graph._nodes.length;
items[2].callback();
assert.strictEqual(graph._nodes.length, before + 1);
assert.strictEqual(graph._nodes[graph._nodes.length - 1].type, "PreviewAny");

// Search registration: class statics carry Chinese title/category/aliases
assert.strictEqual(nodeTypes.LNSetNode.title, "设置点 LN");
assert.strictEqual(nodeTypes.LNGetNode.title, "获取点 LN");
assert.strictEqual(nodeTypes.LNSetNode.category, "LN/工具");
assert.strictEqual(nodeTypes.LNGetNode.category, "LN/工具");
assert(nodeTypes.LNSetNode.search_aliases.includes("设置点"));
assert(nodeTypes.LNGetNode.search_aliases.includes("获取点"));
assert(nodeTypes.LNGetNode.search_aliases.includes("GetNode"));

// Search index: frontend synthesizes frontend-only defs with
// display_name = type name and no aliases; the hook must patch them so
// searching 设置点/获取点 hits.
const searchExt = extensions.find(e => e.beforeRegisterVueAppNodeDefs);
assert(searchExt, "search defs extension registered");
const defs = [
  { name: "LNSetNode", display_name: "LNSetNode", category: "LN/工具" },
  { name: "LNGetNode", display_name: "LNGetNode", category: "LN/工具" },
  { name: "KSampler", display_name: "K采样器", category: "采样" },
];
searchExt.beforeRegisterVueAppNodeDefs(defs);
const setDef = defs.find(d => d.name === "LNSetNode");
const getDef = defs.find(d => d.name === "LNGetNode");
assert.strictEqual(setDef.display_name, "设置点 LN");
assert.strictEqual(getDef.display_name, "获取点 LN");
assert.strictEqual(setDef.category, "LN/工具");
assert.strictEqual(getDef.category, "LN/工具");
for (const alias of ["设置点", "Set", "SetNode"])
  assert(setDef.search_aliases.includes(alias), "set alias " + alias);
for (const alias of ["获取点", "Get", "GetNode"])
  assert(getDef.search_aliases.includes(alias), "get alias " + alias);
assert(setDef.description && getDef.description, "descriptions present");
assert.strictEqual(defs.find(d => d.name === "KSampler").display_name, "K采样器",
  "unrelated defs untouched");

// Missing synthesized defs are added, not skipped
const emptyDefs = [];
searchExt.beforeRegisterVueAppNodeDefs(emptyDefs);
assert.strictEqual(emptyDefs.length, 2);
assert(emptyDefs.some(d => d.name === "LNGetNode" && d.display_name === "获取点 LN"));

// 设置下拉汉化：显示中文、value 保持英文（旧存值兼容）
const uiExt = extensions.find(e => e.settings);
const naming = uiExt.settings.find(s => s.id === "ComfyUI-LN.setGetNaming");
assert.deepStrictEqual(naming.options.map(o => o.text),
  ["空", "插槽名", "插槽名（小写）", "插槽名（大写）"]);
assert.deepStrictEqual(naming.options.map(o => o.value),
  ["empty", "slot name", "slot name (lowercase)", "slot name (UPPERCASE)"]);
const links = uiExt.settings.find(s => s.id === "ComfyUI-LN.showSetGetLinks");
assert.deepStrictEqual(links.options.map(o => o.text), ["从不", "选中时", "总是"]);
assert.deepStrictEqual(links.options.map(o => o.value),
  ["never", "selected", "always"]);

console.log(JSON.stringify({ ok: true }));
"""


class SetGetFrontendTests(unittest.TestCase):
    def test_set_get_js_logic(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        with tempfile.TemporaryDirectory() as tmp:
            harness = Path(tmp) / "harness.js"
            harness.write_text(HARNESS, encoding="utf-8")
            result = subprocess.run(
                [node, str(harness), str(ROOT / "web" / "set_get.js")],
                capture_output=True, text=True, timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout.strip().splitlines()[-1]), {"ok": True})

    def test_node_style_ln_badge(self):
        # 标题呈现「中文名 + 紧跟其后的 LN 徽章」：画布 onDrawTitle 在标题
        # 文字右侧画浅色圆角徽章，drawBadges 只画扩展徽章以抑制原生来源
        # LN；Vue 路径注入 span 并隐藏 core 组 LN。标题文本去 LN 后缀。
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        harness = r"""
const fs = require("fs");
const assert = require("assert");
let ext = null;
global.app = {
  registerExtension(e) { ext = e; },
  graph: { setDirtyCanvas() {} },
};
global.requestAnimationFrame = (fn) => fn();
global.window = {};
let src = fs.readFileSync(process.argv[2], "utf8");
src = src.replace(/^import \{ app \}.*$/m, "const app = global.app;");
eval(src);
assert(ext && ext.nodeCreated, "extension registered");

function fakeCtx() {
  const calls = { fillText: [], roundRect: [] };
  return {
    calls, font: "", fillStyle: "", textAlign: "", textBaseline: "",
    save() {}, restore() {}, beginPath() {}, fill() {}, rect() {},
    measureText(t) { return { width: t.length * 10 }; },
    roundRect(x, y, w, h, r) { calls.roundRect.push([x, y, w, h, r]); },
    fillText(t, x, y) { calls.fillText.push([t, x, y]); },
  };
}

// 画布：标题去后缀，onDrawTitle 在标题右侧画 LN 徽章
const n1 = { comfyClass: "LNImageMaskPreview", title: "图像与遮罩预览 LN",
  badges: [], size: [260, 80], width: 260, flags: {},
  titleFontStyle: "14px Inter", getTitle() { return this.title; } };
ext.nodeCreated(n1);
assert.strictEqual(n1.title, "图像与遮罩预览");
assert.strictEqual(typeof n1.onDrawTitle, "function", "canvas badge hook");
const ctx1 = fakeCtx();
n1.onDrawTitle(ctx1);
assert.strictEqual(ctx1.calls.roundRect.length, 1, "badge pill drawn");
assert.strictEqual(ctx1.calls.fillText[0][0], "LN");
// 徽章紧跟标题：x = 30(标题起点) + 标题宽(7字*10) + 6(间距)
assert.strictEqual(ctx1.calls.roundRect[0][0], 30 + 70 + 6, "badge tight after title");

// 原生来源徽章抑制：drawBadges 只画扩展徽章，不画 core 行
let drawn = [];
const extBadge = { height: 18, getWidth: () => 30,
  draw(ctx, x, y) { drawn.push([x, y]); } };
const n2 = { comfyClass: "LNOcrDetect", title: "OCR检测 LN",
  badges: [extBadge], size: [200, 80], width: 200, flags: {},
  getTitle() { return this.title; } };
ext.nodeCreated(n2);
n2.drawBadges(fakeCtx());
assert.strictEqual(drawn.length, 1, "only extension badge drawn");
const n2b = { comfyClass: "LNOcrDetect", title: "OCR检测", badges: [],
  size: [200, 80], width: 200, flags: {}, getTitle() { return this.title; } };
ext.nodeCreated(n2b);
drawn = [];
n2b.drawBadges(fakeCtx());
assert.strictEqual(drawn.length, 0, "no badges at all without extension badges");

// 旧版本金色 LN 徽章被清掉，其他扩展徽章保留
const n4 = { comfyClass: "LNTextRedraw", title: "文字重绘 LN",
  badges: [
    { text: "LN", bgColor: "#e8c476", fgColor: "#201503" },
    () => ({ text: "ComfyUI-LN", bgColor: "#e8c476" }),
    { text: "other", bgColor: "#123456" },
  ],
  size: [200, 80], width: 200, flags: {}, getTitle() { return this.title; } };
ext.nodeCreated(n4);
assert.strictEqual(n4.title, "文字重绘");
assert.strictEqual(n4.badges.length, 1, "own gold badges removed");
assert.strictEqual(n4.badges[0].text, "other", "foreign badge kept");

// 非 LN 节点不动：不装徽章钩子、不改标题
const n3 = { comfyClass: "KSampler", title: "KSampler LN", badges: [],
  size: [200, 80], width: 200, flags: {} };
ext.nodeCreated(n3);
assert.strictEqual(n3.title, "KSampler LN");
assert.strictEqual(n3.onDrawTitle, undefined);
assert.strictEqual(n3.drawBadges, undefined);

// Vue 路径：注入紧贴徽章 + 隐藏 core 组 LN + 防重复 + 不误伤其他节点
function fakeEl(tag) {
  return {
    tag, children: [], style: {}, className: "", textContent: "",
    attrs: {},
    getAttribute(k) { return this.attrs[k] ?? null; },
    appendChild(c) { this.children.push(c); return c; },
    querySelector(sel) { return this._q?.[sel] ?? null; },
    querySelectorAll(sel) { return this._qa?.[sel] ?? []; },
  };
}
global.document = { createElement: (t) => fakeEl(t) };
const titleEl = fakeEl("div");
const textEl = fakeEl("div");
titleEl.firstElementChild = textEl;
titleEl.querySelector = (sel) =>
  titleEl.children.find(c => c.className === "ln-title-badge") ?? null;
const coreLn = fakeEl("div"); coreLn.textContent = "LN";
const coreId = fakeEl("div"); coreId.textContent = "#5";
const coreGroup = fakeEl("div");
coreGroup.attrs["data-testid"] = "node-badge-group-core";
coreGroup.children = [coreLn, coreId];
const badgesEl = fakeEl("div");
badgesEl.querySelectorAll = () => [coreGroup];
const root = fakeEl("div");
root.attrs["data-node-type"] = "LNTextRedraw";
root._q = { '[data-part="node-title"]': titleEl,
            '[data-testid="node-badges"]': badgesEl };
window.__lnNodeStyle.processVueNodeRoot(root);
assert.strictEqual(titleEl.children.length, 1, "vue badge injected");
assert.strictEqual(titleEl.children[0].textContent, "LN");
assert.strictEqual(textEl.style.flex, "0 1 auto", "title shrinks to content");
assert.strictEqual(coreLn.style.display, "none", "native LN hidden");
assert.notStrictEqual(coreGroup.style.display, "none", "group kept for #id");
window.__lnNodeStyle.processVueNodeRoot(root);
assert.strictEqual(titleEl.children.length, 1, "no duplicate badge");

// 非 LN 节点 Vue 根元素不处理
const otherRoot = fakeEl("div");
otherRoot.attrs["data-node-type"] = "KSampler";
otherRoot._q = { '[data-part="node-title"]': titleEl,
                 '[data-testid="node-badges"]': badgesEl };
window.__lnNodeStyle.processVueNodeRoot(otherRoot);
assert.strictEqual(titleEl.children.length, 1, "foreign node untouched");
console.log(JSON.stringify({ ok: true }));
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "badge_harness.js"
            path.write_text(harness, encoding="utf-8")
            result = subprocess.run(
                [node, str(path), str(ROOT / "web" / "node_style.js")],
                capture_output=True, text=True, timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout.strip().splitlines()[-1]), {"ok": True})

    def test_set_get_js_structure(self):
        source = (ROOT / "web" / "set_get.js").read_text(encoding="utf-8")
        for needle in (
            'LiteGraph.registerNodeType("LNSetNode"',
            'LiteGraph.registerNodeType("LNGetNode"',
            "isVirtualNode = true",
            "getNodeMenuItems",
            "添加获取点",
            "将所有输出转为 Set/Get",
            "convertOutputsToSetGet",
            "resolveVirtualOutput",
        ):
            self.assertIn(needle, source)


if __name__ == "__main__":
    unittest.main()
