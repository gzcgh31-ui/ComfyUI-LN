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
class FakeBadge { constructor(opts) { Object.assign(this, opts); } }
global.LGraphBadge = FakeBadge;
let src = fs.readFileSync(process.argv[2], "utf8");
src = src.replace(/^import \{ app \}.*$/m, "const app = global.app;");
eval(src);
assert(ext && ext.nodeCreated, "extension registered");

// 原生徽章路径：金色 LN 徽章挂到 badges
const n1 = { comfyClass: "LNOcrDetect", title: "OCR检测 LN", badges: [], size: [200, 80], flags: {} };
ext.nodeCreated(n1);
const badge = n1.badges.map(b => typeof b === "function" ? b() : b)
  .find(b => b && b.text === "LN");
assert(badge, "LN badge added");
assert.strictEqual(badge.bgColor, "#e8c476");
assert.strictEqual(badge.fgColor, "#201503");
assert.strictEqual(n1.title, "OCR检测", "title drops LN suffix, badge carries LN");
assert.strictEqual(n1.badges.length, 1, "exactly one badge");

// 前端原生深色 LN 徽章 + 旧版 ComfyUI-LN 徽章并排时，只留一个金色 LN
const n4 = { comfyClass: "LNTextRedraw", title: "文字重绘 LN",
  badges: [{ text: "LN", bgColor: "#123" }, () => ({ text: "ComfyUI-LN" })],
  size: [200, 80], flags: {} };
ext.nodeCreated(n4);
assert.strictEqual(n4.title, "文字重绘");
assert.strictEqual(n4.badges.length, 1, "duplicate badges removed");
const only = typeof n4.badges[0] === "function" ? n4.badges[0]() : n4.badges[0];
assert.strictEqual(only.text, "LN");
assert.strictEqual(only.bgColor, "#e8c476");

// 非 LN 节点不加
const n2 = { comfyClass: "KSampler", badges: [], size: [200, 80], flags: {} };
ext.nodeCreated(n2);
assert.strictEqual(n2.badges.length, 0);

// 无原生徽章构造器时降级画布自绘
delete global.LGraphBadge;
const n3 = { comfyClass: "LNSetNode", badges: [], size: [200, 80], flags: {} };
ext.nodeCreated(n3);
assert.strictEqual(typeof n3.onDrawForeground, "function", "canvas fallback installed");
const calls = [];
const ctx = {
  save() {}, restore() {}, beginPath() {}, roundRect(...a) { calls.push(["roundRect", ...a]); },
  rect() {}, fill() { calls.push(["fill", this.fillStyle]); },
  fillText(t, x, y) { calls.push(["fillText", t, x, y]); },
};
n3.onDrawForeground(ctx);
assert(calls.some(c => c[0] === "fillText" && c[1] === "LN"), "canvas pill draws LN");
assert(calls.some(c => c[0] === "fill" && c[1] === "#e8c476"), "canvas pill gold");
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
