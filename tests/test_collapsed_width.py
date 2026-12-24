import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CollapsedWidthTest(unittest.TestCase):
    def test_collapsed_width_js(self):
        # Nodes 2.0 收缩节点统一长度：设置开关默认开、长度默认 225，
        # 注入样式固定收缩节点宽度；关掉开关移除样式，长度改动即时生效。
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        harness = r"""
const fs = require("fs");
const assert = require("assert");
let ext = null;
const settingValues = {};
global.app = {
  registerExtension(e) { ext = e; },
  ui: { settings: { getSettingValue(id, fallback) {
    return id in settingValues ? settingValues[id] : fallback;
  } } },
};
global.window = {};
const elements = new Map();
global.document = {
  head: { appendChild(el) { elements.set(el.id, el); return el; } },
  getElementById(id) { return elements.get(id) ?? null; },
  createElement(tag) {
    return { tag, id: "", textContent: "",
             remove() { elements.delete(this.id); } };
  },
};
let src = fs.readFileSync(process.argv[2], "utf8");
src = src.replace(/^import \{ app \}.*$/m, "const app = global.app;");
eval(src);
assert(ext && ext.settings, "extension with settings registered");
const byId = Object.fromEntries(ext.settings.map((s) => [s.id, s]));
const toggle = byId["ComfyUI-LN.uniformCollapsedWidth"];
const slider = byId["ComfyUI-LN.collapsedNodeWidth"];
assert(toggle && toggle.type === "boolean" && toggle.defaultValue === true);
assert(slider && slider.type === "slider" && slider.defaultValue === 225);
assert.strictEqual(toggle.name, "收缩节点统一长度");

// 默认开：setup 后样式注入，宽度 225
ext.setup();
let style = elements.get("ln-uniform-collapsed-width-style");
assert(style, "style injected on setup");
assert(style.textContent.includes("[data-collapsed]"));
assert(style.textContent.includes("width: 225px !important"));

// 改长度即时生效
slider.onChange(260);
style = elements.get("ln-uniform-collapsed-width-style");
assert(style.textContent.includes("width: 260px !important"));

// 超出范围钳制
assert.strictEqual(window.__lnCollapsedWidth.normalizeWidth(9999), 400);
assert.strictEqual(window.__lnCollapsedWidth.normalizeWidth(10), 140);
assert.strictEqual(window.__lnCollapsedWidth.normalizeWidth("x"), 225);

// 关掉开关移除样式，再打开恢复
toggle.onChange(false);
assert(!elements.has("ln-uniform-collapsed-width-style"), "style removed");
toggle.onChange(true);
assert(elements.has("ln-uniform-collapsed-width-style"), "style restored");
console.log(JSON.stringify({ ok: true }));
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "collapsed_width_harness.js"
            path.write_text(harness, encoding="utf-8")
            result = subprocess.run(
                [node, str(path), str(ROOT / "web" / "collapsed_width.js")],
                capture_output=True, text=True, timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout.strip().splitlines()[-1]), {"ok": True})


if __name__ == "__main__":
    unittest.main()
