import { app } from "../../scripts/app.js";

// 给所有多行文本框加上笔记本下划线（金色横线），样式与 LN Premium 主题配套。
// 通过插件前端注入，不依赖 user.css 的存放位置。
// 行高与横线间距都用 em 单位，跟随文本框字号缩放，横线始终落在文字基线下方。
const STYLE_ID = "ln-text-underline-style";
const CSS = `
.comfy-multiline-input,
textarea.comfy-multiline-input,
.lg-node textarea,
.comfyui-node textarea {
    line-height: 1.7em !important;
    background-image: repeating-linear-gradient(
        transparent 0,
        transparent calc(1.7em - 1px),
        rgba(201, 164, 92, 0.45) calc(1.7em - 1px),
        rgba(201, 164, 92, 0.45) 1.7em
    ) !important;
    background-attachment: local !important;
    background-position: 0 0.45em !important;
}
`;

app.registerExtension({
    name: "ComfyUI-LN.TextUnderline",
    setup() {
        if (document.getElementById(STYLE_ID)) return;
        const style = document.createElement("style");
        style.id = STYLE_ID;
        style.textContent = CSS;
        document.head.appendChild(style);
    },
});
