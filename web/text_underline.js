import { app } from "../../scripts/app.js";

// 给所有多行文本框加上笔记本下划线（金色横线），样式与 LN Premium 主题配套。
// 通过插件前端注入，不依赖 user.css 的存放位置。
const STYLE_ID = "ln-text-underline-style";
const CSS = `
.comfy-multiline-input,
textarea.comfy-multiline-input,
.lg-node textarea,
.comfyui-node textarea {
    line-height: 24px !important;
    background-image: repeating-linear-gradient(
        transparent,
        transparent 23px,
        rgba(201, 164, 92, 0.45) 23px,
        rgba(201, 164, 92, 0.45) 24px
    ) !important;
    background-attachment: local !important;
    background-position: 0 9px !important;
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
