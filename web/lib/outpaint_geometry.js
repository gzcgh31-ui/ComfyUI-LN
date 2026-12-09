/**
 * LN-外补画板的纯几何实现（不依赖 ComfyUI / DOM）。
 *
 * 这里的 `outputGeometry` 与 `nodes/outpaint_board.py` 的 `output_geometry`
 * 逐行对应，两端由 `tests/outpaint_geometry_vectors.json` 的共享向量校验，
 * 改任何一边都要同步改另一边并重新生成向量。
 */

export const MAX_CROP_RATIO = 0.1;

export const RATIOS = [
    "自由比例",
    "原始比例",
    "1:1",
    "2:3",
    "3:2",
    "3:4",
    "4:3",
    "5:7",
    "9:16",
    "16:9",
    "21:9",
    "1:2",
    "2:1",
];

export const SIDES = { left: "左", right: "右", top: "上", bottom: "下" };

export const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

/** 四舍五入取整，与 Python 侧 math.floor(v + 0.5) 完全一致。 */
export const nearest = (value) => Math.floor(value + 0.5);

export function limitCrops(values, iw, ih) {
    const result = { ...values };
    for (const [first, second, size] of [
        ["left", "right", iw],
        ["top", "bottom", ih],
    ]) {
        const cropFirst = Math.max(0, -result[first]);
        const cropSecond = Math.max(0, -result[second]);
        const budget = Math.floor(size * MAX_CROP_RATIO);
        if (cropFirst + cropSecond > budget) {
            const cropped = nearest((budget * cropFirst) / (cropFirst + cropSecond));
            if (cropFirst) result[first] = -cropped;
            if (cropSecond) result[second] = -(budget - cropped);
        }
    }
    return result;
}

/** 按单位把控件值换成像素；百分比按对应轴边长截断取整。 */
export function padsFromWidgets(unit, raw, width, height) {
    return raw.map((value, index) => {
        const number = Number(value);
        const safe = Number.isFinite(number) ? number : 0;
        if (unit !== "百分比") return Math.trunc(safe);
        return Math.trunc((safe * (index < 2 ? width : height)) / 100);
    });
}

export function toValues(pads) {
    return { left: pads[0], right: pads[1], top: pads[2], bottom: pads[3] };
}

export function toArray(values) {
    return [values.left, values.right, values.top, values.bottom].map((value) =>
        Number.isFinite(Number(value)) ? Math.round(Number(value)) : 0,
    );
}

/**
 * 计算最终输出几何，返回与 Python 同名的字段。
 *
 * - `maximum > 0`：等比缩小到长边不超过该值（只缩不放）。
 * - `multiple > 0` 且只有单轴有外补：把没有外补的那条边缩放到整数倍。
 * - 两轴都有外补（或都没有）：只增删外补色块区域，`safe_*` 保证不碰原图。
 */
export function outputGeometry(iw, ih, pads, maximum, multiple) {
    const [left, right, top, bottom] = pads.map((value) => Math.round(Number(value) || 0));
    const totalW = iw + left + right;
    const totalH = ih + top + bottom;
    if (!(totalW > 0) || !(totalH > 0)) {
        // 后端遇到这种参数会直接报错；预览这边退化成 1×1，避免画出 NaN 布局。
        return { scaled_w: 1, scaled_h: 1, width: 1, height: 1, adjustments: [0, 0, 0, 0], scale: 1 };
    }
    const multipleEff = maximum <= 0 || maximum >= multiple ? multiple : 0;
    let scale = maximum > 0 ? Math.min(1, maximum / Math.max(totalW, totalH)) : 1;
    const horizontal = left > 0 || right > 0;
    const vertical = top > 0 || bottom > 0;

    if (multipleEff > 0 && horizontal !== vertical) {
        const base = horizontal ? totalH : totalW;
        let target = Math.max(multipleEff, nearest((base * scale) / multipleEff) * multipleEff);
        if (maximum > 0 && (target / base) * Math.max(totalW, totalH) > maximum) {
            target = Math.floor((base * scale) / multipleEff) * multipleEff;
        }
        if (target > 0) scale = target / base;
    } else if (multipleEff > 0 && !horizontal && !vertical) {
        scale = Math.max(scale, multipleEff / Math.min(totalW, totalH));
        if (maximum > 0) scale = Math.min(scale, maximum / Math.max(totalW, totalH));
    }

    const cap = maximum > 0 && multipleEff > 0 ? Math.floor(maximum / multipleEff) * multipleEff : null;
    let scaledW = 1;
    let scaledH = 1;
    let adjustments = [0, 0, 0, 0];

    for (let attempt = 0; attempt < 16; attempt += 1) {
        scaledW = Math.max(1, nearest(totalW * scale));
        scaledH = Math.max(1, nearest(totalH * scale));
        adjustments = [0, 0, 0, 0];
        let shrink = null;

        if (multipleEff > 0) {
            const axes = [
                [0, 1, scaledW, totalW, left, right],
                [2, 3, scaledH, totalH, top, bottom],
            ];
            for (const [first, second, total, original, padFirst, padSecond] of axes) {
                if (padFirst <= 0 && padSecond <= 0) {
                    if (!horizontal && !vertical) {
                        let target = Math.max(multipleEff, Math.floor(total / multipleEff) * multipleEff);
                        if (cap !== null) target = Math.min(target, cap);
                        const delta = target - total;
                        adjustments[first] = -Math.floor(-delta / 2);
                        adjustments[second] = delta - adjustments[first];
                    }
                    continue;
                }
                const safeFirst = Math.floor((Math.max(0, padFirst) * total) / original);
                const safeSecond = Math.floor((Math.max(0, padSecond) * total) / original);
                const extent = total - safeFirst - safeSecond;
                const minimum = Math.ceil(extent / multipleEff) * multipleEff;
                if (cap !== null && minimum > cap) {
                    const factor = extent > 0 ? cap / extent : 0.5;
                    shrink = shrink === null ? factor : Math.min(shrink, factor);
                    continue;
                }
                let target = Math.max(multipleEff, minimum, nearest(total / multipleEff) * multipleEff);
                if (cap !== null) target = Math.min(target, cap);
                const delta = target - total;
                const positiveTotal = Math.max(0, padFirst) + Math.max(0, padSecond);
                let amount = positiveTotal ? nearest((Math.abs(delta) * Math.max(0, padFirst)) / positiveTotal) : 0;
                if (delta < 0) {
                    amount = Math.min(safeFirst, Math.max(Math.abs(delta) - safeSecond, amount));
                    adjustments[first] = -amount;
                } else {
                    adjustments[first] = amount;
                }
                adjustments[second] = delta - adjustments[first];
            }
        }

        const finalW = scaledW + adjustments[0] + adjustments[1];
        const finalH = scaledH + adjustments[2] + adjustments[3];
        if (maximum > 0 && Math.max(finalW, finalH) > maximum) {
            const factor = maximum / Math.max(finalW, finalH);
            shrink = shrink === null ? factor : Math.min(shrink, factor);
        }
        if (shrink === null) break;
        if (shrink >= 1) shrink = 0.999;
        scale *= shrink;
    }

    return {
        scaled_w: scaledW,
        scaled_h: scaledH,
        width: scaledW + adjustments[0] + adjustments[1],
        height: scaledH + adjustments[2] + adjustments[3],
        adjustments,
        scale,
    };
}

/**
 * 比例约束：把 pads 调整到 `ratio` 指定的宽高比。
 *
 * `edges` 是正在拖动的边，用于「只动一条边时保持对侧不动」；
 * `symmetric` 是按住 Shift 的对称模式。后端没有拖动状态，等价于 `edges = []`。
 */
export function constrain(values, iw, ih, { ratio = "自由比例", edges = [], symmetric = false } = {}) {
    let result = { ...values };

    if (symmetric) {
        for (const [start, end] of [
            ["left", "right"],
            ["top", "bottom"],
        ]) {
            if (edges.includes(start)) result[end] = result[start];
            else if (edges.includes(end)) result[start] = result[end];
        }
    }
    result = limitCrops(result, iw, ih);
    if (!RATIOS.includes(ratio) || ratio === "自由比例") return { ...result };

    let [rw, rh] = ratio === "原始比例" ? [iw, ih] : ratio.split(":").map(Number);
    const gcd = (a, b) => (b ? gcd(b, a % b) : a);
    const divisor = gcd(rw, rh);
    rw /= divisor;
    rh /= divisor;

    const horizontal = edges.some((key) => key === "left" || key === "right");
    const vertical = edges.some((key) => key === "top" || key === "bottom");
    const widthFactor = (iw + result.left + result.right) / rw;
    const heightFactor = (ih + result.top + result.bottom) / rh;
    const desired = horizontal && !vertical ? widthFactor : vertical && !horizontal ? heightFactor : Math.max(widthFactor, heightFactor);

    const croppedW = iw + Math.min(0, result.left) + Math.min(0, result.right);
    const croppedH = ih + Math.min(0, result.top) + Math.min(0, result.bottom);
    const minimumW = edges.length
        ? iw - Math.floor(iw * MAX_CROP_RATIO) + (horizontal && !symmetric ? Math.max(0, edges.includes("left") ? result.right : result.left) : 0)
        : croppedW;
    const minimumH = edges.length
        ? ih - Math.floor(ih * MAX_CROP_RATIO) + (vertical && !symmetric ? Math.max(0, edges.includes("top") ? result.bottom : result.top) : 0)
        : croppedH;

    let factor = Math.max(minimumW / rw, minimumH / rh, desired);
    if (ratio !== "原始比例") factor = Math.ceil(factor);
    if (symmetric && ratio !== "原始比例") {
        const evenPads = (value) => (value * rw - iw) % 2 === 0 && (value * rh - ih) % 2 === 0;
        if (!evenPads(factor) && evenPads(factor + 1)) factor += 1;
    }

    for (const [start, end, total, size] of [
        ["left", "right", Math.round(factor * rw) - iw, iw],
        ["top", "bottom", Math.round(factor * rh) - ih, ih],
    ]) {
        const firstCrop = Math.min(0, result[start]);
        const secondCrop = Math.min(0, result[end]);
        const sum = Math.max(0, result[start]) + Math.max(0, result[end]);
        let first = symmetric
            ? Math.floor(total / 2)
            : edges.includes(start) && !edges.includes(end)
              ? total - result[end]
              : edges.includes(end) && !edges.includes(start)
                ? result[start]
                : edges.length && total < result[start] + result[end]
                  ? Math.round((total + result[start] - result[end]) / 2)
                  : sum
                    ? firstCrop + Math.round(((total - firstCrop - secondCrop) * Math.max(0, result[start])) / sum)
                    : firstCrop + Math.floor((total - firstCrop - secondCrop) / 2);
        const budget = Math.floor(size * MAX_CROP_RATIO);
        first = edges.length
            ? clamp(Math.round(first), -budget, total + budget)
            : clamp(Math.round(first), firstCrop, total - secondCrop);
        result[start] = first;
        result[end] = total - first;
    }
    return result;
}
