"""LN-Krea2编辑补丁：让 Krea 2 模型读 conditioning 里的参考图 latent。

完全仿照 ostris/ComfyUI-Krea2-Ostris-Edit 的 Krea2OstrisEditModelPatch
（MIT 许可，见 THIRD_PARTY_NOTICES.md）：参考 latent 以 RoPE 第一轴
index 1、2、3… 拼到图像 token 序列后、按 t=0（干净图）调制，即
index_timestep_zero 参考方式，与 ai-toolkit 的 krea2 编辑训练一致。

kv_cache 开关给 ai-toolkit kv_cache 训练的 LoRA 用：这类训练里参考
token 只和自己算注意力，K/V 不随步数变，于是先单独跑一遍参考图把
每层 K/V 算好缓存，之后每步注入，参考 token 不进每步序列。普通编辑
LoRA 必须关（开了出图错误）。

新版 ComfyUI 核心 Krea2 已原生支持 reference_latents（联合注意力），
但没有 kv_cache 隔离几何；kv_cache 训练的 LoRA 必须用本节点开
kv_cache。参考图由编码节点（如 Text Encode Krea 2 Ostris Edit 或官方
ReferenceLatent）塞进 conditioning，本节点只连 model。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from comfy_api.latest import io

try:  # ComfyUI 自带 einops；测试环境没有时用等价的张量重排兜底
    from einops import rearrange
except ImportError:  # pragma: no cover - 仅测试环境走这里

    def rearrange(x, pattern, **kwargs):
        if pattern == "b c (h ph) (w pw) -> b (h w) (c ph pw)":
            ph, pw = kwargs["ph"], kwargs["pw"]
            b, c, h, w = x.shape
            return (
                x.reshape(b, c, h // ph, ph, w // pw, pw)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(b, (h // ph) * (w // pw), c * ph * pw)
            )
        if pattern == "b (h w) (c ph pw) -> b c (h ph) (w pw)":
            ph, pw, c = kwargs["ph"], kwargs["pw"], kwargs["c"]
            b, length, _ = x.shape
            h = length // kwargs["w"] if "w" in kwargs else None
            w = kwargs.get("w", length // h)
            return (
                x.reshape(b, h, w, c, ph, pw)
                .permute(0, 3, 1, 4, 2, 5)
                .reshape(b, c, h * ph, w * pw)
            )
        if pattern == "B L (H D) -> B H L D":
            heads = kwargs["H"]
            b, length, dim = x.shape
            return x.reshape(b, length, heads, dim // heads).permute(0, 2, 1, 3)
        raise ValueError(f"不支持的 rearrange 模式：{pattern}")


try:  # ComfyUI 内部模块，运行时才有；测试里 stub 后注入
    import comfy.conds
    import comfy.ldm.common_dit
    import comfy.utils
    from comfy.ldm.flux.layers import timestep_embedding
    from comfy.ldm.flux.math import apply_rope
    from comfy.ldm.modules.attention import optimized_attention_masked
except ImportError:  # pragma: no cover - 仅测试环境走这里
    comfy = None
    timestep_embedding = None
    apply_rope = None
    optimized_attention_masked = None


def _pack_refs(dit, ref_latents, bs, device, dtype):
    """Patchify reference latents into tokens + RoPE positions: each reference
    gets axis-0 index i+1 with its own y/x grid from 0. Returns
    ``(reftok (B, Lr, C*p*p), refpos (B, Lr, 3))``."""
    patch = dit.patch
    ref_tokens = []
    ref_pos = []
    for i, ref in enumerate(ref_latents):
        if ref.ndim == 5:  # (B, C, T, H, W) Wan21 layout, T == 1 for images
            rb, rc, rt, rh5, rw5 = ref.shape
            ref = ref.reshape(rb * rt, rc, rh5, rw5)
        ref = comfy.ldm.common_dit.pad_to_patch_size(
            ref.to(device, dtype), (patch, patch)
        )
        ref = comfy.utils.repeat_to_batch_size(ref, bs)
        rh, rw = ref.shape[-2] // patch, ref.shape[-1] // patch
        ref_tokens.append(
            rearrange(ref, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)
        )
        rid = torch.zeros(rh, rw, 3, device=device, dtype=torch.float32)
        rid[..., 0] = i + 1.0
        rid[..., 1] = torch.arange(rh, device=device, dtype=torch.float32)[:, None]
        rid[..., 2] = torch.arange(rw, device=device, dtype=torch.float32)[None, :]
        ref_pos.append(rid.reshape(1, rh * rw, 3).repeat(bs, 1, 1))
    return torch.cat(ref_tokens, dim=1), torch.cat(ref_pos, dim=1)


def _attn_kv(attn, x, freqs, mask=None, kv_capture=None, kv_cache=None,
             transformer_options={}):
    """comfy krea2 ``Attention.forward`` with optional K/V capture or cached-K/V
    injection. Both happen post-RoPE and pre-GQA-expansion."""
    q, k, v, gate = attn.wq(x), attn.wk(x), attn.wv(x), attn.gate(x)
    q = rearrange(q, "B L (H D) -> B H L D", H=attn.heads)
    k = rearrange(k, "B L (H D) -> B H L D", H=attn.kvheads)
    v = rearrange(v, "B L (H D) -> B H L D", H=attn.kvheads)
    q, k = attn.qknorm(q, k)
    if freqs is not None:
        q, k = apply_rope(q, k, freqs)
    if kv_capture is not None:
        kv_capture.append((k, v))
    if kv_cache is not None:
        # Cached ref K/V are already RoPE'd at their original positions.
        k = torch.cat((k, kv_cache[0].to(k.dtype)), dim=2)
        v = torch.cat((v, kv_cache[1].to(v.dtype)), dim=2)
    if attn.kvheads != attn.heads:
        rep = attn.heads // attn.kvheads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    out = optimized_attention_masked(q, k, v, attn.heads, mask=mask,
                                     skip_reshape=True,
                                     transformer_options=transformer_options)
    return attn.wo(out * F.sigmoid(gate))


def _block_kv_forward(block, x, vec, freqs, kv_capture=None, kv_cache=None,
                      transformer_options={}):
    """SingleStreamBlock forward (single-span modulation) with K/V capture /
    injection in the attention."""
    prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
    x = x + pregate * _attn_kv(
        block.attn, (1 + prescale) * block.prenorm(x) + preshift, freqs,
        kv_capture=kv_capture, kv_cache=kv_cache,
        transformer_options=transformer_options,
    )
    x = x + postgate * block.mlp((1 + postscale) * block.postnorm(x) + postshift)
    return x


def _block_ref_forward(block, x, vec, refvec, split, freqs, transformer_options):
    """SingleStreamBlock forward with per-span modulation: tokens ``[:split]``
    (text + noisy image) use ``vec`` (real t), tokens ``[split:]`` (clean
    reference tokens) use ``refvec`` (t=0)."""
    m = block.mod(vec)
    r = block.mod(refvec)

    def mod(h, scale, shift):
        return torch.cat(
            (
                (1 + m[scale]) * h[:, :split] + m[shift],
                (1 + r[scale]) * h[:, split:] + r[shift],
            ),
            dim=1,
        )

    def gate(h, g):
        return torch.cat((m[g] * h[:, :split], r[g] * h[:, split:]), dim=1)

    x = x + gate(
        block.attn(
            mod(block.prenorm(x), 0, 1),
            freqs,
            None,
            transformer_options=transformer_options,
        ),
        2,
    )
    x = x + gate(block.mlp(mod(block.postnorm(x), 3, 4)), 5)
    return x


def _forward_with_refs(self, x, timesteps, context, ref_latents, transformer_options):
    """Krea 2 SingleStreamDiT forward with reference latents appended at t=0
    ("index_timestep_zero"). Mirrors comfy.ldm.krea2.model.SingleStreamDiT._forward
    (including the 5D Wan21-latent handling) with the ref packing / modulation
    additions."""
    temporal = x.ndim == 5
    if temporal:
        b5, c5, t5, h5, w5 = x.shape
        x = x.reshape(b5 * t5, c5, h5, w5)
    bs, c, H_orig, W_orig = x.shape
    patch = self.patch
    x = comfy.ldm.common_dit.pad_to_patch_size(x, (patch, patch))
    H, W = x.shape[-2], x.shape[-1]
    h_, w_ = H // patch, W // patch
    device = x.device

    context = self._unpack_context(context)

    img = rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)

    # Pack each reference: RoPE axis-0 index i+1, own y/x grid from 0.
    reftok, refpos = _pack_refs(self, ref_latents, bs, device, x.dtype)
    reflen = reftok.shape[1]

    img = self.first(torch.cat((img, reftok), dim=1))

    t = self.tmlp(timestep_embedding(timesteps, self.tdim).unsqueeze(1).to(img.dtype))
    tvec = self.tproj(t)
    t0 = self.tmlp(
        timestep_embedding(torch.zeros_like(timesteps), self.tdim)
        .unsqueeze(1)
        .to(img.dtype)
    )
    tvec0 = self.tproj(t0)

    context = self.txtfusion(
        context, mask=None, transformer_options=transformer_options
    )
    context = self.txtmlp(context)

    txtlen, imglen = context.shape[1], img.shape[1]
    combined = torch.cat((context, img), dim=1)
    split = txtlen + imglen - reflen  # ref span start

    txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)
    imgids = torch.zeros(h_, w_, 3, device=device, dtype=torch.float32)
    imgids[..., 1] = torch.arange(h_, device=device, dtype=torch.float32)[:, None]
    imgids[..., 2] = torch.arange(w_, device=device, dtype=torch.float32)[None, :]
    imgpos = imgids.reshape(1, h_ * w_, 3).repeat(bs, 1, 1)
    pos = torch.cat((txtpos, imgpos, refpos), dim=1)

    freqs = self.pe_embedder(pos)

    for block in self.blocks:
        combined = _block_ref_forward(
            block, combined, tvec, tvec0, split, freqs, transformer_options
        )

    final = self.last(combined, t)
    out = final[:, txtlen:split, :]  # noisy target tokens only
    out = rearrange(
        out,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=h_,
        w=w_,
        ph=patch,
        pw=patch,
        c=self.channels,
    )
    out = out[:, :, :H_orig, :W_orig]
    if temporal:
        out = out.reshape(b5, t5, self.channels, H_orig, W_orig).movedim(1, 2)
    return out


# ---------------------------------------------------------------------------
# Isolated ref attention: one-pass ref K/V precompute + cached denoising
# ---------------------------------------------------------------------------


def _precompute_ref_kv(dit, x, timesteps, ref_latents, transformer_options):
    """Run only the clean reference tokens through the blocks at t=0 and record
    each block's post-RoPE K/V.

    An isolate-ref-attention LoRA never lets ref tokens see the text / noisy
    tokens, so this standalone pass produces exactly the K/V the refs would
    contribute inside a joint pass -- and they are timestep-invariant, so one
    pass serves the whole denoise."""
    bs = x.shape[0] * (x.shape[2] if x.ndim == 5 else 1)
    reftok, refpos = _pack_refs(dit, ref_latents, bs, x.device, x.dtype)
    h = dit.first(reftok)
    t0 = dit.tmlp(
        timestep_embedding(torch.zeros_like(timesteps), dit.tdim)
        .unsqueeze(1)
        .to(h.dtype)
    )
    tvec0 = dit.tproj(t0)
    freqs = dit.pe_embedder(refpos)

    ref_kv = []
    for block in dit.blocks:
        cap = []
        h = _block_kv_forward(
            block, h, tvec0, freqs, kv_capture=cap,
            transformer_options=transformer_options,
        )
        ref_kv.append(cap[0])
    return ref_kv


def _forward_with_cached_refs(self, x, timesteps, context, ref_kv, transformer_options):
    """Denoising pass with the reference tokens replaced by their cached K/V:
    the live sequence is just text + noisy image tokens, and every block's
    attention appends the cached ref K/V as extra keys. Matches the joint pass
    of an isolate-ref-attention LoRA without recomputing the refs each step."""
    temporal = x.ndim == 5
    if temporal:
        b5, c5, t5, h5, w5 = x.shape
        x = x.reshape(b5 * t5, c5, h5, w5)
    bs, c, H_orig, W_orig = x.shape
    patch = self.patch
    x = comfy.ldm.common_dit.pad_to_patch_size(x, (patch, patch))
    H, W = x.shape[-2], x.shape[-1]
    h_, w_ = H // patch, W // patch
    device = x.device

    context = self._unpack_context(context)

    img = self.first(
        rearrange(x, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)
    )

    t = self.tmlp(timestep_embedding(timesteps, self.tdim).unsqueeze(1).to(img.dtype))
    tvec = self.tproj(t)

    context = self.txtfusion(
        context, mask=None, transformer_options=transformer_options
    )
    context = self.txtmlp(context)

    txtlen, imglen = context.shape[1], img.shape[1]
    combined = torch.cat((context, img), dim=1)

    txtpos = torch.zeros(bs, txtlen, 3, device=device, dtype=torch.float32)
    imgids = torch.zeros(h_, w_, 3, device=device, dtype=torch.float32)
    imgids[..., 1] = torch.arange(h_, device=device, dtype=torch.float32)[:, None]
    imgids[..., 2] = torch.arange(w_, device=device, dtype=torch.float32)[None, :]
    imgpos = imgids.reshape(1, h_ * w_, 3).repeat(bs, 1, 1)
    pos = torch.cat((txtpos, imgpos), dim=1)

    freqs = self.pe_embedder(pos)

    for block, kv in zip(self.blocks, ref_kv):
        combined = _block_kv_forward(
            block, combined, tvec, freqs, kv_cache=kv,
            transformer_options=transformer_options,
        )

    final = self.last(combined, t)
    out = final[:, txtlen : txtlen + imglen, :]
    out = rearrange(
        out,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=h_,
        w=w_,
        ph=patch,
        pw=patch,
        c=self.channels,
    )
    out = out[:, :, :H_orig, :W_orig]
    if temporal:
        out = out.reshape(b5, t5, self.channels, H_orig, W_orig).movedim(1, 2)
    return out


def _ref_fingerprint(ref_latents, bs):
    """Cheap content key for the ref K/V cache: batch size + per-ref shape and
    two reduction sums (the ref tensors are rebuilt per step by comfy's cond
    batching, so object identity can't be used)."""
    key = [bs]
    for r in ref_latents:
        rf = r.float()
        key.append((tuple(r.shape), float(rf.sum()), float(rf.square().sum())))
    return tuple(key)


def apply_patch(model, kv_cache=False):
    """与原版 Krea2OstrisEditModelPatch.patch 完全一致的打补丁逻辑。"""
    m = model.clone()
    base_model = m.model
    dit = m.get_model_object("diffusion_model")

    orig_extra_conds = base_model.extra_conds
    orig_extra_conds_shapes = base_model.extra_conds_shapes
    orig_forward = dit.forward

    def extra_conds(**kwargs):
        out = orig_extra_conds(**kwargs)
        ref_latents = kwargs.get("reference_latents", None)
        if ref_latents is not None:
            out["ref_latents"] = comfy.conds.CONDList(
                [base_model.process_latent_in(lat) for lat in ref_latents]
            )
        return out

    def extra_conds_shapes(**kwargs):
        out = orig_extra_conds_shapes(**kwargs)
        ref_latents = kwargs.get("reference_latents", None)
        if ref_latents is not None:
            out["ref_latents"] = list(
                [1, 16, sum(map(lambda a: math.prod(a.size()), ref_latents)) // 16]
            )
        return out

    # Ref K/V cache for the kv_cache toggle: filled by a single ref-only
    # pass per run (t=0, refs attend only to each other, matching training)
    # and reused by every denoising call. Cleared at the start of each
    # sampling run so LoRA/weight changes between runs never serve stale
    # K/V; keyed on ref content + batch size so cond/uncond with different
    # refs coexist.
    state = {"last_sigma": None, "caches": {}}

    def forward(
        x,
        timesteps,
        context,
        attention_mask=None,
        transformer_options={},
        ref_latents=None,
        **kwargs,
    ):
        if ref_latents is None or len(ref_latents) == 0:
            return orig_forward(
                x,
                timesteps,
                context,
                attention_mask=attention_mask,
                transformer_options=transformer_options,
                **kwargs,
            )
        if not kv_cache:
            return _forward_with_refs(
                dit, x, timesteps, context, ref_latents, transformer_options
            )

        # New-run detection: sigmas only decrease within a run, and the
        # first call of a run sits at sample_sigmas[0] when available.
        sig = float(timesteps.max())
        sample_sigmas = transformer_options.get("sample_sigmas", None)
        new_run = state["last_sigma"] is None or sig > state["last_sigma"]
        if (
            sample_sigmas is not None
            and sig == float(sample_sigmas[0])
            and sig != state["last_sigma"]
        ):
            new_run = True
        if new_run:
            state["caches"].clear()
        state["last_sigma"] = sig

        bs = x.shape[0] * (x.shape[2] if x.ndim == 5 else 1)
        key = _ref_fingerprint(ref_latents, bs)
        ref_kv = state["caches"].get(key)
        if ref_kv is None:
            ref_kv = _precompute_ref_kv(
                dit, x, timesteps, ref_latents, transformer_options
            )
            state["caches"][key] = ref_kv
        return _forward_with_cached_refs(
            dit, x, timesteps, context, ref_kv, transformer_options
        )

    m.add_object_patch("extra_conds", extra_conds)
    m.add_object_patch("extra_conds_shapes", extra_conds_shapes)
    m.add_object_patch("diffusion_model.forward", forward)
    return m


class LNKrea2OstrisEditPatch(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LNKrea2OstrisEditPatch",
            display_name="LN-Krea2编辑补丁",
            category="LN/工具",
            description="给 Krea 2 模型打补丁，让它能读 conditioning 里的参考图 latent（index_timestep_zero 方式，与 ai-toolkit 编辑训练一致），完全仿照 ostris 的 Krea 2 Ostris Edit Model Patch。参考图由编码节点（如 Text Encode Krea 2 Ostris Edit 或官方 ReferenceLatent）塞进 conditioning，本节点只连模型；没有参考图时与原版模型完全一致，可常驻工作流。新版 ComfyUI 核心已原生支持参考图联合注意力，但没有 kv_cache 隔离几何，kv_cache 训练的 LoRA 必须用本节点并打开 KV缓存。",
            search_aliases=["Krea2", "Ostris", "编辑补丁", "kv_cache", "参考图"],
            inputs=[
                io.Model.Input(
                    "model",
                    display_name="模型",
                    tooltip="Krea 2 模型（编辑 LoRA 加载之后再连进来）：连线顺序 模型加载 → LoRA → 本节点 → 采样器。参考图不连本节点，由编码节点塞进 conditioning。",
                ),
                io.Boolean.Input(
                    "kv_cache",
                    display_name="KV缓存",
                    default=False,
                    label_on="开",
                    label_off="关",
                    tooltip="原版 kv_cache 开关：参考图的注意力 K/V 先单独算一遍（t=0、参考图只和自己算注意力）并缓存，每步直接注入，参考图不进每步序列。仅 ai-toolkit 用 kv_cache 训练的 LoRA 才开；普通编辑 LoRA 必须关，开了出图错误。",
                ),
            ],
            outputs=[
                io.Model.Output("model", display_name="模型"),
            ],
        )

    @classmethod
    def execute(cls, model, kv_cache: bool = False) -> io.NodeOutput:
        return io.NodeOutput(apply_patch(model, kv_cache))
