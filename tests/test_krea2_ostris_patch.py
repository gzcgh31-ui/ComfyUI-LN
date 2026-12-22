"""LN-Krea2编辑补丁测试：假 DiT/block/attn + comfy 内部模块 stub。

真机 Krea2 模型不在测试环境里，这里验证仿照逻辑本身：参考 token 打包
位置、联合 forward 输出形状、kv_cache 预计算的隔离性（K/V 与目标图/
时间步无关）、缓存命中与新 run 清缓存、patch 三处注册、无参考图走原版。
"""

import importlib
import sys
import types
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tests as _tests

_tests.install()

PACKAGE = "ln_nodes_krea2_patch_tests"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(ROOT / "nodes")]
    sys.modules[PACKAGE] = package

kp = importlib.import_module(f"{PACKAGE}.krea2_ostris_patch")

# ---- comfy 内部模块 stub（简单等价实现） ----


def _pad_to_patch_size(x, patch):
    ph, pw = patch
    h, w = x.shape[-2], x.shape[-1]
    pad_h = (ph - h % ph) % ph
    pad_w = (pw - w % pw) % pw
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    return x


def _repeat_to_batch_size(x, bs):
    if x.shape[0] == bs:
        return x
    return x.repeat(bs // x.shape[0] + 1, *([1] * (x.ndim - 1)))[:bs]


def _timestep_embedding(timesteps, dim):
    return timesteps.float().unsqueeze(1) * torch.ones(1, dim) / 1000.0


def _apply_rope(q, k, freqs):
    return q, k


def _optimized_attention_masked(q, k, v, heads, mask=None, skip_reshape=False,
                                transformer_options={}):
    out = F.scaled_dot_product_attention(q, k, v)
    b, h, length, d = out.shape
    return out.permute(0, 2, 1, 3).reshape(b, length, h * d)


kp.comfy = types.SimpleNamespace(
    conds=types.SimpleNamespace(CONDList=lambda items: ("CONDList", items)),
    ldm=types.SimpleNamespace(
        common_dit=types.SimpleNamespace(pad_to_patch_size=_pad_to_patch_size)
    ),
    utils=types.SimpleNamespace(repeat_to_batch_size=_repeat_to_batch_size),
)
kp.timestep_embedding = _timestep_embedding
kp.apply_rope = _apply_rope
kp.optimized_attention_masked = _optimized_attention_masked

# ---- 假 Krea2 DiT（属性与原代码访问的一致） ----

CHANNELS = 4
PATCH = 2
DIM = CHANNELS * PATCH * PATCH  # 16
TDIM = 8
TXTDIM = 12


class _QKNorm(nn.Module):
    def forward(self, q, k):
        return q, k


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = 4
        self.kvheads = 2
        head_dim = DIM // self.heads
        self.wq = nn.Linear(DIM, self.heads * head_dim, bias=False)
        self.wk = nn.Linear(DIM, self.kvheads * head_dim, bias=False)
        self.wv = nn.Linear(DIM, self.kvheads * head_dim, bias=False)
        self.gate = nn.Linear(DIM, DIM, bias=False)
        self.qknorm = _QKNorm()
        self.wo = nn.Linear(DIM, DIM, bias=False)

    def forward(self, x, freqs, mask=None, transformer_options={}):
        # 与 _attn_kv 相同路径（无 capture/inject），供 _block_ref_forward 用
        return kp._attn_kv(self, x, freqs, mask=mask,
                           transformer_options=transformer_options)


class _Mod(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(TDIM, 6 * DIM)

    def forward(self, vec):
        # vec (B,1,TDIM) -> 6 个 (B,1,DIM)
        out = self.lin(vec)
        return tuple(out.chunk(6, dim=-1))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mod = _Mod()
        self.prenorm = nn.LayerNorm(DIM)
        self.attn = _Attn()
        self.postnorm = nn.LayerNorm(DIM)
        self.mlp = nn.Linear(DIM, DIM)


class _TxtFusion(nn.Module):
    def forward(self, x, mask=None, transformer_options={}):
        return x


class _Last(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(DIM, DIM)

    def forward(self, x, t):
        return self.lin(x)


class _Dit(nn.Module):
    def __init__(self, blocks=2):
        super().__init__()
        self.patch = PATCH
        self.channels = CHANNELS
        self.tdim = TDIM
        self.first = nn.Linear(DIM, DIM)
        self.tmlp = nn.Linear(TDIM, TDIM)
        self.tproj = nn.Linear(TDIM, TDIM)
        self.txtfusion = _TxtFusion()
        self.txtmlp = nn.Linear(TXTDIM, DIM)
        self.blocks = nn.ModuleList([_Block() for _ in range(blocks)])
        self.last = _Last()
        self.orig_calls = 0

    def _unpack_context(self, context):
        return context

    def pe_embedder(self, pos):
        return pos

    def forward(self, x, timesteps, context, attention_mask=None,
                transformer_options={}, **kwargs):
        self.orig_calls += 1
        return torch.zeros_like(x)


def _make_dit(seed=0):
    torch.manual_seed(seed)
    return _Dit().eval()


def _inputs(bs=1, h=8, w=6, txtlen=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(bs, CHANNELS, h, w, generator=g)
    context = torch.randn(bs, txtlen, TXTDIM, generator=g)
    timesteps = torch.full((bs,), 500.0)
    refs = [torch.randn(1, CHANNELS, 8, 8, generator=g),
            torch.randn(1, CHANNELS, 4, 6, generator=g)]
    return x, timesteps, context, refs


class PackRefsTests(unittest.TestCase):
    def test_positions_axis0_and_grid(self):
        dit = _make_dit()
        refs = [torch.randn(1, CHANNELS, 4, 6), torch.randn(1, CHANNELS, 2, 2)]
        tok, pos = kp._pack_refs(dit, refs, bs=1, device=torch.device("cpu"),
                                 dtype=torch.float32)
        # ref1: 2x3=6 token，ref2: 1x1=1 token
        self.assertEqual(tok.shape, (1, 7, DIM))
        self.assertEqual(pos.shape, (1, 7, 3))
        self.assertTrue(torch.all(pos[0, :6, 0] == 1.0))
        self.assertTrue(torch.all(pos[0, 6:, 0] == 2.0))
        # y/x 网格从 0
        self.assertEqual(pos[0, :6, 1].tolist(), [0, 0, 0, 1, 1, 1])
        self.assertEqual(pos[0, :6, 2].tolist(), [0, 1, 2, 0, 1, 2])

    def test_5d_and_batch_repeat_and_pad(self):
        dit = _make_dit()
        ref5d = torch.randn(1, CHANNELS, 1, 5, 5)  # 奇数边长需 pad 到 patch 倍数
        tok, pos = kp._pack_refs(dit, [ref5d], bs=3, device=torch.device("cpu"),
                                 dtype=torch.float32)
        self.assertEqual(tok.shape, (3, 9, DIM))  # pad 后 6x6 -> 3x3 token
        self.assertEqual(pos.shape, (3, 9, 3))


class ForwardWithRefsTests(unittest.TestCase):
    def test_output_shape_is_target_only(self):
        dit = _make_dit()
        x, t, ctx, refs = _inputs()
        with torch.no_grad():
            out = kp._forward_with_refs(dit, x, t, ctx, refs, {})
        self.assertEqual(out.shape, x.shape)

    def test_5d_output_shape(self):
        dit = _make_dit()
        x, t, ctx, refs = _inputs()
        x5 = x.unsqueeze(2)
        with torch.no_grad():
            out = kp._forward_with_refs(dit, x5, t, ctx, refs, {})
        self.assertEqual(out.shape, x5.shape)

    def test_refs_affect_output(self):
        dit = _make_dit()
        x, t, ctx, refs = _inputs()
        with torch.no_grad():
            out1 = kp._forward_with_refs(dit, x, t, ctx, refs, {})
            out2 = kp._forward_with_refs(dit, x, t, ctx, [r + 1 for r in refs], {})
        self.assertFalse(torch.allclose(out1, out2))


class KvCacheTests(unittest.TestCase):
    def test_precompute_isolated_from_target_and_timestep(self):
        # kv_cache 语义：参考 K/V 只取决于参考图本身，与目标图/时间步无关
        dit = _make_dit()
        x, t, ctx, refs = _inputs()
        x2, t2, _, _ = _inputs(seed=99)
        t2 = torch.full_like(t2, 10.0)
        with torch.no_grad():
            kv1 = kp._precompute_ref_kv(dit, x, t, refs, {})
            kv2 = kp._precompute_ref_kv(dit, x2, t2, refs, {})
        self.assertEqual(len(kv1), len(dit.blocks))
        for (k1, v1), (k2, v2) in zip(kv1, kv2):
            self.assertTrue(torch.equal(k1, k2))
            self.assertTrue(torch.equal(v1, v2))
            # post-RoPE、GQA 展开前：kvheads=2，ref token 总数 16+6=22
            self.assertEqual(k1.shape, (1, 2, 22, DIM // 4))

    def test_cached_forward_shape_and_ref_sensitivity(self):
        dit = _make_dit()
        x, t, ctx, refs = _inputs()
        with torch.no_grad():
            kv = kp._precompute_ref_kv(dit, x, t, refs, {})
            out1 = kp._forward_with_cached_refs(dit, x, t, ctx, kv, {})
            kv2 = kp._precompute_ref_kv(dit, x, t, [r + 1 for r in refs], {})
            out2 = kp._forward_with_cached_refs(dit, x, t, ctx, kv2, {})
            out5 = kp._forward_with_cached_refs(
                dit, x.unsqueeze(2), t, ctx, kv, {})
        self.assertEqual(out1.shape, x.shape)
        self.assertEqual(out5.shape, x.unsqueeze(2).shape)
        self.assertFalse(torch.allclose(out1, out2))

    def test_fingerprint(self):
        refs = [torch.ones(1, CHANNELS, 4, 4)]
        self.assertEqual(kp._ref_fingerprint(refs, 1),
                         kp._ref_fingerprint([refs[0].clone()], 1))
        self.assertNotEqual(kp._ref_fingerprint(refs, 1),
                            kp._ref_fingerprint(refs, 2))
        self.assertNotEqual(kp._ref_fingerprint(refs, 1),
                            kp._ref_fingerprint([refs[0] + 1], 1))


class _FakeBaseModel:
    def extra_conds(self, **kwargs):
        return {"orig": True}

    def extra_conds_shapes(self, **kwargs):
        return {}

    def process_latent_in(self, lat):
        return lat * 2


class _FakePatcher:
    def __init__(self, dit):
        self.model = _FakeBaseModel()
        self._dit = dit
        self.patches = {}

    def clone(self):
        return _FakePatcher(self._dit)

    def get_model_object(self, name):
        assert name == "diffusion_model"
        return self._dit

    def add_object_patch(self, name, value):
        self.patches[name] = value


class PatchTests(unittest.TestCase):
    def test_patch_registers_three_and_extra_conds(self):
        dit = _make_dit()
        m = kp.apply_patch(_FakePatcher(dit), kv_cache=False)
        self.assertEqual(
            set(m.patches),
            {"extra_conds", "extra_conds_shapes", "diffusion_model.forward"},
        )
        refs = [torch.ones(1, CHANNELS, 4, 4), torch.ones(1, CHANNELS, 2, 6)]
        out = m.patches["extra_conds"](reference_latents=refs)
        self.assertTrue(out["orig"])
        tag, items = out["ref_latents"]
        self.assertEqual(tag, "CONDList")
        self.assertTrue(torch.equal(items[0], refs[0] * 2))
        shapes = m.patches["extra_conds_shapes"](reference_latents=refs)
        total = sum(r.numel() for r in refs)
        self.assertEqual(shapes["ref_latents"], [1, 16, total // 16])
        # 无参考图时不加 ref_latents
        self.assertNotIn("ref_latents", m.patches["extra_conds"]())

    def test_no_refs_calls_orig_forward(self):
        dit = _make_dit()
        m = kp.apply_patch(_FakePatcher(dit), kv_cache=True)
        x, t, ctx, _ = _inputs()
        out = m.patches["diffusion_model.forward"](x, t, ctx)
        self.assertEqual(dit.orig_calls, 1)
        self.assertEqual(out.shape, x.shape)
        m.patches["diffusion_model.forward"](x, t, ctx, ref_latents=[])
        self.assertEqual(dit.orig_calls, 2)

    def test_kv_cache_off_joint_forward(self):
        dit = _make_dit()
        m = kp.apply_patch(_FakePatcher(dit), kv_cache=False)
        x, t, ctx, refs = _inputs()
        with torch.no_grad():
            out = m.patches["diffusion_model.forward"](x, t, ctx, ref_latents=refs)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(dit.orig_calls, 0)

    def test_kv_cache_hit_and_new_run_clears(self):
        dit = _make_dit()
        m = kp.apply_patch(_FakePatcher(dit), kv_cache=True)
        forward = m.patches["diffusion_model.forward"]
        x, t, ctx, refs = _inputs()

        calls = []
        orig_precompute = kp._precompute_ref_kv

        def counting(*args, **kwargs):
            calls.append(1)
            return orig_precompute(*args, **kwargs)

        kp._precompute_ref_kv = counting
        try:
            with torch.no_grad():
                # 同一 run：sigma 递减，第二次命中缓存
                forward(x, torch.tensor([900.0]), ctx, ref_latents=refs)
                forward(x, torch.tensor([500.0]), ctx, ref_latents=refs)
                self.assertEqual(len(calls), 1)
                # 不同参考图：新 fingerprint，单独缓存
                forward(x, torch.tensor([400.0]), ctx,
                        ref_latents=[r + 1 for r in refs])
                self.assertEqual(len(calls), 2)
                # sigma 回升 = 新 run，清缓存后重算
                forward(x, torch.tensor([900.0]), ctx, ref_latents=refs)
                self.assertEqual(len(calls), 3)
                # sample_sigmas 首值且与上次不同 = 新 run
                forward(x, torch.tensor([500.0]), ctx, ref_latents=refs)
                self.assertEqual(len(calls), 3)
                forward(x, torch.tensor([800.0]), ctx, ref_latents=refs,
                        transformer_options={"sample_sigmas": torch.tensor([800.0, 500.0])})
                self.assertEqual(len(calls), 4)
        finally:
            kp._precompute_ref_kv = orig_precompute

    def test_execute_returns_patched_model(self):
        dit = _make_dit()
        result = kp.LNKrea2OstrisEditPatch.execute(_FakePatcher(dit), kv_cache=False)
        self.assertEqual(len(result[0].patches), 3)

    def test_schema(self):
        _tests.skip_if_stubbed(self)
        schema = kp.LNKrea2OstrisEditPatch.define_schema()
        self.assertEqual(schema.node_id, "LNKrea2OstrisEditPatch")
        self.assertEqual(schema.category, "LN/工具")
        self.assertEqual([i.id for i in schema.inputs], ["model", "kv_cache"])


if __name__ == "__main__":
    unittest.main()
