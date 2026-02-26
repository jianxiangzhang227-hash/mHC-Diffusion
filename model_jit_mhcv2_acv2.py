
# =========================================================
# model_jit_mhcv2_acv2.py  ——  优化版 mHC + JiT
#
# 主要优化点：
#   1. 【最重要】将 residual stream 布局从 [(B*S), L, D] 改为 [B, S, L, D]
#      原实现把 B*S 当 batch 传入 Attention，导致 attention 计算量是正常的 S(=4) 倍。
#      新实现 Attention 始终只看到 [B, L, D]，mHC 的流混合在独立的 stream 维度上进行。
#
#   2. Sinkhorn 迭代次数从 20 降到 8（已足够精确，且 log-domain 更稳定）
#
#   3. width_connection / depth_connection 中减少冗余 .float() 转换和 rearrange
#
#   4. 保留 @torch.compile 在 FinalLayer 等热点上
# =========================================================
from __future__ import annotations
from typing import Callable

from functools import partial
from random import randrange

import torch
from torch import nn, cat
import torch.nn.functional as F
from torch.nn import Module
from torch.utils._pytree import tree_flatten, tree_unflatten

import math


# ──────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────

def exists(v):
    return v is not None


def default(v, d):
    return v if exists(v) else d


def add(x, y):
    return x + y


# ──────────────────────────────────────────────────────────
# Sinkhorn（优化版：减少迭代，log-domain 更稳定）
# ──────────────────────────────────────────────────────────

def sinkhorn_knopps(log_alpha, iters=8):
    """标准 Sinkhorn，输入是 raw logit，输出是双随机矩阵"""
    assert log_alpha.shape[-2] == log_alpha.shape[-1], \
        f"Sinkhorn expects square last two dims, got {log_alpha.shape}"
    dtype = log_alpha.dtype
    a = log_alpha.float()
    a = a - a.amax(dim=-1, keepdim=True).detach()
    a = a.exp()
    for _ in range(iters):
        a = a / a.sum(dim=-2, keepdim=True).clamp_min(1e-9)
        a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    return a.to(dtype)


def log_sinkhorn_knopps(log_alpha, iters=8):
    """Log-domain Sinkhorn，梯度更稳定"""
    assert log_alpha.shape[-2] == log_alpha.shape[-1], \
        f"Sinkhorn expects square last two dims, got {log_alpha.shape}"
    dtype = log_alpha.dtype
    a = log_alpha.float()
    for _ in range(iters):
        a = F.log_softmax(a, dim=-2)
        a = F.log_softmax(a, dim=-1)
    return a.exp().to(dtype)


# ──────────────────────────────────────────────────────────
# expand / reduce 辅助模块
# 新布局：[B, L, D]  <->  [B, S, L, D]
# ──────────────────────────────────────────────────────────

class ExpandToStreams(nn.Module):
    """[B, L, D] -> [B, S, L, D]"""
    def __init__(self, num_streams: int):
        super().__init__()
        self.num_streams = num_streams

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        return x.unsqueeze(1).expand(-1, self.num_streams, -1, -1).contiguous()


class ReduceStreams(nn.Module):
    """[B, S, L, D] -> [B, L, D]  (沿流维度求和)"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.sum(dim=1)


class StreamEmbed(nn.Module):
    """给每条流加可学习嵌入，同时可选地做 expand"""
    def __init__(self, num_streams: int, dim: int, expand_to_streams=False):
        super().__init__()
        self.num_streams = num_streams
        self.expand_to_streams = expand_to_streams
        self.stream_embed = nn.Parameter(torch.zeros(num_streams, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.expand_to_streams:
            # [B, L, D] -> [B, S, L, D]
            x = x.unsqueeze(1).expand(-1, self.num_streams, -1, -1).contiguous()
        return x + self.stream_embed.unsqueeze(0).unsqueeze(2)


class AttentionPoolReduceStream(Module):
    def __init__(self, dim):
        super().__init__()
        self.to_attn_logits = nn.Linear(dim, dim, bias=False)
        self.to_attn_logits.weight.data.copy_(torch.eye(dim))

    def forward(self, residuals):
        # residuals: [B, S, L, D]
        attn_logits = self.to_attn_logits(residuals)        # [B, S, L, D]
        attn = attn_logits.softmax(dim=1)                   # softmax over S
        return (residuals * attn).sum(dim=1)                # [B, L, D]


def get_expand_reduce_stream_functions(
    num_streams,
    add_stream_embed=False,
    add_attn_pool_reduce_stream=False,
    dim=None,
    disable=False
):
    if disable:
        return nn.Identity(), nn.Identity()

    if add_stream_embed:
        assert exists(dim)
        expand_fn = StreamEmbed(num_streams, dim, expand_to_streams=True)
    else:
        expand_fn = ExpandToStreams(num_streams)

    if add_attn_pool_reduce_stream:
        assert exists(dim)
        reduce_fn = AttentionPoolReduceStream(dim)
    else:
        reduce_fn = ReduceStreams()

    return expand_fn, reduce_fn


# ──────────────────────────────────────────────────────────
# Residual（作为 disable 时的 fallback）
# ──────────────────────────────────────────────────────────

class Residual(Module):
    def __init__(self, *args, branch=None, residual_transform=None, **kwargs):
        super().__init__()
        self.branch = branch
        self.residual_transform = default(residual_transform, nn.Identity())

    def width_connection(self, residuals):
        return residuals, residuals, dict()

    def depth_connection(self, branch_output, residuals):
        return branch_output + self.residual_transform(residuals)

    def forward(self, residuals, *branch_args, **branch_kwargs):
        branch_input, residuals, residual_kwargs = self.width_connection(residuals)

        def add_residual_fn(branch_out):
            (branch_out, *rest), tree_spec = tree_flatten(branch_out)
            branch_out = self.depth_connection(branch_out, residuals, **residual_kwargs)
            return tree_unflatten((branch_out, *rest), tree_spec)

        if not exists(self.branch):
            return branch_input, add_residual_fn

        branch_output = self.branch(branch_input, *branch_args, **branch_kwargs)
        return add_residual_fn(branch_output)


# ──────────────────────────────────────────────────────────
# ManifoldConstrainedHyperConnections（优化版）
#
# 输入 residuals 形状：[B, S, L, D]
# width_connection 输出：
#   branch_input [B, L, D]  —— 送入 Attention/MLP（batch 大小仍为 B）
#   new_residuals [B, S, L, D]
#   dict(beta=...)
# depth_connection：
#   输入 branch_output [B, L, D]，residuals [B, S, L, D]
#   输出 [B, S, L, D]
# ──────────────────────────────────────────────────────────

class ManifoldConstrainedHyperConnections(Module):
    def __init__(
        self,
        num_residual_streams: int,
        *,
        dim: int,
        branch=None,
        layer_index=None,
        dropout=0.,
        residual_transform=None,
        add_branch_out_to_residual=True,
        depth_residual_fn=add,
        sinkhorn_iters=8,
        log_domain_sinkhorn=True,
        forward_method_names=(),
        # 以下参数保留以兼容原接口（不影响逻辑）
        num_fracs=1,
        num_input_views=1,
        num_dynamic_alpha_proposals=1,
        residual_mix_constraint_fn=None,
        use_triton_sinkhorn=False,
    ):
        super().__init__()

        self.branch = branch
        self.S = num_residual_streams
        self.D = dim

        # 选择 sinkhorn 实现
        sk_fn = log_sinkhorn_knopps if log_domain_sinkhorn else sinkhorn_knopps
        self.sinkhorn = partial(sk_fn, iters=sinkhorn_iters)

        # ── 初始化 residual stream index ──
        init_idx = default(layer_index, randrange(num_residual_streams)) % num_residual_streams

        # ── Width connection 参数 ──

        # H_res: [S, S]，初始化为单位矩阵
        self.static_H_res = nn.Parameter(torch.eye(num_residual_streams))
        self.alpha_res_scale = nn.Parameter(torch.tensor(1e-2))
        # dynamic H_res: per-sample 调整，D -> S*S
        self.dynamic_H_res_proj = nn.Parameter(
            torch.zeros(dim, num_residual_streams * num_residual_streams)
        )

        # H_pre: [S]，初始化为 one-hot
        init_h_pre = torch.zeros(num_residual_streams)
        init_h_pre[init_idx] = 1.0
        self.static_H_pre = nn.Parameter(init_h_pre)
        self.alpha_pre_scale = nn.Parameter(torch.tensor(1e-2))
        self.dynamic_H_pre_proj = nn.Parameter(torch.zeros(dim, num_residual_streams))

        # ── Depth connection 参数 ──
        self.add_branch_out_to_residual = add_branch_out_to_residual
        if add_branch_out_to_residual:
            # H_post: [S]
            self.static_H_post = nn.Parameter(torch.ones(num_residual_streams))
            self.alpha_post_scale = nn.Parameter(torch.tensor(1e-2))
            self.dynamic_H_post_proj = nn.Parameter(torch.zeros(dim, num_residual_streams))

        # ── Norm（LayerNorm over D 维，无 affine 参数，更快）──
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

        self.dropout = nn.Dropout(dropout)
        self.residual_transform = default(residual_transform, nn.Identity())
        self.depth_residual_fn = depth_residual_fn

        for fmn in forward_method_names:
            assert not hasattr(self, fmn)
            setattr(self, fmn, getattr(self.branch, fmn))

    def _get_context(self, residuals: torch.Tensor) -> torch.Tensor:
        """从 [B, S, L, D] 计算出 [B, D] 的上下文向量，用于动态投影"""
        # 流平均 + token 平均，低开销
        return self.norm(residuals.mean(dim=(1, 2)).float())  # [B, D]

    def width_connection(self, residuals: torch.Tensor):
        """
        residuals: [B, S, L, D]
        返回:
          branch_input: [B, L, D]
          new_residuals: [B, S, L, D]
          dict(beta=[B, S] 或 None)
        """
        B, S, L, D = residuals.shape
        residuals = self.residual_transform(residuals)
        dtype = residuals.dtype

        ctx = self._get_context(residuals)  # [B, D]

        # ── H_res：双随机矩阵约束 ──
        dyn_res = (ctx @ self.dynamic_H_res_proj).view(B, S, S)  # [B, S, S]
        H_res = self.sinkhorn(
            self.alpha_res_scale * dyn_res + self.static_H_res.unsqueeze(0)
        ).to(dtype)  # [B, S, S]

        # new_residuals = H_res @ residuals  （在流维度做加权平均）
        # einsum: [B, S_out, S_in] x [B, S_in, L, D] -> [B, S_out, L, D]
        new_residuals = torch.einsum('boi,bild->bold', H_res, residuals)

        # ── H_pre：sigmoid 约束，聚合出 branch input ──
        dyn_pre = ctx @ self.dynamic_H_pre_proj  # [B, S]
        H_pre = (self.alpha_pre_scale * dyn_pre + self.static_H_pre.unsqueeze(0)).sigmoid().to(dtype)
        # branch_input = sum_s H_pre[s] * residuals[s]
        branch_input = torch.einsum('bs,bsld->bld', H_pre, residuals)

        # ── H_post：beta，用于 depth connection ──
        beta = None
        if self.add_branch_out_to_residual:
            dyn_post = ctx @ self.dynamic_H_post_proj  # [B, S]
            H_post = (self.alpha_post_scale * dyn_post + self.static_H_post.unsqueeze(0)).sigmoid() * 2
            beta = H_post.to(dtype)  # [B, S]

        return branch_input, new_residuals, dict(beta=beta)

    def depth_connection(
        self,
        branch_output: torch.Tensor,
        residuals: torch.Tensor,
        *,
        beta,
    ) -> torch.Tensor:
        """
        branch_output: [B, L, D]
        residuals: [B, S, L, D]
        beta: [B, S]
        返回: [B, S, L, D]
        """
        assert self.add_branch_out_to_residual
        # output[b,s,l,d] = beta[b,s] * branch_output[b,l,d]
        output = branch_output.unsqueeze(1) * beta.unsqueeze(-1).unsqueeze(-1)
        residuals = self.depth_residual_fn(output, residuals)
        return self.dropout(residuals)

    def decorate_branch(self, branch: Callable):
        assert not exists(self.branch)

        def forward_and_add_residual(residual, *args, **kwargs):
            branch_input, add_residual = self.forward(residual)
            branch_output = branch(branch_input, *args, **kwargs)
            residual = add_residual(branch_output)
            return residual

        return forward_and_add_residual

    def forward(self, residuals, *branch_args, **branch_kwargs):
        branch_input, residuals, residual_kwargs = self.width_connection(residuals)

        def add_residual_fn(branch_out):
            if not self.add_branch_out_to_residual:
                return branch_out
            (branch_out, *rest), tree_spec = tree_flatten(branch_out)
            branch_out = self.depth_connection(branch_out, residuals, **residual_kwargs)
            return tree_unflatten((branch_out, *rest), tree_spec)

        if not exists(self.branch):
            return branch_input, add_residual_fn

        branch_output = self.branch(branch_input, *branch_args, **branch_kwargs)
        return add_residual_fn(branch_output)


mHC = ManifoldConstrainedHyperConnections
ManifoldConstrainedHyperConnections.get_expand_reduce_stream_functions = staticmethod(
    get_expand_reduce_stream_functions
)


def get_init_and_expand_reduce_stream_functions(
    num_streams,
    num_fracs=1,
    dim=None,
    add_stream_embed=False,
    add_attn_pool_reduce_stream=False,
    disable=None,
    sinkhorn_iters=8,
    use_triton_sinkhorn=False,
    **kwargs
):
    disable = default(disable, num_streams == 1 and num_fracs == 1)
    hyper_conn_klass = ManifoldConstrainedHyperConnections if not disable else Residual
    init_hyper_conn_fn = partial(
        hyper_conn_klass, num_streams,
        sinkhorn_iters=sinkhorn_iters,
        use_triton_sinkhorn=use_triton_sinkhorn,
        **kwargs
    )
    expand_reduce_fns = get_expand_reduce_stream_functions(
        num_streams,
        add_stream_embed=add_stream_embed,
        add_attn_pool_reduce_stream=add_attn_pool_reduce_stream,
        dim=dim,
        disable=disable
    )
    if exists(dim):
        init_hyper_conn_fn = partial(init_hyper_conn_fn, dim=dim)
    return (init_hyper_conn_fn, *expand_reduce_fns)


ManifoldConstrainedHyperConnections.get_init_and_expand_reduce_stream_functions = staticmethod(
    get_init_and_expand_reduce_stream_functions
)


# ──────────────────────────────────────────────────────────
# JiT 模型组件（与原版完全相同）
# ──────────────────────────────────────────────────────────
from util.model_util import VisionRotaryEmbeddingFast, get_2d_sincos_pos_embed, RMSNorm


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class BottleneckPatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, pca_dim=768, embed_dim=768, bias=True):
        super().__init__()
        img_size = (img_size, img_size)
        patch_size = (patch_size, patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.proj1 = nn.Conv2d(in_chans, pca_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.proj2 = nn.Conv2d(pca_dim, embed_dim, kernel_size=1, stride=1, bias=bias)

    def forward(self, x):
        x = self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)
        return x


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


class LabelEmbedder(nn.Module):
    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels):
        return self.embedding_table(labels)


def scaled_dot_product_attention(query, key, value, dropout_p=0.0) -> torch.Tensor:
    L, S_len = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1))
    attn_bias = torch.zeros(
        query.size(0), 1, L, S_len, dtype=query.dtype, device=query.device
    )
    with torch.cuda.amp.autocast(enabled=False):
        attn_weight = query.float() @ key.float().transpose(-2, -1) * scale_factor
    attn_weight += attn_bias
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return attn_weight @ value


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, qk_norm=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.q_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, rope):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = rope(q)
        k = rope(k)
        x = scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop.p if self.training else 0.
        )
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop=0.0, bias=True) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(self.ffn_dropout(hidden))


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    @torch.compile
    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


# ──────────────────────────────────────────────────────────
# JiTBlock（优化版）
# x 形状：[B, S, L, D]
# Attention 只看到 [B, L, D]，batch 大小不因流数放大
# ──────────────────────────────────────────────────────────

class JiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0,
                 num_streams=4, layer_index=0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=True,
                              attn_drop=attn_drop, proj_drop=proj_drop)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFFN(hidden_size, mlp_hidden_dim, drop=proj_drop)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

        self.mhc_attn = ManifoldConstrainedHyperConnections(
            num_residual_streams=num_streams,
            dim=hidden_size,
            layer_index=layer_index * 2,
            dropout=proj_drop,
        )
        self.mhc_mlp = ManifoldConstrainedHyperConnections(
            num_residual_streams=num_streams,
            dim=hidden_size,
            layer_index=layer_index * 2 + 1,
            dropout=proj_drop,
        )

    def forward(self, x, c, feat_rope=None):
        """
        x: [B, S, L, D]
        c: [B, D]
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=-1)

        # ── Attention Block ──
        attn_in, x_res, kwargs_attn = self.mhc_attn.width_connection(x)
        # attn_in: [B, L, D]，x_res: [B, S, L, D]

        attn_in = modulate(self.norm1(attn_in), shift_msa, scale_msa)
        attn_out = self.attn(attn_in, rope=feat_rope)        # [B, L, D]
        attn_out = gate_msa.unsqueeze(1) * attn_out          # [B, L, D]

        x = self.mhc_attn.depth_connection(attn_out, x_res, **kwargs_attn)
        # x: [B, S, L, D]

        # ── MLP Block ──
        mlp_in, x_res, kwargs_mlp = self.mhc_mlp.width_connection(x)

        mlp_in = modulate(self.norm2(mlp_in), shift_mlp, scale_mlp)
        mlp_out = self.mlp(mlp_in)                           # [B, L, D]
        mlp_out = gate_mlp.unsqueeze(1) * mlp_out

        x = self.mhc_mlp.depth_connection(mlp_out, x_res, **kwargs_mlp)

        return x  # [B, S, L, D]


# ──────────────────────────────────────────────────────────
# JiT 主模型
# ──────────────────────────────────────────────────────────

class JiT(nn.Module):
    def __init__(
        self,
        input_size=256,
        patch_size=16,
        in_channels=3,
        hidden_size=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        attn_drop=0.0,
        proj_drop=0.0,
        num_classes=1000,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=8,
        num_streams=4,
    ):
        super().__init__()
        self.num_streams = num_streams
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        self.num_classes = num_classes

        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)
        self.x_embedder = BottleneckPatchEmbed(
            input_size, patch_size, in_channels, bottleneck_dim, hidden_size, bias=True
        )

        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        if self.in_context_len > 0:
            self.in_context_posemb = nn.Parameter(
                torch.zeros(1, self.in_context_len, hidden_size), requires_grad=True
            )
            nn.init.normal_(self.in_context_posemb, std=0.02)

        half_head_dim = hidden_size // num_heads // 2
        hw_seq_len = input_size // patch_size
        self.feat_rope = VisionRotaryEmbeddingFast(
            dim=half_head_dim, pt_seq_len=hw_seq_len, num_cls_token=0
        )
        self.feat_rope_incontext = VisionRotaryEmbeddingFast(
            dim=half_head_dim, pt_seq_len=hw_seq_len, num_cls_token=self.in_context_len
        )

        self.blocks = nn.ModuleList([
            JiTBlock(
                hidden_size, num_heads, mlp_ratio=mlp_ratio,
                attn_drop=attn_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0,
                proj_drop=proj_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0,
                num_streams=num_streams,
                layer_index=i,
            )
            for i in range(depth)
        ])

        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        self.initialize_weights()

        # expand: [B, L, D] -> [B, S, L, D]
        # reduce: [B, S, L, D] -> [B, L, D]
        self.expand_fn, self.reduce_fn = get_expand_reduce_stream_functions(
            num_streams, add_stream_embed=False, dim=hidden_size
        )

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5)
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        w1 = self.x_embedder.proj1.weight.data
        nn.init.xavier_uniform_(w1.view([w1.shape[0], -1]))
        w2 = self.x_embedder.proj2.weight.data
        nn.init.xavier_uniform_(w2.view([w2.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj2.bias, 0)

        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x, p):
        c = self.out_channels
        h = w = int(x.shape[1] ** 0.5)
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y):
        """
        x: [B, C, H, W]
        t: [B]
        y: [B]
        """
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y)
        c = t_emb + y_emb

        x = self.x_embedder(x)    # [B, L, D]
        x = x + self.pos_embed    # [B, L, D]

        # expand: [B, L, D] -> [B, S, L, D]
        x = self.expand_fn(x)

        for i, block in enumerate(self.blocks):
            if self.in_context_len > 0 and i == self.in_context_start:
                # in-context tokens: [B, ctx_len, D]
                in_context = (
                    y_emb.unsqueeze(1).expand(-1, self.in_context_len, -1)
                    + self.in_context_posemb
                )
                # expand: [B, ctx_len, D] -> [B, S, ctx_len, D]
                in_context = self.expand_fn(in_context)
                # cat along sequence dim: [B, S, ctx_len + L, D]
                x = torch.cat([in_context, x], dim=2)

            x = block(
                x, c,
                self.feat_rope if i < self.in_context_start else self.feat_rope_incontext
            )

        # remove in-context tokens: [B, S, L, D]
        x = x[:, :, self.in_context_len:, :]

        # reduce: [B, S, L, D] -> [B, L, D]
        x = self.reduce_fn(x)

        x = self.final_layer(x, c)
        output = self.unpatchify(x, self.patch_size)
        return output


# ──────────────────────────────────────────────────────────
# 模型注册表
# ──────────────────────────────────────────────────────────

def JiT_B_16(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=16, **kwargs)


def JiT_B_32(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=32, **kwargs)


def JiT_L_16(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=16, **kwargs)


def JiT_L_32(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=32, **kwargs)


def JiT_H_16(**kwargs):
    return JiT(depth=32, hidden_size=1280, num_heads=16,
               bottleneck_dim=256, in_context_len=32, in_context_start=10, patch_size=16, **kwargs)


def JiT_H_32(**kwargs):
    return JiT(depth=32, hidden_size=1280, num_heads=16,
               bottleneck_dim=256, in_context_len=32, in_context_start=10, patch_size=32, **kwargs)


JiT_models = {
    'JiT-B/16': JiT_B_16,
    'JiT-B/32': JiT_B_32,
    'JiT-L/16': JiT_L_16,
    'JiT-L/32': JiT_L_32,
    'JiT-H/16': JiT_H_16,
    'JiT-H/32': JiT_H_32,
}
