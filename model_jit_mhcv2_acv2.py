
#---------------------------------------------------------
# mHCv2
#---------------------------------------------------------
from __future__ import annotations
from typing import Callable

from functools import partial
from random import randrange

import torch
from torch import nn, cat
import torch.nn.functional as F
from torch.nn import Module, Sequential
from torch.utils._pytree import tree_flatten, tree_unflatten

from einops import rearrange, repeat, reduce, einsum
from einops.layers.torch import Rearrange, Reduce

"""
ein notation:
b - batch
d - feature dimension
s - residual streams
t - residual streams + num branch inputs
f - number of fractions (division of feature dimension space)
v - number of views for branch input
p - proposals
"""

# helper functions

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

def default(v, d):
    return v if exists(v) else d

def identity(t):
    return t

def add(x, y):
    return x + y

# sinkhorn

def l1norm(t, dim):
    return F.normalize(t, p = 1, dim = dim)

def sinkhorn_knopps(log_alpha, iters = 20):
    """Optimized version with inplace operations"""

    if iters <= 0:
        return log_alpha

    assert log_alpha.shape[-2] == log_alpha.shape[-1]

    dtype = log_alpha.dtype
    log_alpha = log_alpha.float()

    log_alpha = log_alpha - log_alpha.amax(dim = -2, keepdim = True).detach()

    alpha = log_alpha.exp()

    for _ in range(iters):
        alpha = alpha / alpha.sum(dim=-2, keepdim=True).clamp_min(1e-8)  # Inplace-style
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)  # Inplace-style

    return alpha.to(dtype)

def log_domain_sinkhorn_knopps(log_alpha, iters = 20):

    if iters <= 0:
        return log_alpha

    assert log_alpha.shape[-2] == log_alpha.shape[-1]

    dtype = log_alpha.dtype
    log_alpha = log_alpha.float()

    for _ in range(iters):
        log_alpha = F.log_softmax(log_alpha, dim = -2)
        log_alpha = F.log_softmax(log_alpha, dim = -1)

    return log_alpha.exp().to(dtype)

# main functions

def get_expand_reduce_stream_functions(
    num_streams,
    add_stream_embed = False,
    add_attn_pool_reduce_stream = False,
    dim = None,
    disable = False
):
    if disable:
        return (nn.Identity(), nn.Identity())

    if add_stream_embed or add_attn_pool_reduce_stream:
        assert exists(dim), '`dim` must be passed into get_init_and_expand_reduce_stream_functions for returning an expansion function with stream embeddings added'

    if add_stream_embed:
        expand_fn = StreamEmbed(num_streams, dim, expand_to_streams = True)
    else:
        expand_fn = Reduce('... d -> ... s d', 'repeat', s = num_streams)

    if add_attn_pool_reduce_stream:
        reduce_fn = AttentionPoolReduceStream(dim)
    else:
        reduce_fn = Reduce('... s d -> ... d', 'sum')

    return expand_fn, reduce_fn

def get_init_and_expand_reduce_stream_functions(
    num_streams,
    num_fracs = 1,
    dim = None,
    add_stream_embed = False,
    add_attn_pool_reduce_stream = False,
    disable = None,
    sinkhorn_iters = 20,
    use_triton_sinkhorn = False,
    **kwargs
):
    disable = default(disable, num_streams == 1 and num_fracs == 1)

    hyper_conn_klass = ManifoldConstrainedHyperConnections if not disable else Residual

    init_hyper_conn_fn = partial(hyper_conn_klass, num_streams, num_fracs = num_fracs, sinkhorn_iters = sinkhorn_iters, use_triton_sinkhorn = use_triton_sinkhorn, **kwargs)

    expand_reduce_fns = get_expand_reduce_stream_functions(
        num_streams,
        add_stream_embed = add_stream_embed,
        add_attn_pool_reduce_stream = add_attn_pool_reduce_stream,
        dim = dim,
        disable = disable
    )

    if exists(dim):
        init_hyper_conn_fn = partial(init_hyper_conn_fn, dim = dim)

    return (init_hyper_conn_fn, *expand_reduce_fns)


# main classes

# residual base class

class Residual(Module):
    def __init__(
        self,
        *args,
        branch: Module | None = None,
        residual_transform: Module | None = None,
        **kwargs
    ):
        super().__init__()
        self.branch = branch
        self.residual_transform = default(residual_transform, nn.Identity())

    def width_connection(
        self,
        residuals
    ):
        return residuals, residuals, dict()

    def depth_connection(
        self,
        branch_output,
        residuals
    ):
        return branch_output + self.residual_transform(residuals)

    def decorate_branch(
        self,
        branch: Callable
    ):
        assert not exists(self.branch), 'branch was already wrapped on init'

        def forward_and_add_residual(residual, *args, **kwargs):
            branch_input, add_residual = self.forward(residual)

            branch_output = branch(branch_input, *args, **kwargs)

            residual = add_residual(branch_output)

            return residual

        return forward_and_add_residual

    def forward(
        self,
        residuals,
        *branch_args,
        **branch_kwargs
    ):

        branch_input, residuals, residual_kwargs = self.width_connection(residuals)

        def add_residual_fn(branch_out):
            (branch_out, *rest), tree_spec = tree_flatten(branch_out)

            branch_out = self.depth_connection(branch_out, residuals, **residual_kwargs)

            return tree_unflatten((branch_out, *rest), tree_spec)

        if not exists(self.branch):
            return branch_input, add_residual_fn

        branch_output = self.branch(branch_input, *branch_args, **branch_kwargs)

        return add_residual_fn(branch_output)

# hyper connection residual streams

class ManifoldConstrainedHyperConnections(Module):
    def __init__(
        self,
        num_residual_streams,
        *,
        dim,
        branch: Module | None = None,
        layer_index = None,
        dropout = 0.,
        residual_transform: Module | None = None, # to support resnet blocks where dimension in not equal to dimension out - usually a residual conv
        add_branch_out_to_residual = True,  # will disable depth connections (weighted residual sum with beta) if set False
        num_input_views = 1,                # allow for the branch module to receive multiple input views, dimension placed on the very left (before batch)
        depth_residual_fn = add,
        num_fracs = 1,                      # https://arxiv.org/abs/2503.14125
        sinkhorn_iters = 20,
        log_domain_sinkhorn = False,
        residual_mix_constraint_fn: Callable | None = None,
        forward_method_names: tuple[str, ...] = (),
        num_dynamic_alpha_proposals = 1,
        use_triton_sinkhorn = False,
    ):
        """
        Appendix J, Algorithm2 in - https://arxiv.org/abs/2409.19606
        """
        super().__init__()

        self.branch = branch

        # frac-connections paper - num_fracs > 1 will be the `m` in their paper https://arxiv.org/abs/2503.14125

        assert num_fracs >= 1

        self.num_fracs = num_fracs
        self.has_fracs = num_fracs > 1

        self.split_fracs = Rearrange('b ... (f d) -> b ... f d', f = num_fracs)
        self.merge_fracs = Rearrange('b ... f d -> b ... (f d)')

        assert divisible_by(dim, num_fracs), f'feature dimension ({dim}) must be divisible by the `num_fracs` ({num_fracs})'

        dim //= num_fracs # effective dim handled in dimension is feature dimension divided by num fractions

        # they used layernorm in paper, but rmsnorm is fine given what we know now

        self.norm = RMSNorm(dim)

        assert num_residual_streams > 0, '`num_residual_streams` must be greater than 0'

        self.num_residual_streams = num_residual_streams
        init_residual_index = default(layer_index, randrange(num_residual_streams)) % num_residual_streams # just choose one random residual stream if layer index not given

        # handle the parameter dimensions, which may require (num_residuals x num_fractions) - generalizing hyper + frac connections

        num_residual_streams_fracs = num_residual_streams * num_fracs
        num_input_views_fracs = num_input_views * num_fracs

        self.num_fracs = num_fracs

        # width num residual streams

        assert num_input_views >= 1
        self.num_input_views = num_input_views

        # number of dynamic alpha proposals, for averaging Hres across proposals

        self.has_dynamic_alpha_proposals = num_dynamic_alpha_proposals > 1
        self.num_dynamic_alpha_proposals = num_dynamic_alpha_proposals

        # width connection

        init_alpha0 = torch.zeros((num_residual_streams_fracs, num_input_views_fracs))
        init_alpha0[init_residual_index, :] = 1.

        self.static_alpha = nn.Parameter(cat((init_alpha0, torch.eye(num_residual_streams_fracs)), dim = 1))

        self.dynamic_alpha_fn = nn.Parameter(torch.zeros(num_dynamic_alpha_proposals, dim, num_residual_streams_fracs + num_input_views_fracs))

        self.pre_branch_scale = nn.Parameter(torch.ones(1) * 1e-2)
        self.residual_scale = nn.Parameter(torch.ones(1) * 1e-2)

        # depth connection related (beta)

        self.add_branch_out_to_residual = add_branch_out_to_residual

        if add_branch_out_to_residual:
            self.static_beta = nn.Parameter(torch.ones(num_residual_streams, num_fracs, 1))

            self.dynamic_beta_fn = nn.Parameter(torch.zeros(dim, num_fracs))

            self.h_post_scale = nn.Parameter(torch.ones(()) * 1e-2)

        # Hres constraint related
        # by default is sinkhorn

        use_triton_sinkhorn_and_available = False

        if use_triton_sinkhorn:
            try:
                from hyper_connections.triton_sinkhorn import triton_sinkhorn, is_triton_available
                use_triton_sinkhorn_and_available = is_triton_available()
            except ImportError:
                use_triton_sinkhorn_and_available = False

        if use_triton_sinkhorn_and_available:
            self.residual_mix_constraint_fn = partial(triton_sinkhorn, iters = sinkhorn_iters)
        else:
            self.residual_mix_constraint_fn = default(
                residual_mix_constraint_fn,
                partial(sinkhorn_knopps if not log_domain_sinkhorn else log_domain_sinkhorn_knopps, iters = sinkhorn_iters)
            )

        # dropouts

        self.dropout = nn.Dropout(dropout)

        # maybe residual transform

        self.residual_transform = default(residual_transform, nn.Identity())

        # maybe custom depth connection residual function
        # this is to prepare for gating the addition of the branch outputs to the residual streams
        # needed for memory lanes a la RMT / LMM

        self.depth_residual_fn = depth_residual_fn

        # forwarding method names

        self.forward_method_names = forward_method_names

        for forward_method_name in self.forward_method_names:
            assert not hasattr(self, forward_method_name)

            fn = getattr(self.branch, forward_method_name)
            setattr(self, forward_method_name, fn)

    def width_connection(
        self,
        residuals
    ):
        streams, fracs = self.num_residual_streams, self.num_fracs

        residuals = self.residual_transform(residuals)

        # width connection

        # split out fractions - ensure contiguous for better memory access
        residuals = self.split_fracs(residuals).contiguous()

        # norm
        normed = self.norm(residuals)

        # alpha for weighted sum of residuals going into branch
        dtype = residuals.dtype
        normed = normed.float()

        # Optimize: combine rearrange operations
        wc_weight = einsum(normed, self.dynamic_alpha_fn.float(), '... d, p d mix -> p ... mix')
        wc_weight = rearrange(wc_weight, '... s1 f2 mix -> ... (s1 f2) mix').contiguous()

        # Pre-compute scales
        pre_branch_scale = repeat(self.pre_branch_scale.float(), '1 -> s', s = self.num_fracs)
        residual_scale = repeat(self.residual_scale.float(), '1 -> s', s = self.num_fracs * streams)
        alpha_scale = cat((pre_branch_scale, residual_scale))
        alpha_scale = repeat(alpha_scale, 'n -> (v n)', v = self.num_input_views)

        # Fused operation: scale and add
        dynamic_alpha = wc_weight * alpha_scale
        alpha = dynamic_alpha + self.static_alpha.float()

        # the alpha is now split and "manifold constrained" with sinkhorn and sigmoid
        alpha_pre, alpha_residual = alpha[..., :self.num_input_views * self.num_fracs], alpha[..., self.num_input_views * self.num_fracs:]

        alpha_pre = alpha_pre.sigmoid()
        alpha_residual = self.residual_mix_constraint_fn(alpha_residual)

        alpha = cat((alpha_pre, alpha_residual), dim = -1).contiguous()

        if self.has_dynamic_alpha_proposals:
            alpha = reduce(alpha, 'p ... -> ...', 'mean')
        else:
            alpha = rearrange(alpha, '1 ... -> ...')

        # Ensure contiguous before complex reshape
        alpha = rearrange(alpha, '... (s f) t -> ... s f t', s = streams).contiguous()

        # beta for weights from branch output back to residual streams
        beta = None

        if self.add_branch_out_to_residual:
            dc_weight = normed @ self.dynamic_beta_fn.float()
            dynamic_beta = dc_weight * self.h_post_scale.float()
            beta = dynamic_beta + self.static_beta.float()
            beta = (beta.sigmoid() * 2).contiguous()  # for "H_post" manifold constraint

        # Optimized einsum with contiguous inputs
        mix_h = einsum(alpha, residuals.float(), '... s f tf, ... s f d -> ... tf d')
        mix_h = rearrange(mix_h, '... (t f) d -> ... t f d', f = fracs).contiguous()

        if self.num_input_views == 1:
            branch_input, residuals = mix_h[..., 0, :, :], mix_h[..., 1:, :, :]
        else:
            branch_input, residuals = mix_h[..., :self.num_input_views, :, :], mix_h[..., self.num_input_views:, :, :]
            branch_input = rearrange(branch_input, 'b ... v f d -> v b ... f d')

        # maybe merge fractions back - ensure contiguous
        branch_input = self.merge_fracs(branch_input).contiguous()
        residuals = rearrange(residuals, 'b ... s f d -> b ... s (f d)').contiguous()

        # Convert back to original dtype
        branch_input, residuals = tuple(t.to(dtype) for t in (branch_input, residuals))

        if exists(beta):
            beta = beta.to(dtype)

        return branch_input, residuals, dict(beta = beta)

    def depth_connection(
        self,
        branch_output,
        residuals,
        *,
        beta
    ):
        assert self.add_branch_out_to_residual

        # maybe split fractions - ensure contiguous
        branch_output = self.split_fracs(branch_output).contiguous()

        # 'depth' connection
        dtype = residuals.dtype

        # Optimized einsum with contiguous inputs
        output = einsum(branch_output.float(), beta.float(), 'b ... f1 d, b ... s f1 f2 -> b ... s f2 d')

        # merge back fractions - ensure contiguous
        output = self.merge_fracs(output).contiguous()

        # channel first - fused operation
        residuals = self.depth_residual_fn(output.to(dtype), residuals)

        return self.dropout(residuals)

    def decorate_branch(
        self,
        branch: Callable
    ):
        assert not exists(self.branch), 'branch was already wrapped on init'

        def forward_and_add_residual(residual, *args, **kwargs):
            branch_input, add_residual = self.forward(residual)

            branch_output = branch(branch_input, *args, **kwargs)

            residual = add_residual(branch_output)

            return residual

        return forward_and_add_residual

    def forward(
        self,
        residuals,
        *branch_args,
        **branch_kwargs
    ):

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

ManifoldConstrainedHyperConnections.get_expand_reduce_stream_functions = staticmethod(get_expand_reduce_stream_functions)
ManifoldConstrainedHyperConnections.get_init_and_expand_reduce_stream_functions = staticmethod(get_init_and_expand_reduce_stream_functions)

# stream embed

class StreamEmbed(Module):
    def __init__(
        self,
        num_streams,
        dim,
        expand_to_streams = False
    ):
        super().__init__()
        self.num_streams = num_streams

        self.expand_to_streams = expand_to_streams
        self.stream_embed = nn.Parameter(torch.zeros(num_streams, dim))

    def forward(self, residuals):

        if self.expand_to_streams:
            residuals = repeat(residuals, '... d -> ... s d', s = self.num_streams)

        return residuals + self.stream_embed

# attention pool - taken from Enformer https://www.nature.com/articles/s41592-021-01252-x , in turn taken from somewhere else

class AttentionPoolReduceStream(Module):
    def __init__(self, dim):
        super().__init__()
        self.to_attn_logits = nn.Linear(dim, dim, bias = False)
        self.to_attn_logits.weight.data.copy_(torch.eye(dim))

    def forward(self, residuals):

        attn_logits = self.to_attn_logits(residuals)
        attn = attn_logits.softmax(dim = -2)

        return einsum(residuals, attn, '... s d, ... s d -> ... d')

# --------------------------------------------------------
# References:
# SiT: https://github.com/willisma/SiT
# Lightning-DiT: https://github.com/hustvl/LightningDiT
# --------------------------------------------------------
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from util.model_util import VisionRotaryEmbeddingFast, get_2d_sincos_pos_embed, RMSNorm


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class BottleneckPatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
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
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)
        return x


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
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
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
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
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels):
        embeddings = self.embedding_table(labels)
        return embeddings


def scaled_dot_product_attention(query, key, value, dropout_p=0.0) -> torch.Tensor:
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1))
    attn_bias = torch.zeros(query.size(0), 1, L, S, dtype=query.dtype).cuda()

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
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = rope(q)
        k = rope(k)

        x = scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)

        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        drop=0.0,
        bias=True
    ) -> None:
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
    """
    The final layer of JiT.
    """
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
        
        # === 新增 mHC 初始化 ===
        self.mhc_attn = ManifoldConstrainedHyperConnections(
            num_residual_streams=num_streams,
            dim=hidden_size,
            layer_index=layer_index * 2, # 确保索引唯一
            dropout=proj_drop
        )
        self.mhc_mlp = ManifoldConstrainedHyperConnections(
            num_residual_streams=num_streams,
            dim=hidden_size,
            layer_index=layer_index * 2 + 1,
            dropout=proj_drop
        )

    @torch.compile
    def forward(self, x,  c, feat_rope=None):
        # x 的形状是 [(B*S), L, D]，因为我们在 JiT 外部做了 expand
        
        # 这里的 c 是 [B, D]，我们需要 repeat 它以匹配 [(B*S), D]
        # 因为 adaLN 是作用在 mHC 聚合后的 branch_input 上的（那个是 [B, L, D]）
        # 所以这里的 c 不需要扩展，直接用！
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        
        # --- Attention Block ---
        # mHC Width Connection: 
        # 输入 x: [(B*S), L, D]
        # 输出 attn_in: [B, L, D] (聚合后), x_res: [(B*S), L, D] (H_res处理后), kwargs (beta)
        attn_in, x_res, kwargs_attn = self.mhc_attn.width_connection(x)
        
        # Standard Block Logic on aggregated stream
        attn_in = modulate(self.norm1(attn_in), shift_msa, scale_msa)
        attn_out = self.attn(attn_in, rope=feat_rope)
        attn_out = gate_msa.unsqueeze(1) * attn_out # Apply gate
        
        # mHC Depth Connection: 将结果写回多流
        x = self.mhc_attn.depth_connection(attn_out, x_res, **kwargs_attn)
        
        # --- MLP Block ---
        # mHC Width Connection
        mlp_in, x_res, kwargs_mlp = self.mhc_mlp.width_connection(x)
        
        # Standard Block Logic
        mlp_in = modulate(self.norm2(mlp_in), shift_mlp, scale_mlp)
        mlp_out = self.mlp(mlp_in)
        mlp_out = gate_mlp.unsqueeze(1) * mlp_out # Apply gate
        
        # mHC Depth Connection
        x = self.mhc_mlp.depth_connection(mlp_out, x_res, **kwargs_mlp)
        
        return x


class JiT(nn.Module):
    """
    Just image Transformer.
    """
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
        num_streams=4 # 默认流数
    ):
        super().__init__()
        self.num_streams = num_streams # 保存流数
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        self.num_classes = num_classes

        # time and class embed
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)

        # linear embed
        self.x_embedder = BottleneckPatchEmbed(input_size, patch_size, in_channels, bottleneck_dim, hidden_size, bias=True)

        # use fixed sin-cos embedding
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        # in-context cls token
        if self.in_context_len > 0:
            self.in_context_posemb = nn.Parameter(torch.zeros(1, self.in_context_len, hidden_size), requires_grad=True)
            torch.nn.init.normal_(self.in_context_posemb, std=.02)

        # rope
        half_head_dim = hidden_size // num_heads // 2
        hw_seq_len = input_size // patch_size
        self.feat_rope = VisionRotaryEmbeddingFast(
            dim=half_head_dim,
            pt_seq_len=hw_seq_len,
            num_cls_token=0
        )
        self.feat_rope_incontext = VisionRotaryEmbeddingFast(
            dim=half_head_dim,
            pt_seq_len=hw_seq_len,
            num_cls_token=self.in_context_len
        )

        # transformer
        self.blocks = nn.ModuleList([
            JiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                     attn_drop=attn_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0,
                     proj_drop=proj_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0,
                     # === 传递参数 ===
                     num_streams=num_streams,
                     layer_index=i)
            for i in range(depth)
        ])

        # linear predict
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        self.initialize_weights()
        # === 新增 mHC 的 expand/reduce 函数 ===
        self.expand_fn, self.reduce_fn = get_expand_reduce_stream_functions(
            num_streams, add_stream_embed=False, dim=hidden_size
        )

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w1 = self.x_embedder.proj1.weight.data
        nn.init.xavier_uniform_(w1.view([w1.shape[0], -1]))
        w2 = self.x_embedder.proj2.weight.data
        nn.init.xavier_uniform_(w2.view([w2.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj2.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x, p):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y):
        """
        x: (N, C, H, W)
        t: (N,)
        y: (N,)
        """
        # class and time embeddings
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y)
        c = t_emb + y_emb

        # forward JiT
        x = self.x_embedder(x)
        x += self.pos_embed # [B, L, D]

        # === 核心修改：扩展流 ===
        # [B, L, D] -> [(B*S), L, D]
        # mHCv2 的 expand_fn 内部使用了 rearrange(..., '(b s) ...')，所以它会堆叠 batch
        x = self.expand_fn(x) 

        for i, block in enumerate(self.blocks):
            # in-context
            if self.in_context_len > 0 and i == self.in_context_start:
                in_context_tokens = y_emb.unsqueeze(1).repeat(1, self.in_context_len, 1)
                in_context_tokens += self.in_context_posemb
                
                # === 注意：In-context token 也需要扩展以匹配多流 x ===
                in_context_tokens = self.expand_fn(in_context_tokens)
                
                x = torch.cat([in_context_tokens, x], dim=1)
            
            x = block(x, c, self.feat_rope if i < self.in_context_start else self.feat_rope_incontext)

        x = x[:, self.in_context_len:]

        # === 核心修改：收缩流 ===
        # [(B*S), L, D] -> [B, L, D] (Sum reduction by default in mHCv2)
        x = self.reduce_fn(x)

        x = self.final_layer(x, c)
        output = self.unpatchify(x, self.patch_size)

        return output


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
'''
#---------------------------------------------------------
# mHCv2
#---------------------------------------------------------
from __future__ import annotations
from typing import Callable

from functools import partial
from random import randrange

import torch
from torch import nn, cat
import torch.nn.functional as F
from torch.nn import Module, Sequential
from torch.utils._pytree import tree_flatten, tree_unflatten
from torch.nn import Parameter 
from einops import rearrange, repeat, reduce, einsum
from einops.layers.torch import Rearrange, Reduce


from torch import cat, eye, zeros, ones
from torch.nn import Parameter, Module
from typing import Callable, Optional

"""
ein notation:
b - batch
d - feature dimension
s - residual streams
t - residual streams + num branch inputs
f - number of fractions (division of feature dimension space)
v - number of views for branch input
p - proposals
"""

# helper functions

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

def default(v, d):
    return v if exists(v) else d

def identity(t):
    return t

def add(x, y):
    return x + y

# sinkhorn

def l1norm(t, dim):
    return F.normalize(t, p = 1, dim = dim)

def sinkhorn_knopps(log_alpha, iters = 20):
    """Optimized version with inplace operations"""

    if iters <= 0:
        return log_alpha

    assert log_alpha.shape[-2] == log_alpha.shape[-1]

    dtype = log_alpha.dtype
    log_alpha = log_alpha.float()

    log_alpha = log_alpha - log_alpha.amax(dim = -2, keepdim = True).detach()

    alpha = log_alpha.exp()

    for _ in range(iters):
        alpha = alpha / alpha.sum(dim=-2, keepdim=True).clamp_min(1e-8)  # Inplace-style
        alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)  # Inplace-style

    return alpha.to(dtype)

def log_domain_sinkhorn_knopps(log_alpha, iters = 20):

    if iters <= 0:
        return log_alpha

    assert log_alpha.shape[-2] == log_alpha.shape[-1]

    dtype = log_alpha.dtype
    log_alpha = log_alpha.float()

    for _ in range(iters):
        log_alpha = F.log_softmax(log_alpha, dim = -2)
        log_alpha = F.log_softmax(log_alpha, dim = -1)

    return log_alpha.exp().to(dtype)

# main functions

def get_expand_reduce_stream_functions(
    num_streams,
    add_stream_embed = False,
    add_attn_pool_reduce_stream = False,
    dim = None,
    disable = False
):
    if disable:
        return (nn.Identity(), nn.Identity())

    if add_stream_embed or add_attn_pool_reduce_stream:
        assert exists(dim), '`dim` must be passed into get_init_and_expand_reduce_stream_functions for returning an expansion function with stream embeddings added'

    if add_stream_embed:
        expand_fn = StreamEmbed(num_streams, dim, expand_to_streams = True)
    else:
        expand_fn = Reduce('... d -> ... s d', 'repeat', s = num_streams)

    if add_attn_pool_reduce_stream:
        reduce_fn = AttentionPoolReduceStream(dim)
    else:
        reduce_fn = Reduce('... s d -> ... d', 'sum')

    return expand_fn, reduce_fn

def get_init_and_expand_reduce_stream_functions(
    num_streams,
    num_fracs = 1,
    dim = None,
    add_stream_embed = False,
    add_attn_pool_reduce_stream = False,
    disable = None,
    sinkhorn_iters = 20,
    use_triton_sinkhorn = False,
    **kwargs
):
    disable = default(disable, num_streams == 1 and num_fracs == 1)

    hyper_conn_klass = ManifoldConstrainedHyperConnections if not disable else Residual

    init_hyper_conn_fn = partial(hyper_conn_klass, num_streams, num_fracs = num_fracs, sinkhorn_iters = sinkhorn_iters, use_triton_sinkhorn = use_triton_sinkhorn, **kwargs)

    expand_reduce_fns = get_expand_reduce_stream_functions(
        num_streams,
        add_stream_embed = add_stream_embed,
        add_attn_pool_reduce_stream = add_attn_pool_reduce_stream,
        dim = dim,
        disable = disable
    )

    if exists(dim):
        init_hyper_conn_fn = partial(init_hyper_conn_fn, dim = dim)

    return (init_hyper_conn_fn, *expand_reduce_fns)


# main classes

# residual base class

class Residual(Module):
    def __init__(
        self,
        *args,
        branch: Module | None = None,
        residual_transform: Module | None = None,
        **kwargs
    ):
        super().__init__()
        self.branch = branch
        self.residual_transform = default(residual_transform, nn.Identity())

    def width_connection(
        self,
        residuals
    ):
        return residuals, residuals, dict()

    def depth_connection(
        self,
        branch_output,
        residuals
    ):
        return branch_output + self.residual_transform(residuals)

    def decorate_branch(
        self,
        branch: Callable
    ):
        assert not exists(self.branch), 'branch was already wrapped on init'

        def forward_and_add_residual(residual, *args, **kwargs):
            branch_input, add_residual = self.forward(residual)

            branch_output = branch(branch_input, *args, **kwargs)

            residual = add_residual(branch_output)

            return residual

        return forward_and_add_residual

    def forward(
        self,
        residuals,
        *branch_args,
        **branch_kwargs
    ):

        branch_input, residuals, residual_kwargs = self.width_connection(residuals)

        def add_residual_fn(branch_out):
            (branch_out, *rest), tree_spec = tree_flatten(branch_out)

            branch_out = self.depth_connection(branch_out, residuals, **residual_kwargs)

            return tree_unflatten((branch_out, *rest), tree_spec)

        if not exists(self.branch):
            return branch_input, add_residual_fn

        branch_output = self.branch(branch_input, *branch_args, **branch_kwargs)

        return add_residual_fn(branch_output)

# hyper connection residual streams


class ManifoldConstrainedHyperConnections(nn.Module):
    def __init__(
        self,
        num_residual_streams,
        *,
        dim,
        branch: nn.Module | None = None,
        layer_index = None,
        dropout = 0.,
        residual_transform: nn.Module | None = None,
        add_branch_out_to_residual = True,
        num_input_views = 1,
        depth_residual_fn = add,
        num_fracs = 1,
        sinkhorn_iters = 20,
        log_domain_sinkhorn = False,
        residual_mix_constraint_fn: Callable | None = None,
        forward_method_names: tuple[str, ...] = (),
        num_dynamic_alpha_proposals = 1,
        use_triton_sinkhorn = False,
    ):
        """
        与原版 mHCv2 构造函数参数完全一致，保留所有逻辑开关。
        """
        super().__init__()

        self.branch = branch
        self.num_fracs = num_fracs
        self.has_fracs = num_fracs > 1
        
        # 维度校验与计算
        assert dim % num_fracs == 0, f'feature dimension ({dim}) must be divisible by the `num_fracs` ({num_fracs})'
        effective_dim = dim // num_fracs
        self.effective_dim = effective_dim

        # 归一化层
        self.norm = nn.RMSNorm(effective_dim)

        self.num_residual_streams = num_residual_streams
        from random import randrange
        init_residual_index = (layer_index if layer_index is not None else randrange(num_residual_streams)) % num_residual_streams

        num_residual_streams_fracs = num_residual_streams * num_fracs
        num_input_views_fracs = num_input_views * num_fracs
        self.num_input_views = num_input_views
        self.has_dynamic_alpha_proposals = num_dynamic_alpha_proposals > 1
        self.num_dynamic_alpha_proposals = num_dynamic_alpha_proposals

        # --- Width Connection 参数 (Alpha) ---
        init_alpha0 = zeros((num_residual_streams_fracs, num_input_views_fracs))
        init_alpha0[init_residual_index * num_fracs : (init_residual_index + 1) * num_fracs, :] = 1.
        
        # 静态 Alpha: [SF, VF + SF]
        self.static_alpha = Parameter(cat((init_alpha0, eye(num_residual_streams_fracs)), dim = 1))

        # 动态 Alpha 函数: [P, D_eff, VF + SF]
        self.dynamic_alpha_fn = Parameter(zeros(num_dynamic_alpha_proposals, effective_dim, num_residual_streams_fracs + num_input_views_fracs))

        self.pre_branch_scale = Parameter(ones(1) * 1e-2)
        self.residual_scale = Parameter(ones(1) * 1e-2)

        # --- Depth Connection 相关 (Beta) ---
        self.add_branch_out_to_residual = add_branch_out_to_residual
        if add_branch_out_to_residual:
            self.static_beta = Parameter(ones(num_residual_streams, num_fracs, 1))
            self.dynamic_beta_fn = Parameter(zeros(effective_dim, num_fracs))
            self.h_post_scale = Parameter(ones(()) * 1e-2)

        # --- Sinkhorn 约束函数 ---
        # 优先使用传入的函数，否则根据 log_domain_sinkhorn 选择
        if exists(residual_mix_constraint_fn):
            self.residual_mix_constraint_fn = residual_mix_constraint_fn
        else:
            sk_fn = log_domain_sinkhorn_knopps if log_domain_sinkhorn else sinkhorn_knopps
            self.residual_mix_constraint_fn = partial(sk_fn, iters = sinkhorn_iters)

        self.dropout = nn.Dropout(dropout)
        self.residual_transform = default(residual_transform, nn.Identity())
        self.depth_residual_fn = depth_residual_fn

        # 动态方法映射
        self.forward_method_names = forward_method_names
        for forward_method_name in self.forward_method_names:
            assert not hasattr(self, forward_method_name)
            fn = getattr(self.branch, forward_method_name)
            setattr(self, forward_method_name, fn)

    def width_connection(self, residuals):
        """
        核心加速点：在 [T, S, D] 布局下使用 matmul 和 view。
        T = Total_Tokens (B * N)
        """
        T, S, D = residuals.shape
        F = self.num_fracs
        Df = self.effective_dim
        Sf, Vf = S * F, self.num_input_views * F

        # 1. 残差转换与分段
        residuals = self.residual_transform(residuals)
        # [T, S, D] -> [T, S, F, Df] -> [T, Sf, Df]
        x_frac = residuals.view(T, S, F, Df).view(T, Sf, Df)

        # 2. 归一化
        normed = self.norm(x_frac) # [T, Sf, Df]

        # 3. 动态 Alpha 生成 (取代 einsum)
        # normed: [T, Sf, Df], dynamic_alpha_fn: [P, Df, VF+SF]
        dtype = residuals.dtype
        normed_float = normed.float()
        
        # 利用 matmul 实现: [P, T, Sf, Df] @ [P, Df, Mix] -> [P, T, Sf, Mix]
        # 这里先对 dynamic_alpha_fn 进行处理以支持 Proposals
        wc_weight = torch.matmul(normed_float, self.dynamic_alpha_fn.float()) # [P, T, Sf, Vf + Sf]

        # 4. Scaling 与静态 Alpha 融合
        pre_scale = self.pre_branch_scale.float().repeat(Vf)
        res_scale = self.residual_scale.float().repeat(Sf)
        alpha_scale = cat((pre_scale, res_scale), dim = 0) # [Vf + Sf]

        # 广播加法
        alpha = wc_weight * alpha_scale + self.static_alpha.float()

        # 5. 流形约束 (Sinkhorn & Sigmoid)
        # 分离 Views 部分和残差流部分
        alpha_pre = alpha[..., :Vf].sigmoid()
        alpha_residual = self.residual_mix_constraint_fn(alpha[..., Vf:])
        
        alpha = cat((alpha_pre, alpha_residual), dim = -1)

        # 聚合 Proposals: [P, T, Sf, Mix] -> [T, Sf, Mix]
        if self.has_dynamic_alpha_proposals:
            alpha = alpha.mean(dim = 0)
        else:
            alpha = alpha.squeeze(0)

        # 6. 混合计算 (Mix)
        # alpha_t: [T, Vf+Sf, Sf], res_float: [T, Sf, Df]
        # mix_h: [T, Vf+Sf, Df]
        res_float = x_frac.float()
        mix_h = torch.matmul(alpha.transpose(-1, -2), res_float)

        # 7. 拆分 Branch 输入与残差流
        # branch_input: [T, Vf, Df] -> [V, T, D] 或 [T, D]
        # residuals_next: [T, Sf, Df] -> [T, S, D]
        branch_in_raw = mix_h[:, :Vf, :].reshape(T, self.num_input_views, D)
        if self.num_input_views == 1:
            branch_input = branch_in_raw.squeeze(1)
        else:
            branch_input = branch_in_raw.transpose(0, 1) # [V, T, D]

        residuals_next = mix_h[:, Vf:, :].reshape(T, S, D)

        # 8. Beta 计算 (深度连接权重)
        beta = None
        if self.add_branch_out_to_residual:
            # normed_float: [T, Sf, Df], dynamic_beta_fn: [Df, F]
            # dc_weight: [T, Sf, F]
            dc_weight = torch.matmul(normed_float, self.dynamic_beta_fn.float())
            # 这里的逻辑对应原版: 将每个 stream 对应的 fracs 部分映射
            # 重塑为 [T, S, F, F] 后取对角线以匹配原版 static_beta 的 [S, F, 1]
            dynamic_beta = dc_weight.view(T, S, F, F).diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
            
            beta = dynamic_beta * self.h_post_scale.float() + self.static_beta.float()
            beta = beta.sigmoid() * 2

        # 转换为原始数据类型
        branch_input = branch_input.to(dtype)
        residuals_next = residuals_next.to(dtype)
        if exists(beta):
            beta = beta.to(dtype)

        return branch_input, residuals_next, dict(beta = beta, normed = normed)

    def depth_connection(
        self,
        branch_output,
        residuals,
        *,
        beta,
        normed
    ):
        """
        branch_output: [T, D]
        residuals: [T, S, D]
        """
        assert self.add_branch_out_to_residual
        T, S, D = residuals.shape
        F = self.num_fracs
        Df = self.effective_dim

        # 1. 拆分分段: [T, D] -> [T, 1, F, Df]
        branch_output_frac = branch_output.view(T, 1, F, Df)

        # 2. 深度连接矩阵乘法
        # beta: [T, S, F, 1], branch_output_frac: [T, 1, F, Df]
        # output: [T, S, F, Df]
        dtype = residuals.dtype
        output = branch_output_frac.float() * beta.float()

        # 3. 合并分段并执行残差加法
        output = output.reshape(T, S, D).to(dtype)
        residuals = self.depth_residual_fn(output, residuals)

        return self.dropout(residuals)

    def forward(
        self,
        residuals,
        *branch_args,
        **branch_kwargs
    ):
        # Width Connection
        branch_input, residuals, residual_kwargs = self.width_connection(residuals)

        def add_residual_fn(branch_out):
            if not self.add_branch_out_to_residual:
                return branch_out

            (branch_out, *rest), tree_spec = tree_flatten(branch_out)

            # 调用 Depth Connection
            branch_out = self.depth_connection(branch_out, residuals, **residual_kwargs)

            return tree_unflatten((branch_out, *rest), tree_spec)

        if not exists(self.branch):
            return branch_input, add_residual_fn

        # 调用 Branch 逻辑
        branch_output = self.branch(branch_input, *branch_args, **branch_kwargs)

        return add_residual_fn(branch_output)

    def decorate_branch(self, branch: Callable):
        assert not exists(self.branch), 'branch was already wrapped on init'
        def forward_and_add_residual(residual, *args, **kwargs):
            branch_input, add_residual = self.forward(residual)
            branch_output = branch(branch_input, *args, **kwargs)
            residual = add_residual(branch_output)
            return residual
        return forward_and_add_residual

mHC = ManifoldConstrainedHyperConnections

ManifoldConstrainedHyperConnections.get_expand_reduce_stream_functions = staticmethod(get_expand_reduce_stream_functions)
ManifoldConstrainedHyperConnections.get_init_and_expand_reduce_stream_functions = staticmethod(get_init_and_expand_reduce_stream_functions)

# stream embed

class StreamEmbed(Module):
    def __init__(
        self,
        num_streams,
        dim,
        expand_to_streams = False
    ):
        super().__init__()
        self.num_streams = num_streams

        self.expand_to_streams = expand_to_streams
        self.stream_embed = nn.Parameter(torch.zeros(num_streams, dim))

    def forward(self, residuals):

        if self.expand_to_streams:
            residuals = repeat(residuals, '... d -> ... s d', s = self.num_streams)

        return residuals + self.stream_embed

# attention pool - taken from Enformer https://www.nature.com/articles/s41592-021-01252-x , in turn taken from somewhere else

class AttentionPoolReduceStream(Module):
    def __init__(self, dim):
        super().__init__()
        self.to_attn_logits = nn.Linear(dim, dim, bias = False)
        self.to_attn_logits.weight.data.copy_(torch.eye(dim))

    def forward(self, residuals):

        attn_logits = self.to_attn_logits(residuals)
        attn = attn_logits.softmax(dim = -2)

        return einsum(residuals, attn, '... s d, ... s d -> ... d')

# --------------------------------------------------------
# References:
# SiT: https://github.com/willisma/SiT
# Lightning-DiT: https://github.com/hustvl/LightningDiT
# --------------------------------------------------------
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from util.model_util import VisionRotaryEmbeddingFast, get_2d_sincos_pos_embed, RMSNorm


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class BottleneckPatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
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
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)
        return x


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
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
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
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
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels):
        embeddings = self.embedding_table(labels)
        return embeddings


def scaled_dot_product_attention(query, key, value, dropout_p=0.0) -> torch.Tensor:
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1))
    attn_bias = torch.zeros(query.size(0), 1, L, S, dtype=query.dtype).cuda()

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
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = rope(q)
        k = rope(k)

        x = scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)

        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        drop=0.0,
        bias=True
    ) -> None:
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
    """
    The final layer of JiT.
    """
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

class JiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0, 
                 num_streams=4, layer_index=0):
        super().__init__()
        self.num_streams = num_streams
        self.hidden_size = hidden_size
        
        # 使用标准的 RMSNorm
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=True,
                              attn_drop=attn_drop, proj_drop=proj_drop)
        
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFFN(hidden_size, mlp_hidden_dim, drop=proj_drop)
        
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

        # 参数初始化逻辑保持和 AC 版本一致
        self.H_res_logits = nn.Parameter(torch.full((num_streams, num_streams), -8.0).fill_diagonal_(0.0))
        
        idx_attn = (layer_index * 2) % num_streams
        idx_mlp = (layer_index * 2 + 1) % num_streams

        self.H_pre_logits_attn = nn.Parameter(torch.full((1, num_streams), -8.0))
        self.H_pre_logits_attn.data[0, idx_attn] = 0.0
        
        self.H_pre_logits_mlp = nn.Parameter(torch.full((1, num_streams), -8.0))
        self.H_pre_logits_mlp.data[0, idx_mlp] = 0.0
        
        self.H_post_logits = nn.Parameter(torch.zeros(1, num_streams))

    @torch.compile
    def forward(self, x_expanded, c, feat_rope=None):
        """
        x_expanded: [Total_Tokens, S, D]
        c: [B, D]
        """
        S = self.num_streams
        Total_Tokens, _, D = x_expanded.shape
        B = c.shape[0]
        N = Total_Tokens // B

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)

        # ======================================================================
        # --- PHASE 1: Attention ---
        # ======================================================================
        # 1.1 使用 Python 实现的 Sinkhorn (取自文件开头定义)
        H_res = sinkhorn_knopps(self.H_res_logits, iters=20)
        
        # 1.2 流间混合: [S, S] @ [Total_Tokens, S, D] -> [Total_Tokens, S, D]
        # 保存原始副本用于聚合 (H_pre 逻辑)
        x_for_agg = x_expanded.clone()
        x_expanded = torch.matmul(H_res, x_expanded)

        # 1.3 聚合 Branch 输入: [1, S] @ [Total_Tokens, S, D] -> [Total_Tokens, D]
        h_pre_attn = torch.softmax(self.H_pre_logits_attn, dim=-1)
        x_agg = torch.matmul(h_pre_attn, x_for_agg).squeeze(1)

        # 1.4 标准 Norm 与调制 (需要 View 回 [B, N, D])
        x_norm = self.norm1(x_agg)
        x_attn_in = modulate(x_norm.view(B, N, D), shift_msa, scale_msa)
        
        # 1.5 Attention 计算并拍扁
        x_attn_out = self.attn(x_attn_in, rope=feat_rope).view(Total_Tokens, D)
        
        # 1.6 写回多流 (H_post)
        h_post = torch.softmax(self.H_post_logits, dim=-1)
        # 应用门控
        gate = gate_msa.view(B, 1, D).expand(-1, N, -1).reshape(Total_Tokens, D)
        # [S] 与 [Total_Tokens, D] 做外积写回
        x_expanded += torch.einsum('s,nd->nsd', h_post[0], gate * x_attn_out)

        # ======================================================================
        # --- PHASE 2: MLP ---
        # ======================================================================
        # 2.1 混合
        x_for_agg_mlp = x_expanded.clone()
        x_expanded = torch.matmul(H_res, x_expanded)

        # 2.2 聚合
        h_pre_mlp = torch.softmax(self.H_pre_logits_mlp, dim=-1)
        x_agg_mlp = torch.matmul(h_pre_mlp, x_for_agg_mlp).squeeze(1)

        # 2.3 Norm 与调制
        x_norm_mlp = self.norm2(x_agg_mlp)
        x_mlp_in = modulate(x_norm_mlp.view(B, N, D), shift_mlp, scale_mlp).view(Total_Tokens, D)
        
        # 2.4 MLP
        x_mlp_out = self.mlp(x_mlp_in)
        
        # 2.5 写回
        gate_f = gate_mlp.view(B, 1, D).expand(-1, N, -1).reshape(Total_Tokens, D)
        x_expanded += torch.einsum('s,nd->nsd', h_post[0], gate_f * x_mlp_out)

        return x_expanded


class JiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0, 
                 num_streams=4, layer_index=0, num_fracs=1):
        super().__init__()
        self.num_streams = num_streams
        self.hidden_size = hidden_size
        
        self.norm1 = nn.RMSNorm(hidden_size, eps=1e-6)
        self.norm2 = nn.RMSNorm(hidden_size, eps=1e-6)
        
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=True,
                              attn_drop=attn_drop, proj_drop=proj_drop)
        
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFFN(hidden_size, mlp_hidden_dim, drop=proj_drop)
        
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
        
        # 实例化优化后的全功能动态 MHC
        self.mhc_attn = ManifoldConstrainedHyperConnections(
            num_residual_streams=num_streams,
            dim=hidden_size,
            num_fracs=num_fracs,
            layer_index=layer_index * 2,
            dropout=proj_drop
        )
        self.mhc_mlp = ManifoldConstrainedHyperConnections(
            num_residual_streams=num_streams,
            dim=hidden_size,
            num_fracs=num_fracs,
            layer_index=layer_index * 2 + 1,
            dropout=proj_drop
        )

    # 启用 torch.compile 是加速的关键，它会融合 MHC 内部的 Sinkhorn 循环和矩阵运算
    @torch.compile
    def forward(self, x, c, feat_rope=None):
        """
        x: [Total_Tokens, S, D]  (T = B * N)
        c: [B, D]
        """
        B = c.shape[0]
        T, S, D = x.shape
        N = T // B # 序列长度
        
        # 调制参数生成
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        
        # --- 1. Attention Branch ---
        # 调用优化版 MHC 的 width_connection (执行动态混合)
        attn_in, x_res, mhc_kwargs = self.mhc_attn.width_connection(x)
        
        # 临时恢复 [B, N, D] 以应用序列相关的 Attention 和 RoPE
        attn_in = attn_in.view(B, N, D)
        attn_in = modulate(self.norm1(attn_in), shift_msa, scale_msa)
        
        attn_out = self.attn(attn_in, rope=feat_rope)
        
        # 应用 Gate 并拍扁回 Total_Tokens
        attn_out = (gate_msa.unsqueeze(1) * attn_out).reshape(T, D)
        
        # 调用优化版 MHC 的 depth_connection (执行动态写回)
        x = self.mhc_attn.depth_connection(attn_out, x_res, **mhc_kwargs)
        
        # --- 2. MLP Branch ---
        mlp_in, x_res, mhc_kwargs = self.mhc_mlp.width_connection(x)
        
        # 临时恢复维度进行调制
        mlp_in = mlp_in.view(B, N, D)
        mlp_in = modulate(self.norm2(mlp_in), shift_mlp, scale_mlp)
        
        mlp_out = self.mlp(mlp_in)
        
        # 应用 Gate 并拍扁
        mlp_out = (gate_mlp.unsqueeze(1) * mlp_out).reshape(T, D)
        
        # 动态写回
        x = self.mhc_mlp.depth_connection(mlp_out, x_res, **mhc_kwargs)
        
        return x


class JiT(nn.Module):
    """
    Just image Transformer.
    """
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
        num_fracs=1
    ):
        super().__init__()
        self.num_streams = num_streams
        self.num_fracs = num_fracs
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        self.num_classes = num_classes

        # Time, Label, Patch Embedders
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)
        self.x_embedder = BottleneckPatchEmbed(input_size, patch_size, in_channels, bottleneck_dim, hidden_size)

        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        if self.in_context_len > 0:
            self.in_context_posemb = nn.Parameter(torch.zeros(1, self.in_context_len, hidden_size))
            torch.nn.init.normal_(self.in_context_posemb, std=.02)

        # RoPE
        half_head_dim = hidden_size // num_heads // 2
        hw_seq_len = input_size // patch_size
        self.feat_rope = VisionRotaryEmbeddingFast(dim=half_head_dim, pt_seq_len=hw_seq_len, num_cls_token=0)
        self.feat_rope_incontext = VisionRotaryEmbeddingFast(dim=half_head_dim, pt_seq_len=hw_seq_len, num_cls_token=self.in_context_len)

        # Transformer Blocks
        self.blocks = nn.ModuleList([
            JiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                     attn_drop=attn_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0,
                     proj_drop=proj_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0,
                     num_streams=num_streams,
                     layer_index=i,
                     num_fracs=num_fracs)
            for i in range(depth)
        ])

        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # 保持原有初始化逻辑...
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        # 其他 embedder 初始化...

    def unpatchify(self, x, p):
        c = self.out_channels
        h = w = int(x.shape[1] ** 0.5)
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y):
        # 1. 基础 Embedding
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y)
        c = t_emb + y_emb

        x = self.x_embedder(x)
        x += self.pos_embed 
        
        B, N, D = x.shape
        S = self.num_streams

        # 2. 核心维度变换：[B, N, D] -> [B, N, S, D] -> [Total_Tokens, S, D]
        # 使用 repeat 并调用 .contiguous() 确保内存连续，这对 Triton 至关重要
        x = x.unsqueeze(2).repeat(1, 1, S, 1).reshape(-1, S, D).contiguous()

        # 3. Block 循环
        for i, block in enumerate(self.blocks):
            if self.in_context_len > 0 and i == self.in_context_start:
                # 注入 In-context token 时，需临时恢复 B, N 结构
                x = x.view(B, -1, S, D)
                in_context_tokens = y_emb.unsqueeze(1).repeat(1, self.in_context_len, 1)
                in_context_tokens += self.in_context_posemb
                
                # 同步扩展流维度
                in_context_tokens = in_context_tokens.unsqueeze(2).repeat(1, 1, S, 1)
                
                x = torch.cat([in_context_tokens, x], dim=1)
                # 重新拍扁
                x = x.reshape(-1, S, D).contiguous()
            
            x = block(x, c, self.feat_rope if i < self.in_context_start else self.feat_rope_incontext)

        # 4. 恢复维度并收缩流
        # 先恢复到 [B, N_total, S, D]
        x = x.view(B, -1, S, D)
        # 移除 In-context tokens
        x = x[:, self.in_context_len:]
        
        # 收缩流 (Reduce): 按照原始 mHCv2 逻辑使用 Sum
        x = x.sum(dim=2) # [B, N, D]

        # 5. 预测层
        x = self.final_layer(x, c)
        output = self.unpatchify(x, self.patch_size)
        return output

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
'''
