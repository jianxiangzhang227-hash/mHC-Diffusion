#---------------------------------------------------------
# mHCv2 (with rank monitoring)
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
from torch.utils.checkpoint import checkpoint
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

    if iters <= 0:
        return log_alpha

    assert log_alpha.shape[-2] == log_alpha.shape[-1]

    dtype = log_alpha.dtype
    log_alpha = log_alpha.float()

    log_alpha = log_alpha - log_alpha.amax(dim = -2, keepdim = True).detach()

    alpha = log_alpha.exp()

    for _ in range(iters):
        alpha = l1norm(alpha, dim = -2)
        alpha = l1norm(alpha, dim = -1)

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
    # --- expand_fn使用StreamEmbed ---
    # 功能：不仅复制流，还给每一条流贴上一个独特的“标签”。
    # 原理：初始化一个 [S, D] 的可学习参数。输入 x [B, L, D] 先被复制成 [B, L, S, D]，
    #      然后加上这个参数。这样 1 号流和 2 号流在进入 Block 之前，数值上就不再完全相同了。
    if add_stream_embed:
        expand_fn = StreamEmbed(num_streams, dim, expand_to_streams = True)
    else:
        expand_fn = Reduce('... d -> ... s d', 'repeat', s = num_streams)
    # ---reduce_fn使用注意力  ---
    # 功能：不再是盲目地把所有流加起来，而是通过注意力机制决定谁更重要。
    # 原理：利用一个线性层对 S 条流计算注意力权重，
    #      然后根据权重进行加权平均，将 [B, L, S, D] 压缩回 [B, L, D]。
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
        residual_transform: Module | None = None,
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
        finetune_mode = False,
        fix_hres_identity = False,
        # === [新增] 混合方案参数 (Alpha & Beta) ===
        use_hybrid_alpha = True,

        hybrid_alpha_pre_weight = 0.01,      # [新增] 专门给 alpha_pre 的权重
        hybrid_alpha_residual_weight = 0.01, # [新增] 专门给 alpha_residual 的权重
        use_hybrid_beta = True,          # [新增] 是否使用 Beta 混合方案
        hybrid_beta_weight = 0.01,        # [新增] 局部 beta 的权重
        condition_dim = None,
    ):
        super().__init__()
        
        # =====================================================================
        # [快照缓冲区声明]
        # =====================================================================
        self.last_alpha_pre_static = None
        self.last_alpha_residual_static = None
        self.last_dynamic_alpha_adj = None
        self.last_alpha_pre = None
        self.last_alpha_residual = None
        if add_branch_out_to_residual:
            self.last_beta_post_static = None
            self.last_dynamic_beta_adj = None
            self.last_beta_post = None
        # =====================================================================
        
        self.branch = branch
        self.finetune_mode = finetune_mode
        self.fix_hres_identity = fix_hres_identity
        
        # === [混合方案配置] ===
        self.use_hybrid_alpha = use_hybrid_alpha
        self.use_hybrid_beta = use_hybrid_beta
        self.hybrid_beta_weight = hybrid_beta_weight
        self.condition_dim = condition_dim
        self.hybrid_alpha_pre_weight = hybrid_alpha_pre_weight           # [修正]
        self.hybrid_alpha_residual_weight = hybrid_alpha_residual_weight # [修正]
        assert num_fracs >= 1
        self.num_fracs = num_fracs
        self.has_fracs = num_fracs > 1
        self.split_fracs = Rearrange('b ... (f d) -> b ... f d', f = num_fracs)
        self.merge_fracs = Rearrange('b ... f d -> b ... (f d)')
        assert divisible_by(dim, num_fracs), f'feature dimension ({dim}) must be divisible by the `num_fracs` ({num_fracs})'
        dim //= num_fracs
        
        self.norm = RMSNorm(dim)
        assert num_residual_streams > 0, '`num_residual_streams` must be greater than 0'
        self.num_residual_streams = num_residual_streams
        init_residual_index = default(layer_index, randrange(num_residual_streams)) % num_residual_streams
        
        num_residual_streams_fracs = num_residual_streams * num_fracs
        num_input_views_fracs = num_input_views * num_fracs
        self.num_fracs = num_fracs
        self.num_input_views_fracs = num_input_views_fracs
        self.num_residual_streams_fracs = num_residual_streams_fracs
        
        assert num_input_views >= 1
        self.num_input_views = num_input_views
        
        self.has_dynamic_alpha_proposals = num_dynamic_alpha_proposals > 1
        self.num_dynamic_alpha_proposals = num_dynamic_alpha_proposals
        
        # width connection
        init_alpha0 = torch.zeros((num_residual_streams_fracs, num_input_views_fracs))
        init_alpha0[init_residual_index, :] = 1.
        self.static_alpha = nn.Parameter(cat((init_alpha0, torch.eye(num_residual_streams_fracs)), dim = 1))
        self.dynamic_alpha_fn = nn.Parameter(torch.zeros(num_dynamic_alpha_proposals, dim, num_residual_streams_fracs + num_input_views_fracs))
        
        # === [新增] 完全对称的 early_feats 映射参数 ===
        self.f_early_alpha_fn = nn.Parameter(torch.zeros(num_dynamic_alpha_proposals, dim, num_residual_streams_fracs + num_input_views_fracs))
        
        self.pre_branch_scale = nn.Parameter(torch.ones(1) * 1e-2)
        self.residual_scale = nn.Parameter(torch.ones(1) * 1e-2)
        
        # === [修改] 全局 Alpha 调制 MLP (作为乘法 Gate) ===
        if self.use_hybrid_alpha and exists(condition_dim):
            self.alpha_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(condition_dim, num_residual_streams_fracs * (num_input_views_fracs + num_residual_streams_fracs), bias=True)
            )
            nn.init.constant_(self.alpha_modulation[-1].weight, 0)
            nn.init.constant_(self.alpha_modulation[-1].bias, 0)
        else:
            self.alpha_modulation = None
        
        # depth connection related (beta)
        self.add_branch_out_to_residual = add_branch_out_to_residual
        if add_branch_out_to_residual:
            self.static_beta = nn.Parameter(torch.ones(num_residual_streams, num_fracs, 1))
            self.dynamic_beta_fn = nn.Parameter(torch.zeros(dim, num_fracs))
            
            # === [新增] 完全对称的 early_feats beta 映射参数 ===
            self.f_early_beta_fn = nn.Parameter(torch.zeros(dim, num_fracs))
            
            self.h_post_scale = nn.Parameter(torch.ones(()) * 1e-2)
            
            # === [修改] 全局 Beta 调制 MLP (作为乘法 Gate) ===
            if self.use_hybrid_beta and exists(condition_dim):
                self.beta_modulation = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(condition_dim, num_residual_streams * num_fracs * num_fracs, bias=True)
                )
                nn.init.constant_(self.beta_modulation[-1].weight, 0)
                nn.init.constant_(self.beta_modulation[-1].bias, 0)
            else:
                self.beta_modulation = None
        
        # =================================================================
        # === 微调模式初始化 ===
        # =================================================================
        if self.finetune_mode:
            with torch.no_grad():
                self.static_alpha.data[:, :num_input_views_fracs].fill_(6.0)
                self.static_alpha.data[:, num_input_views_fracs:].fill_(-6.0)
                S_total = num_residual_streams * num_fracs
                self.static_alpha.data[:, num_input_views_fracs:].view(S_total, S_total).diagonal().fill_(6.0)
                if add_branch_out_to_residual:
                    target_sigmoid = 1.0 / (2.0 * num_residual_streams)
                    init_beta_val = math.log(target_sigmoid / (1.0 - target_sigmoid))
                    self.static_beta.data.fill_(init_beta_val)
                self.pre_branch_scale.data.fill_(0.01)
                self.residual_scale.data.fill_(0.01)
                if add_branch_out_to_residual:
                    self.h_post_scale.data.fill_(0.01)
                self.static_alpha.data.add_(torch.randn_like(self.static_alpha.data) * 0.02)
                if add_branch_out_to_residual:
                    self.static_beta.data.add_(torch.randn_like(self.static_beta.data) * 0.02)
        
        # Hres constraint related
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
        
        self.dropout = nn.Dropout(dropout)
        self.residual_transform = default(residual_transform, nn.Identity())
        self.depth_residual_fn = depth_residual_fn
        self.forward_method_names = forward_method_names
        for forward_method_name in self.forward_method_names:
            assert not hasattr(self, forward_method_name)
            fn = getattr(self.branch, forward_method_name)
            setattr(self, forward_method_name, fn)

    def width_connection(
        self,
        residuals,
        condition = None,
        f_early = None,
    ):
        # === [截获最原始的输入残差流] ===
        if not self.training:
            with torch.no_grad():
                self.last_input_residuals = residuals.detach().clone()
        
        streams, fracs = self.num_residual_streams, self.num_fracs
        num_input_views_fracs = self.num_input_views_fracs
        num_residual_streams_fracs = self.num_residual_streams_fracs
        
        residuals = self.residual_transform(residuals)
        residuals = self.split_fracs(residuals)
        
        if not self.training:
            with torch.no_grad():
                self.last_full_residuals = residuals.detach().clone()
        
        normed = self.norm(residuals)
        dtype = residuals.dtype
        normed = normed.float()

        # ========================================
        # === [Alpha 混合方案] ===
        # ========================================
        
        # 1. 局部 Alpha (Dynamic)
        wc_weight = einsum(normed, self.dynamic_alpha_fn.float(), '... d, p d mix -> p ... mix')
        wc_weight = rearrange(wc_weight, '... s1 f2 mix -> ... (s1 f2) mix')
        pre_branch_scale = repeat(self.pre_branch_scale.float(), '1 -> s', s = self.num_fracs)
        residual_scale = repeat(self.residual_scale.float(), '1 -> s', s = self.num_fracs * streams)
        alpha_scale = cat((pre_branch_scale, residual_scale))
        alpha_scale = repeat(alpha_scale, 'n -> (v n)', v = self.num_input_views)
        dynamic_alpha = wc_weight * alpha_scale
        
        dynamic_alpha_pre = dynamic_alpha[..., :num_input_views_fracs]
        dynamic_alpha_res = dynamic_alpha[..., num_input_views_fracs:]
        
        static_alpha_pre = self.static_alpha.float()[..., :num_input_views_fracs]
        static_alpha_res = self.static_alpha.float()[..., num_input_views_fracs:]

        # 2. 浅层特征对称映射 (f_early_mapped)
        if exists(f_early):
            # 【关键修复】f_early 是 [B, L, D]（已对 streams 取均值），需扩展回 [B, L, S, D] 以匹配管线
            f_early_expanded = f_early.unsqueeze(-2).expand(-1, -1, streams, -1)
            f_early_normed = self.norm(self.split_fracs(self.residual_transform(f_early_expanded))).float()
            f_early_wc = einsum(f_early_normed, self.f_early_alpha_fn.float(), '... d, p d mix -> p ... mix')
            f_early_wc = rearrange(f_early_wc, '... s1 f2 mix -> ... (s1 f2) mix')
            f_early_mapped = f_early_wc * alpha_scale
            
            f_early_pre = f_early_mapped[..., :num_input_views_fracs]
            f_early_res = f_early_mapped[..., num_input_views_fracs:]
        else:
            f_early_pre = 0
            f_early_res = 0

        # 3. 全局 Alpha 门控 (Condition_Gate)
        if self.use_hybrid_alpha and exists(self.alpha_modulation) and exists(condition):
            global_alpha_raw = self.alpha_modulation(condition)
            global_alpha_raw = rearrange(global_alpha_raw, 'b (s t) -> b s t', s = num_residual_streams_fracs, t = num_input_views_fracs + num_residual_streams_fracs)
            global_alpha_raw = rearrange(global_alpha_raw, 'b s t -> 1 b 1 s t') 
            
            global_alpha_pre_raw = global_alpha_raw[..., :num_input_views_fracs]
            global_alpha_res_raw = global_alpha_raw[..., num_input_views_fracs:]
        else:
            global_alpha_pre_raw = None
            global_alpha_res_raw = None
        
        # 4. 完美对称融合：Alpha = Static + (Dynamic + f_early_mapped) * (1 + Condition_Gate * weight)
        if exists(global_alpha_pre_raw):
            alpha_pre = static_alpha_pre + (dynamic_alpha_pre + f_early_pre) * (1 + global_alpha_pre_raw * self.hybrid_alpha_pre_weight)
            alpha_residual = static_alpha_res + (dynamic_alpha_res + f_early_res) * (1 + global_alpha_res_raw * self.hybrid_alpha_residual_weight)
        else:
            alpha_pre = static_alpha_pre + (dynamic_alpha_pre + f_early_pre)
            alpha_residual = static_alpha_res + (dynamic_alpha_res + f_early_res)
        
        # 4. 约束
        alpha_pre = alpha_pre.sigmoid()
        
        if getattr(self, 'fix_hres_identity', False):
            eye_mat = torch.eye(num_residual_streams_fracs, device=alpha_residual.device, dtype=alpha_residual.dtype)
            alpha_residual = eye_mat.expand_as(alpha_residual)
        else:
            alpha_residual = self.residual_mix_constraint_fn(alpha_residual)
        
        # =====================================================================
        # === Alpha 快照保存 ===
        # =====================================================================
        with torch.no_grad():
            self.last_alpha_pre = alpha_pre.detach().clone()[0, 0, 0]
            self.last_alpha_residual = alpha_residual.detach().clone()[0, 0, 0]
            if not self.training:
                self.last_alpha_pre_static = torch.sigmoid(self.static_alpha[:, :num_input_views_fracs]).detach().clone()
                res_static_logits = self.static_alpha[:, num_input_views_fracs:].unsqueeze(0)
                self.last_alpha_residual_static = self.residual_mix_constraint_fn(res_static_logits).detach().clone()[0]
                self.last_dynamic_alpha_adj = dynamic_alpha.detach().clone()[0, 0, 0]
        
        alpha = cat((alpha_pre, alpha_residual), dim = -1)
        if self.has_dynamic_alpha_proposals:
            alpha = reduce(alpha, 'p ... -> ...', 'mean')
        else:
            alpha = rearrange(alpha, '1 ... -> ...')
        alpha = rearrange(alpha, '... (s f) t -> ... s f t', s = streams)
        
        # ========================================
        # === [Beta 混合方案 - 新增核心逻辑] ===
        # ========================================
        
        beta = None
        if self.add_branch_out_to_residual:
            # 1. 局部 Beta (Dynamic)
            dc_weight = normed @ self.dynamic_beta_fn.float()
            dynamic_beta = dc_weight * self.h_post_scale.float()
            
            # 1.5 浅层特征对称映射 Beta
            if exists(f_early):
                # 【关键修复】f_early 已在 Alpha 路径中扩展过 streams 维度，此处需重新扩展
                f_early_expanded = f_early.unsqueeze(-2).expand(-1, -1, streams, -1)
                f_early_normed_beta = self.norm(self.split_fracs(self.residual_transform(f_early_expanded))).float()
                f_early_dc_weight = f_early_normed_beta @ self.f_early_beta_fn.float()
                f_early_beta = f_early_dc_weight * self.h_post_scale.float()
            else:
                f_early_beta = 0
            
            # 2. 全局 Beta (Condition_Gate)
            if self.use_hybrid_beta and exists(self.beta_modulation) and exists(condition):
                global_beta_raw = self.beta_modulation(condition)
                global_beta_raw = rearrange(global_beta_raw, 'b (s f1 f2) -> b 1 s f1 f2', s = streams, f1 = fracs, f2 = fracs)
            else:
                global_beta_raw = None
            
            # 3. 融合：Beta = Static + (Dynamic + f_early_beta) * (1 + Condition_Gate * weight)
            if exists(global_beta_raw):
                beta = self.static_beta.float() + (dynamic_beta + f_early_beta) * (1 + global_beta_raw * self.hybrid_beta_weight)
            else:
                beta = self.static_beta.float() + (dynamic_beta + f_early_beta)
            
            # 4. 激活：sigmoid * 2 (保持原逻辑)
            beta = beta.sigmoid() * 2
            
            # =====================================================================
            # === Beta 快照保存 ===
            # =====================================================================
            with torch.no_grad():
                b_val = beta.detach().clone()[0, 0]
                self.last_beta_post = rearrange(b_val, 's f1 f2 -> (s f2) f1')
                if not self.training:
                    s_beta = (torch.sigmoid(self.static_beta) * 2).detach().clone()
                    self.last_beta_post_static = repeat(s_beta, 's f 1 -> (s f) f_out', f_out = fracs)
                    d_beta = dynamic_beta.detach().clone()[0, 0]
                    self.last_dynamic_beta_adj = rearrange(d_beta, 's f1 f2 -> (s f2) f1')
        
        # ========================================
        # === 混合计算 ===
        # ========================================
        mix_h = einsum(alpha, residuals.float(), '... s f tf, ... s f d -> ... tf d')
        mix_h = rearrange(mix_h, '... (t f) d -> ... t f d', f = fracs)
        if self.num_input_views == 1:
            branch_input, residuals = mix_h[..., 0, :, :], mix_h[..., 1:, :, :]
        else:
            branch_input, residuals = mix_h[..., :self.num_input_views, :, :], mix_h[..., self.num_input_views:, :, :]
            branch_input = rearrange(branch_input, 'b ... v f d -> v b ... f d')
        branch_input = self.merge_fracs(branch_input)
        residuals = rearrange(residuals, 'b ... s f d -> b ... s (f d)')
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
        branch_output = self.split_fracs(branch_output)
        dtype = residuals.dtype
        output = einsum(branch_output.float(), beta.float(), 'b ... f1 d, b ... s f1 f2 -> b ... s f2 d')
        output = self.merge_fracs(output)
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
        condition = None,
        **branch_kwargs
    ):
        branch_input, residuals, residual_kwargs = self.width_connection(residuals, condition = condition)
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
                 num_streams=4, layer_index=0, finetune_mode=False, fix_hres_identity=False,num_fracs=1, use_hybrid_alpha=True, 
                 use_hybrid_beta=True):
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
            layer_index=layer_index * 2, 
            dropout=proj_drop,
            finetune_mode=finetune_mode, # <--- 传入
            fix_hres_identity=fix_hres_identity, # <--- 传入
            num_fracs=num_fracs, 
            use_hybrid_alpha=True, 
            use_hybrid_beta=True,
            condition_dim=hidden_size, # <--- 传给 mHC
        )
        self.mhc_mlp = ManifoldConstrainedHyperConnections(
            num_residual_streams=num_streams,
            dim=hidden_size,
            layer_index=layer_index * 2 + 1,
            dropout=proj_drop,
            finetune_mode=finetune_mode, # <--- 传入
            fix_hres_identity=fix_hres_identity, # <--- 传入
            num_fracs=num_fracs, 
            use_hybrid_alpha=True, 
            use_hybrid_beta=True,
            condition_dim=hidden_size,# <--- 传给 mHC
        )

    @torch.compile
    def forward(self, x, c, feat_rope=None, f_early=None):

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        # c 是时间嵌入 t_emb和类别嵌入 y_emb的相加结果。
        # --- Attention Block ---
        # 【极其关键的修复】：原代码缺失 condition=c，导致条件门控在 mHC 内从未生效！
        attn_in, x_res, kwargs_attn = self.mhc_attn.width_connection(x, condition=c, f_early=f_early)
        
        # Standard Block Logic on aggregated stream
        attn_in = modulate(self.norm1(attn_in), shift_msa, scale_msa)
        attn_out = self.attn(attn_in, rope=feat_rope)
        attn_out = gate_msa.unsqueeze(1) * attn_out # Apply gate
        
        # mHC Depth Connection: 将结果写回多流
        x = self.mhc_attn.depth_connection(attn_out, x_res, **kwargs_attn)
        
        # --- MLP Block ---
        # mHC Width Connection
        mlp_in, x_res, kwargs_mlp = self.mhc_mlp.width_connection(x, condition=c, f_early=f_early)
        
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
        num_streams=4, # 默认流数
        finetune_mode=False,
        fix_hres_identity=False, # <--- 新增
        num_fracs=1,  # <--- 新增
        use_long_res=False,  # <--- 新增: 是否启用长程残差连接
        use_hybrid_alpha=True,
        use_hybrid_beta=True,
    ):
        super().__init__()
        self.num_streams = num_streams # 保存流数
        self.num_fracs = num_fracs # <--- 存储
        self.depth = depth
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        self.num_classes = num_classes
        self.finetune_mode = finetune_mode
        self.use_checkpoint = False # <--- 添加这一行，默认关闭
        self.fix_hres_identity = fix_hres_identity # <--- 新增
        self.use_long_res = use_long_res
        # time and class embed
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)
        self.use_hybrid_alpha = use_hybrid_alpha
        self.use_hybrid_beta = use_hybrid_beta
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
                     finetune_mode=self.finetune_mode,
                     fix_hres_identity=self.fix_hres_identity, # <--- 传给 Block
                     num_streams=num_streams,
                     num_fracs=num_fracs, # <--- 传给 Block
                     use_hybrid_alpha=self.use_hybrid_alpha,
                     use_hybrid_beta=self.use_hybrid_beta,
                     layer_index=i)
            for i in range(depth)
        ])

        # Long Residual Connections (optional)
        # 现已升级为 mHC 内部路由注入，无需在此单独实例化长程残差网络
        n_lrc = depth // 2

        # linear predict
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        self.initialize_weights()
        if self.finetune_mode:
            class FinetuneExpand(nn.Module):
                def __init__(self, n_streams):
                    super().__init__()
                    self.n_streams = n_streams
                    
                def forward(self, x):
                    # x: [B, L, D]
                    # 1. 在倒数第二维插入 S 维度 (Repeat)
                    # out: [B, L, S, D]
                    # 注意：einops 'repeat' 写法: repeat(x, '... d -> ... s d', s=self.n_streams)
                    # 或者原生写法：
                    out = x.unsqueeze(-2).repeat(*([1]*(x.ndim-1)), self.n_streams, 1)
                    
                    # 2. 数值缩放 (Signal Scaling)
                    # 既然 reduce_fn 是 sum，这里除以 n，总和依然是 x，实现恒等映射
                    return out / self.n_streams
                    
            self.expand_fn = FinetuneExpand(num_streams)
            
            # 严格使用 sum，在 S 维度 (倒数第二维) 求和
            # 输入 [B, L, S, D] -> 输出 [B, L, D]
            self.reduce_fn = Reduce('... s d -> ... d', 'sum')
        else:
            # 全量训练模式，保持原逻辑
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
            
            # Re-zero mHC condition modulations which get overwritten by _basic_init
            if hasattr(block, 'mhc_attn') and block.mhc_attn.alpha_modulation is not None:
                nn.init.constant_(block.mhc_attn.alpha_modulation[-1].weight, 0)
                nn.init.constant_(block.mhc_attn.alpha_modulation[-1].bias, 0)
            if hasattr(block, 'mhc_attn') and block.mhc_attn.beta_modulation is not None:
                nn.init.constant_(block.mhc_attn.beta_modulation[-1].weight, 0)
                nn.init.constant_(block.mhc_attn.beta_modulation[-1].bias, 0)
                
            if hasattr(block, 'mhc_mlp') and block.mhc_mlp.alpha_modulation is not None:
                nn.init.constant_(block.mhc_mlp.alpha_modulation[-1].weight, 0)
                nn.init.constant_(block.mhc_mlp.alpha_modulation[-1].bias, 0)
            if hasattr(block, 'mhc_mlp') and block.mhc_mlp.beta_modulation is not None:
                nn.init.constant_(block.mhc_mlp.beta_modulation[-1].weight, 0)
                nn.init.constant_(block.mhc_mlp.beta_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

        # Fix LRC zero-initialization which gets overwritten by _basic_init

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

        # === *要点* 扩展流 ===
        '''
        在finetune模式下，
        expand_fn 的设计非常简单：
        它只是将输入 x 重复 self.num_streams 次，并且除以 self.num_streams 来保持数值稳定。
        这里除以 self.num_streams 是因为 reduce_fn 是一个求和操作，如果不除以流数，求和后的值会放大 self.num_streams 倍，导致数值不稳定。
        reduce_fn 则是一个简单的求和操作，将多个流的表示聚合回一个表示，保持与原始 JiT 输出相同的形状。
        这里mhcv2的get_expand_reduce_stream_functions在这里和我的实现有所不同
        我的做法class FinetuneExpand(nn.Module):
        mhcv2的做法def get_expand_reduce_stream_functions(
        这里我选择sum而不是mean的原因是：1：更符合 mHC 能量守恒理论 2：Sum 操作在反向传播时，梯度是 1，Mean 操作在反向传播时，梯度是1/n
        '''
        x = self.expand_fn(x) 

        # --- [新增] LRC 参数准备 ---
        n_lrc = len(self.blocks) // 2
        early_feats = []

        for i, block in enumerate(self.blocks):
            # 1. In-context 拼接逻辑 (保持不变，在计算 Block 之前处理)
            # === *要点* In-context拼接 序列中间插入上下文信息===
            if self.in_context_len > 0 and i == self.in_context_start:
                in_context_tokens = y_emb.unsqueeze(1).repeat(1, self.in_context_len, 1)
                in_context_tokens += self.in_context_posemb
                
                # === 配合多流：扩展 In-context tokens ===
                in_context_tokens = self.expand_fn(in_context_tokens)
                x = torch.cat([in_context_tokens, x], dim=1)
            
            # --- [新增] LRC 特征注入 (针对后半段层) ---
            f_early = None
            if self.use_long_res and i >= n_lrc:
                j = len(self.blocks) - 1 - i
                if 0 <= j < len(early_feats):
                    # 获取浅层特征
                    f_early_full = early_feats[j]
                    
                    # 针对 In-context tokens 造成的前后层序列长度不一致问题进行补齐
                    if f_early_full.shape[1] != x.shape[1]:
                        assert f_early_full.shape[1] == x.shape[1] - self.in_context_len
                        # 如果浅层特征没有 in_context tokens，则在前面补 0
                        # 补 0 的部分经过 RMSNorm 依然是 0，对路由门控的影响完美为 0
                        zeros = torch.zeros(f_early_full.shape[0], self.in_context_len, f_early_full.shape[2], device=f_early_full.device, dtype=f_early_full.dtype)
                        f_early = torch.cat([zeros, f_early_full], dim=1)
                    else:
                        f_early = f_early_full

            # 2. 确定当前层使用的旋转位置编码 (RoPE)
            current_rope = self.feat_rope if i < self.in_context_start else self.feat_rope_incontext

            # 3. 使用激活重算运行 Block
            if self.use_checkpoint and self.training:
                x = checkpoint(
                    block, 
                    x, 
                    c, 
                    current_rope,
                    f_early,
                    use_reentrant=False # 必须设为 False 以支持非 Tensor 输入(rope)和编译优化
                )
            else:
                # 正常模式 (或评测模式)
                x = block(x, c, current_rope, f_early)

            # --- [新增] LRC 特征收集 (针对前半段层) ---
            if self.use_long_res and i < n_lrc:
                early_feats.append(x.mean(dim=-2))

        # 4. 循环结束后，切片还原 (移除 In-context tokens)
        if self.in_context_len > 0:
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