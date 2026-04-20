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
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# 这个是只进行全局旋转，也就是condition决定旋转角度
class DyConnection(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
        # --- 1. 动态旋转映射网络 (基于全局条件 c) ---
        # 这里的输入不再是 x，而是条件 c (形状: [B, dim])
        self.norm_c = nn.LayerNorm(dim, elementwise_affine=False)
        
        # 生成 Pre-Rotation 角度 (进入计算层前)
        self.dynamic_alpha_fn = nn.Parameter(torch.zeros(dim, dim // 2))
        self.pre_branch_scale = nn.Parameter(torch.ones(1) * 1e-4)

        # 生成 Post-Rotation 角度 (写回残差流前)
        self.dynamic_beta_fn = nn.Parameter(torch.zeros(dim, dim // 2))
        self.h_post_scale = nn.Parameter(torch.ones(1) * 1e-4)

    def _apply_global_rotation(self, x, theta):
        """
        内部旋转实现：将 D 维向量看作 D/2 个复数平面进行旋转
        x: [B, L, D]
        theta: [B, 1, D//2]  <-- 核心：所有 Token 共享这一个角度
        """
        B, L, D = x.shape
        x_grouped = x.view(B, L, D // 2, 2)
        
        cos = theta.cos().unsqueeze(-1) # [B, 1, D//2, 1]
        sin = theta.sin().unsqueeze(-1) # [B, 1, D//2, 1]
        
        x1 = x_grouped[..., 0]
        x2 = x_grouped[..., 1]
        
        # 复数乘法旋转
        x_rot = torch.stack([
            x1 * cos.squeeze(-1) - x2 * sin.squeeze(-1),
            x1 * sin.squeeze(-1) + x2 * cos.squeeze(-1)
        ], dim=-1)
        
        return x_rot.view(B, L, D)

    def forward(self, x, c):
        """
        x: [B, L, D] (特征)
        c: [B, D]    (时间步+类别条件)
        """
        # 1. 根据当前的时间步 c，计算全局统一的 Pre 旋转角度
        normed_c = self.norm_c(c)
        # [B, D] @ [D, D//2] -> [B, D//2] -> unsqueeze(1) -> [B, 1, D//2]
        theta_pre = ((normed_c @ self.dynamic_alpha_fn) * self.pre_branch_scale).unsqueeze(1)
        
        # 对输入的所有 Token 进行统一旋转
        x_rot_pre = self._apply_global_rotation(x, theta_pre)
        branch_input = x_rot_pre

        def add_residual_fn(branch_out, gate):
            # 2. 根据当前的时间步 c，计算全局统一的 Post 旋转角度
            theta_post = ((normed_c @ self.dynamic_beta_fn) * self.h_post_scale).unsqueeze(1)
            
            # 对分支的输出结果进行统一旋转
            y_rot_post = self._apply_global_rotation(branch_out, theta_post)
            
            # 3. 执行残差组合 (保持 JiT 原始门控缩放)
            return x_rot_pre + gate.unsqueeze(1) * y_rot_post

        return branch_input, add_residual_fn

'''
这个旋转是局部旋转，旋转角度有输入x决定
class DyConnection(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        # 瓶颈维度，通常设为 dim//8 或 dim//16
        # 既能增强非线性，又能大幅减少参数量（虽然微调不在乎参数量，但利于泛化）
        self.bottleneck_dim = dim // 8 

        # --- Pre-Rotation 增强映射 ---
        self.dynamic_alpha_fn_1 = nn.Parameter(torch.zeros(dim, self.bottleneck_dim))
        self.dynamic_alpha_fn_2 = nn.Parameter(torch.zeros(self.bottleneck_dim, dim // 2))
        self.pre_branch_scale = nn.Parameter(torch.ones(1) * 1e-4)

        # --- Post-Rotation 增强映射 ---
        self.dynamic_beta_fn_1 = nn.Parameter(torch.zeros(dim, self.bottleneck_dim))
        self.dynamic_beta_fn_2 = nn.Parameter(torch.zeros(self.bottleneck_dim, dim // 2))
        self.h_post_scale = nn.Parameter(torch.ones(1) * 1e-4)

        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.act = nn.SiLU()

    def _get_theta(self, x, fn1, fn2, scale):
        # 映射路径：LN -> Linear -> SiLU -> Linear -> Scale
        h = self.norm(x)
        h = h @ fn1
        h = self.act(h)
        h = h @ fn2
        return h * scale

    def _apply_grouped_rotation(self, x, theta):
        B, L, D = x.shape
        x_grouped = x.view(B, L, D // 2, 2)
        cos = theta.cos().unsqueeze(-1)
        sin = theta.sin().unsqueeze(-1)
        x1, x2 = x_grouped[..., 0], x_grouped[..., 1]
        
        x_rot = torch.stack([
            x1 * cos.squeeze(-1) - x2 * sin.squeeze(-1),
            x1 * sin.squeeze(-1) + x2 * cos.squeeze(-1)
        ], dim=-1)
        return x_rot.view(B, L, D)

    def forward(self, x):
        # 1. 计算 Pre 角度 (非线性)
        theta_pre = self._get_theta(x, self.dynamic_alpha_fn_1, self.dynamic_alpha_fn_2, self.pre_branch_scale)
        x_rot_pre = self._apply_grouped_rotation(x, theta_pre)
        
        branch_input = x_rot_pre

        def add_residual_fn(branch_out, gate):
            # 2. 计算 Post 角度 (非线性)
            theta_post = self._get_theta(branch_out, self.dynamic_beta_fn_1, self.dynamic_beta_fn_2, self.h_post_scale)
            y_rot_post = self._apply_grouped_rotation(branch_out, theta_post)
            
            # 3. 最终组合
            return x_rot_pre + gate.unsqueeze(1) * y_rot_post

        return branch_input, add_residual_fn
'''
'''
# 这个是全局旋转+局部缩放
class DyConnection(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
        # ==========================================
        # 1. 旋转部分 (基于全局条件 c) -> 优化器: Muon
        # ==========================================
        # 命名 dynamic_alpha_fn / dynamic_beta_fn 适配 main 脚本
        self.dynamic_alpha_fn = nn.Parameter(torch.zeros(dim, dim // 2)) # Pre-Rotation 矩阵
        self.dynamic_beta_fn = nn.Parameter(torch.zeros(dim, dim // 2))  # Post-Rotation 矩阵
        
        # 旋转缩放因子 (AdamW)
        self.pre_branch_scale = nn.Parameter(torch.ones(1) * 1e-4)
        self.h_post_scale = nn.Parameter(torch.ones(1) * 1e-4)

        # ==========================================
        # 2. 缩放部分 (基于局部输入 x) -> 优化器: Muon
        # ==========================================
        # 新增两个映射矩阵，main 脚本通过 is_matrix (ndim=2) 会自动将其送入 Muon
        self.scaling_alpha_fn = nn.Parameter(torch.zeros(dim, 1)) # Pre-Scaling 映射
        self.scaling_beta_fn = nn.Parameter(torch.zeros(dim, 1))  # Post-Scaling 映射
        
        # 缩放因子专用的微调比例 (AdamW)
        self.pre_scale_factor = nn.Parameter(torch.ones(1) * 1e-2)
        self.post_scale_factor = nn.Parameter(torch.ones(1) * 1e-2)

        # ==========================================
        # 3. 辅助组件
        # ==========================================
        self.norm_x = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_c = nn.LayerNorm(dim, elementwise_affine=False)
        
        # 静态偏置 (Buffer): 确保初始状态 scaling=1.0
        self.register_buffer('static_scale_pre', torch.full((1,), 5.0)) # Sigmoid(5) ≈ 1
        self.register_buffer('static_scale_post', torch.full((1,), 0.0)) # Sigmoid(0)*2 = 1

    def _apply_rotation(self, x, theta):
        """通用 2D 分组旋转"""
        B, L, D = x.shape
        x_grouped = x.view(B, L, D // 2, 2)
        cos = theta.cos().unsqueeze(-1)
        sin = theta.sin().unsqueeze(-1)
        x1, x2 = x_grouped[..., 0], x_grouped[..., 1]
        x_rot = torch.stack([
            x1 * cos.squeeze(-1) - x2 * sin.squeeze(-1),
            x1 * sin.squeeze(-1) + x2 * cos.squeeze(-1)
        ], dim=-1)
        return x_rot.view(B, L, D)

    def forward(self, x, c):
        # --- A. 准备旋转 (全局) ---
        normed_c = self.norm_c(c)
        theta_pre = ((normed_c @ self.dynamic_alpha_fn) * self.pre_branch_scale).unsqueeze(1)
        
        # --- B. 准备缩放 (局部) ---
        normed_x = self.norm_x(x)
        # s_pre 形状: [B, L, 1]
        s_pre = torch.sigmoid((normed_x @ self.scaling_alpha_fn) * self.pre_scale_factor + self.static_scale_pre)
        
        # 1. 执行 Pre-Rotation + Pre-Scaling
        # 先转基底，再调强度
        x_rotated_pre = self._apply_rotation(x, theta_pre)
        branch_input = x_rotated_pre * s_pre

        def add_residual_fn(branch_out, gate):
            # --- C. 准备 Post 旋转与缩放 ---
            # 这里的 scaling 依赖于分支输出
            normed_out = self.norm_x(branch_out)
            
            theta_post = ((normed_c @ self.dynamic_beta_fn) * self.h_post_scale).unsqueeze(1)
            s_post = torch.sigmoid((normed_out @ self.scaling_beta_fn) * self.post_scale_factor + self.static_scale_post) * 2
            
            # 2. 执行 Post-Rotation + Post-Scaling
            y_rot_post = self._apply_rotation(branch_out, theta_post)
            
            # 3. 组合最终残差
            # 结果 = Pre 旋转后的输入 + (JiT 门控 * 动态缩放 * Post 旋转后的增量)
            return x_rotated_pre + gate.unsqueeze(1) * s_post * y_rot_post

        return branch_input, add_residual_fn
'''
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
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0):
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
        self.last_activations = None # [新增] 用于存储该层输出的特征
        self.dy_attn = DyConnection(hidden_size)
        self.dy_mlp = DyConnection(hidden_size)

    @torch.compile
    def forward(self, x,  c, feat_rope=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        # ==========================================
        # --- Attention 阶段 (全局一致旋转) ---
        # ==========================================
        # 1. 传入 x 和 c，进行全局旋转
        attn_in, add_res_attn = self.dy_attn(x, c)
        # 2. 在旋转后的空间进行 Attention 
        y_attn = self.attn(modulate(self.norm1(attn_in), shift_msa, scale_msa), rope=feat_rope)
        # 3. 输出再次全局旋转，并带上原始 gate 加回残差
        x = add_res_attn(y_attn, gate_msa)
        
        # ==========================================
        # --- MLP 阶段 (全局一致旋转) ---
        # ==========================================
        mlp_in, add_res_mlp = self.dy_mlp(x, c)
        y_mlp = self.mlp(modulate(self.norm2(mlp_in), shift_mlp, scale_mlp))
        x = add_res_mlp(y_mlp, gate_mlp)
        if not self.training:
            # 这里的 x 形状是 [B, L, D]
            self.last_activations = x.detach().clone()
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
        in_context_start=8
    ):
        super().__init__()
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
                     proj_drop=proj_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0)
            for i in range(depth)
        ])

        # linear predict
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        self.initialize_weights()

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
        x += self.pos_embed

        for i, block in enumerate(self.blocks):
            # in-context
            if self.in_context_len > 0 and i == self.in_context_start:
                in_context_tokens = y_emb.unsqueeze(1).repeat(1, self.in_context_len, 1)
                in_context_tokens += self.in_context_posemb
                x = torch.cat([in_context_tokens, x], dim=1)
            x = block(x, c, self.feat_rope if i < self.in_context_start else self.feat_rope_incontext)

        x = x[:, self.in_context_len:]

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