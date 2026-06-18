import torch
import torch.nn as nn
# from model_jit_finetune import JiT_models
# from model_jit_ft_condition_t import JiT_models
from model import JiT_models
import copy

class Denoiser(nn.Module):
    def __init__(
        self,
        args
    ):
        super().__init__()
        self.net = JiT_models[args.model](
            input_size=args.img_size,
            in_channels=3,
            num_classes=args.class_num,
            attn_drop=args.attn_dropout,
            proj_drop=args.proj_dropout,
            finetune_mode=getattr(args, 'finetune', False), # <--- 获取外部传入的标志
            num_streams=getattr(args, 'num_streams', 4), # <--- 添加这行，把参数传给 JiT
            fix_hres_identity=getattr(args, 'fix_hres_identity', False) ,# <--- 新增这行
            num_fracs=getattr(args, 'num_fracs', 1),  # <--- 必须新增这一行
            use_long_res=getattr(args, 'use_long_res', False),
        )
        self.img_size = args.img_size
        self.num_classes = args.class_num

        self.label_drop_prob = args.label_drop_prob
        self.P_mean = args.P_mean
        self.P_std = args.P_std
        self.t_eps = args.t_eps
        self.noise_scale = args.noise_scale

        # ema
        self.ema_decay1 = args.ema_decay1
        self.ema_decay2 = args.ema_decay2
        self.ema_params1 = None
        self.ema_params2 = None

        # generation hyper params
        self.method = args.sampling_method
        self.steps = args.num_sampling_steps
        self.cfg_scale = args.cfg
        self.cfg_interval = (args.interval_min, args.interval_max)

    def drop_labels(self, labels):
        drop = torch.rand(labels.shape[0], device=labels.device) < self.label_drop_prob
        out = torch.where(drop, torch.full_like(labels, self.num_classes), labels)
        return out

    def sample_t(self, n: int, device=None):
        z = torch.randn(n, device=device) * self.P_std + self.P_mean
        return torch.sigmoid(z)

    def forward(self, x, labels):
        labels_dropped = self.drop_labels(labels) if self.training else labels

        t = self.sample_t(x.size(0), device=x.device).view(-1, *([1] * (x.ndim - 1)))
        e = torch.randn_like(x) * self.noise_scale

        z = t * x + (1 - t) * e
        v = (x - z) / (1 - t).clamp_min(self.t_eps)

        x_pred = self.net(z, t.flatten(), labels_dropped)
        v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)

        # l2 loss
        loss = (v - v_pred) ** 2
        loss = loss.mean(dim=(1, 2, 3)).mean()

        return loss

    @torch.no_grad()
    def generate(self, labels):
        device = labels.device
        bsz = labels.size(0)
        z = self.noise_scale * torch.randn(bsz, 3, self.img_size, self.img_size, device=device)
        timesteps = torch.linspace(0.0, 1.0, self.steps+1, device=device).view(-1, *([1] * z.ndim)).expand(-1, bsz, -1, -1, -1)

        if self.method == "euler":
            stepper = self._euler_step
        elif self.method == "heun":
            stepper = self._heun_step
        else:
            raise NotImplementedError
        # ---- 新增：初始化快照存储 ----
        self.mhc_snapshot_first = None
        self.mhc_snapshot_middle = None
        self.mhc_snapshot_last = None
        mid_step = (self.steps - 1) // 2  # 中间步索引
        # ode
        for i in range(self.steps - 1):
            t = timesteps[i]
            t_next = timesteps[i + 1]
            z = stepper(z, t, t_next, labels)
            # ---- 新增：在第1步、中间步后保存快照 ----
            if i == 0:
                self.mhc_snapshot_first = self._get_complete_step_snapshot()
            if i == mid_step:
                self.mhc_snapshot_middle = self._get_complete_step_snapshot()
        # last step euler
        z = self._euler_step(z, timesteps[-2], timesteps[-1], labels)
        self.mhc_snapshot_last = self._get_complete_step_snapshot()
        return z

    @torch.no_grad()
    def _forward_sample(self, z, t, labels):
        # conditional
        x_cond = self.net(z, t.flatten(), labels)
        v_cond = (x_cond - z) / (1.0 - t).clamp_min(self.t_eps)

        # unconditional
        x_uncond = self.net(z, t.flatten(), torch.full_like(labels, self.num_classes))
        v_uncond = (x_uncond - z) / (1.0 - t).clamp_min(self.t_eps)

        # cfg interval
        low, high = self.cfg_interval
        interval_mask = (t < high) & ((low == 0) | (t > low))
        cfg_scale_interval = torch.where(interval_mask, self.cfg_scale, 1.0)

        return v_uncond + cfg_scale_interval * (v_cond - v_uncond)

    @torch.no_grad()
    def _euler_step(self, z, t, t_next, labels):
        v_pred = self._forward_sample(z, t, labels)
        z_next = z + (t_next - t) * v_pred
        return z_next

    @torch.no_grad()
    def _heun_step(self, z, t, t_next, labels):
        v_pred_t = self._forward_sample(z, t, labels)

        z_next_euler = z + (t_next - t) * v_pred_t
        v_pred_t_next = self._forward_sample(z_next_euler, t_next, labels)

        v_pred = 0.5 * (v_pred_t + v_pred_t_next)
        z_next = z + (t_next - t) * v_pred
        return z_next

    @torch.no_grad()
    def update_ema(self):
        source_params = list(self.parameters())
        
        # 优化：只对 requires_grad=True 的参数（即 mHC 参数）执行 EMA 计算
        # 因为冻结的基础模型权重永远不更新，执行 EMA 是无意义的算力浪费
        for targ, src in zip(self.ema_params1, source_params):
            if src.requires_grad:
                targ.detach().mul_(self.ema_decay1).add_(src, alpha=1 - self.ema_decay1)
                
        for targ, src in zip(self.ema_params2, source_params):
            if src.requires_grad:
                targ.detach().mul_(self.ema_decay2).add_(src, alpha=1 - self.ema_decay2)

    def _get_complete_step_snapshot(self):
        """抓取该步数的所有关键信息（控制参数+特征数据）"""
        snapshot = {}
        for i, block in enumerate(self.net.blocks):
            for name, mhc in [("mhc_attn", block.mhc_attn), ("mhc_mlp", block.mhc_mlp)]:
                # 必须包含这些属性
                attrs = [
                    "last_alpha_pre_static", "last_dynamic_alpha_adj", "last_alpha_pre",
                    "last_alpha_residual_static", "last_alpha_residual", 
                    "last_beta_post_static", "last_dynamic_beta_adj", "last_beta_post",
                    "last_full_residuals", "last_input_residuals" # <--- 必须有这两个
                ]
                for attr in attrs:
                    val = getattr(mhc, attr, None)
                    if val is not None:
                        snapshot[(i, name, attr)] = val.detach().clone()
        return snapshot

    def _restore_mhc_matrices(self, snapshot):
        """把快照写回 mHC 的 last_* 属性，供 log 函数读取"""
        for (i, mhc_name, attr), val in snapshot.items():
            mhc = getattr(self.net.blocks[i], mhc_name)
            setattr(mhc, attr, val)