import math
import sys
import os
import shutil

import torch
import numpy as np
import cv2

import util.misc as misc
import util.lr_sched as lr_sched
import torch_fidelity
import copy

# 添加wandb支持
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
import torch
import numpy as np
import io
from PIL import Image, ImageDraw
import numpy as np
import matplotlib
matplotlib.use('Agg') # 关键：在服务器上 без-GUI 环境下运行
import matplotlib.pyplot as plt
import seaborn as sns

def hsic_linear_gpu(x, y):
    """在当前设备(GPU)计算线性 HSIC"""
    # 1. 样本中心化
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    # 2. 计算 ||X^T * Y||_F^2
    # 这是一个 D x D 的小矩阵计算 (e.g., 1280x1280), 非常快
    return torch.linalg.norm(x.t() @ y, ord='fro').pow(2)

def cka_linear_gpu(x, y):
    """全 GPU 逻辑的 CKA 计算"""
    # 确保是 float32 保证精度
    x, y = x.to(torch.float32), y.to(torch.float32)
    h_xy = hsic_linear_gpu(x, y)
    h_xx = hsic_linear_gpu(x, x)
    h_yy = hsic_linear_gpu(y, y)
    return h_xy / (torch.sqrt(h_xx) * torch.sqrt(h_yy) + 1e-8)

def log_cka_deep_analysis(model, epoch, args, step_tag="last"):
    if wandb.run is None: return
    
    # 获取动态前缀
    mode_suffix = "_static" if getattr(args, 'train_static_only', False) else ("_dynamic" if getattr(args, 'train_dynamic_only', False) else "")
    folder_prefix = f"CKA_Analysis{mode_suffix}"
    
    print(f">>> [WANDB] Starting Fully GPU-Accelerated CKA Analysis for {step_tag} step...")
    
    try:
        m = model.module if hasattr(model, 'module') else model
        blocks = m.net.blocks
        num_layers = len(blocks)
        base_seq_len = (m.net.input_size // m.net.patch_size) ** 2
        
        # 探测基础架构信息
        sample_mhc = blocks[0].mhc_attn
        n_streams = sample_mhc.num_residual_streams
        n_fracs = getattr(sample_mhc, 'num_fracs', 1)
        micro_count = n_streams * n_fracs

        # 存储特征：这些张量将保留在 GPU 上
        macro_features = [] # 预期形状: [S, N, D]
        micro_features = [] # 预期形状: [SF, N, Sub_D]
        
        for b_idx in range(num_layers):
            mhc_layer = blocks[b_idx].mhc_attn
            # 关键：保留在 GPU，仅转换精度为 float32 保证 CKA 稳定性
            f_raw = mhc_layer.last_full_residuals.to(torch.float32) 
            
            # Debug 确定的形状: [B, L, S, F, Sub_D]
            b_size, l_size, s_size, f_size, sub_d = f_raw.shape
            
            # --- 视角 A：宏观流 (Macro) ---
            # 合并 F 和 Sub_D 维度 -> [B, L, S, D]
            f_macro_4d = f_raw.reshape(b_size, l_size, s_size, f_size * sub_d)
            
            # 序列截断 (处理 In-context)
            if l_size > base_seq_len:
                f_macro_4d = f_macro_4d[:, -base_seq_len:, :, :]
                f_micro_raw = f_raw[:, -base_seq_len:, :, :, :]
                current_l = base_seq_len
            else:
                f_micro_raw = f_raw
                current_l = l_size
            
            n_samples = b_size * current_l

            # 整理为 [S, (B*L), D] 并保存在列表（仍在 GPU）
            macro_features.append(f_macro_4d.permute(2, 0, 1, 3).reshape(s_size, n_samples, -1))
            
            # --- 视角 B：微观分块 (Micro) ---
            # [B, L, S, F, Sub_D] -> [S, F, B, L, Sub_D] -> [S*F, (B*L), Sub_D]
            f_micro = f_micro_raw.permute(2, 3, 0, 1, 4).reshape(s_size * f_size, n_samples, sub_d)
            micro_features.append(f_micro)

        # 获取当前运行的 GPU 设备
        device = macro_features[0].device

        # =====================================================================
        # 1. 核心计算：层间 CKA (基于 Macro 特征) - 全 GPU 执行
        # =====================================================================
        cka_merged_gpu = torch.zeros((num_layers, num_layers), device=device)
        cka_concat_gpu = torch.zeros((num_layers, num_layers), device=device)

        with torch.no_grad():
            for i in range(num_layers):
                for j in range(i, num_layers):
                    # 融合视角: 所有的流取平均
                    fi_m, fj_m = macro_features[i].mean(dim=0), macro_features[j].mean(dim=0)
                    sim_m = cka_linear_gpu(fi_m, fj_m)
                    cka_merged_gpu[i, j] = cka_merged_gpu[j, i] = sim_m

                    # 拓宽视角: 所有的流横向拼接
                    # [S, N, D] -> [N, S*D]
                    fi_c = macro_features[i].permute(1, 0, 2).reshape(n_samples, -1)
                    fj_c = macro_features[j].permute(1, 0, 2).reshape(n_samples, -1)
                    sim_c = cka_linear_gpu(fi_c, fj_c)
                    cka_concat_gpu[i, j] = cka_concat_gpu[j, i] = sim_c

        # =====================================================================
        # 2. 核心计算：解耦 CKA - 全 GPU 执行
        # =====================================================================
        macro_intra_mats = []
        micro_intra_mats = []
        
        with torch.no_grad():
            # 宏观流解耦 (S x S)
            if n_streams > 1:
                for i in range(num_layers):
                    s_sim_gpu = torch.zeros((n_streams, n_streams), device=device)
                    for s1 in range(n_streams):
                        for s2 in range(s1, n_streams):
                            sim_s = cka_linear_gpu(macro_features[i][s1], macro_features[i][s2])
                            s_sim_gpu[s1, s2] = s_sim_gpu[s2, s1] = sim_s
                    macro_intra_mats.append(s_sim_gpu.cpu().numpy())
            
            # 微观切片解耦 (SF x SF)
            if n_fracs > 1:
                for i in range(num_layers):
                    m_sim_gpu = torch.zeros((micro_count, micro_count), device=device)
                    for m1 in range(micro_count):
                        for m2 in range(m1, micro_count):
                            sim_m = cka_linear_gpu(micro_features[i][m1], micro_features[i][m2])
                            m_sim_gpu[m1, m2] = m_sim_gpu[m2, m1] = sim_m
                    micro_intra_mats.append(m_sim_gpu.cpu().numpy())

        # 将层间结果挪回 CPU
        cka_merged_np = cka_merged_gpu.cpu().numpy()
        cka_concat_np = cka_concat_gpu.cpu().numpy()

        # =====================================================================
        # 3. 绘图与上传 (针对 40层 深层网络 + 4位小数 极度优化)
        # =====================================================================
        log_dict = {}
        
        # --- 视角 1：层间宏观对比 ---
        # 40x40 的矩阵需要极大的画布才能容纳 4位小数，宽高比调整为 28x14
        fig_inter, (ax1, ax2) = plt.subplots(1, 2, figsize=(32, 14)) 
        
        # 统一的热力图参数配置
        heatmap_kws = {
            "vmin": 0, "vmax": 1, 
            "annot": True, "fmt": ".4f", 
            # 核心：字号必须极小，使用 5 或 4
            "annot_kws": {"size": 5, "weight": "normal"}, 
            "square": True, 
            "cbar_kws": {"shrink": 0.8}
        }
        
        sns.heatmap(cka_merged_np, cmap="magma", ax=ax1, **heatmap_kws)
        ax1.set_title("Inter-layer Similarity: Merged Macro Streams", fontsize=18)

        sns.heatmap(cka_concat_np, cmap="viridis", ax=ax2, **heatmap_kws)
        ax2.set_title("Inter-layer Similarity: Concatenated Macro Streams", fontsize=18)
        
        # 优化坐标轴刻度字体，防止层数序号(0-39)挤在一起
        for ax in [ax1, ax2]:
            ax.set_xticks(ax.get_xticks())
            ax.set_yticks(ax.get_yticks())
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
        
        fig_inter.suptitle(f"CKA Macro Analysis - {step_tag} Step - Epoch {epoch}", fontsize=24, y=0.96)
        
        # 必须使用高 DPI 保存，否则大画布会糊掉
        buf_inter = io.BytesIO()
        fig_inter.savefig(buf_inter, format='png', bbox_inches='tight', dpi=200)
        buf_inter.seek(0)
        log_dict[f"{folder_prefix}/{step_tag}_step/Inter_Layer_Comparison"] = wandb.Image(Image.open(buf_inter))

        # --- 视角 2：宏观流内解耦 (S x S) ---
        if macro_intra_mats:
            # 40 个子图，建议排版为 5 列 x 8 行，充分利用空间
            cols = 5
            rows = (num_layers + cols - 1) // cols
            fig_macro, axes = plt.subplots(rows, cols, figsize=(7*cols, 6*rows))
            axes = axes.flatten()
            for k in range(num_layers):
                # 这里的矩阵一般是 4x4 或类似小尺寸，所以字号可以大一点 (9)
                sns.heatmap(macro_intra_mats[k], annot=True, fmt=".4f", annot_kws={"size": 9}, 
                            cmap="coolwarm", ax=axes[k], vmin=0, vmax=1, square=True, cbar=False)
                axes[k].set_title(f"Layer {k} Macro-Stream Sim", fontsize=14)
            for k in range(num_layers, len(axes)): axes[k].axis('off')
            fig_macro.suptitle(f"Macro-Stream Decoupling Analysis (S={n_streams})", fontsize=24, y=0.98)
            plt.tight_layout(rect=[0, 0.03, 1, 0.96])
            
            buf_macro = io.BytesIO()
            fig_macro.savefig(buf_macro, format='png', dpi=150)
            buf_macro.seek(0)
            log_dict[f"{folder_prefix}/{step_tag}_step/Intra_Stream_MACRO"] = wandb.Image(Image.open(buf_macro))

        # --- 视角 3：微观切片内解耦 (SF x SF) ---
        if micro_intra_mats:
            cols = 5
            rows = (num_layers + cols - 1) // cols
            # SF 矩阵通常更大 (例如 16x16)，所以子图画布需要更大
            fig_micro, axes = plt.subplots(rows, cols, figsize=(9*cols, 8*rows))
            axes = axes.flatten()
            for k in range(num_layers):
                # 16x16 的格子，4位小数，字号设为 5 或 6
                sns.heatmap(micro_intra_mats[k], annot=True, fmt=".4f", annot_kws={"size": 5}, 
                            cmap="YlGnBu", ax=axes[k], vmin=0, vmax=1, square=True, cbar=False)
                axes[k].set_title(f"Layer {k} Micro-Fraction Sim", fontsize=14)
            for k in range(num_layers, len(axes)): axes[k].axis('off')
            fig_micro.suptitle(f"Micro-Fractional Decoupling Analysis (SF={micro_count})", fontsize=24, y=0.98)
            plt.tight_layout(rect=[0, 0.03, 1, 0.96])
            
            buf_micro = io.BytesIO()
            fig_micro.savefig(buf_micro, format='png', dpi=200) # 这里也需要高 DPI
            buf_micro.seek(0)
            log_dict[f"{folder_prefix}/{step_tag}_step/Intra_Stream_MICRO"] = wandb.Image(Image.open(buf_micro))

        # 统一上传并清理
        wandb.log(log_dict)
        plt.close('all') 
        print(f">>> [WANDB] GPU-Accelerated Dual-Level CKA Analysis for {step_tag} uploaded.")

    except Exception as e:
        print(f"[WANDB CKA ERROR] Critical failure: {e}")
def log_stream_features_to_wandb(model, epoch, args, layer_idx=10, step_tag="last"): # <--- 增加 step_tag 参数
    if wandb.run is None: return
    
    # --- [根据模式和步数生成动态路径] ---
    mode_suffix = "_static" if getattr(args, 'train_static_only', False) else ("_dynamic" if getattr(args, 'train_dynamic_only', False) else "")
    
    # 路径格式：Features_static/first_step/Layer_10
    folder_name = f"Features{mode_suffix}/{step_tag}_step"
    # ----------------------------
    
    print(f">>> [WANDB] Extracting full stream features from Layer {layer_idx} at {step_tag} step...")
    
    try:
        # 1. 抓取数据并精确重塑
        m = model.module if hasattr(model, 'module') else model
        target_mhc = m.net.blocks[layer_idx].mhc_attn
        if not hasattr(target_mhc, 'last_input_residuals'): 
            print(f"    [SKIP] Layer {layer_idx} has no last_input_residuals.")
            return
        
        # 确保从 GPU 抓取并转为 float
        raw_res = target_mhc.last_input_residuals.detach().cpu().float()
        
        # 处理多流数据 [B, L, S, ...] -> [S, L, D]
        # 注意：这里保持你原本的 reshape 逻辑，只在第一张图（Batch 0）上做展示
        res_permuted = raw_res.permute(0, 2, 1, 3) # [B, S, L, D]
        streams_data = res_permuted[0].numpy()

        n_streams, seq_len, hidden_dim = streams_data.shape
        print(f"    -> Extracted Shape: {streams_data.shape} (S, L, D)")

        # 2. 绘制图表
        fig, axes = plt.subplots(nrows=n_streams, ncols=1, figsize=(20, 4 * n_streams), 
                                 gridspec_kw={'hspace': 0.4})
        # 标题加入 step_tag 信息
        fig.suptitle(f"Layer {layer_idx} Input Streams ({step_tag}) - Epoch {epoch}", fontsize=24)
        
        global_vmax = np.percentile(np.abs(streams_data), 99.5)
        if global_vmax < 1e-6: global_vmax = 1e-6

        for s in range(n_streams):
            ax = axes[s] if n_streams > 1 else axes
            mat = streams_data[s]
            
            sns.heatmap(mat, cmap="coolwarm", center=0, vmin=-global_vmax, vmax=global_vmax, 
                        ax=ax, cbar=True, xticklabels=100, yticklabels=50)
            ax.set_title(f"Stream {s} (Mean={mat.mean():.4f}, Std={mat.std():.4f})", fontsize=16)
            ax.set_ylabel("Sequence (Patches)")
        
        ax.set_xlabel("Feature Dimension")
        
        # 3. 将图像渲染为内存对象
        png_buf = io.BytesIO()
        plt.savefig(png_buf, format='png', dpi=100, bbox_inches='tight') 
        png_buf.seek(0)
        
        # 4. 上传到 WandB
        # 这里的 Key 加入了 step_tag，防止不同阶段的图片在网页端互相覆盖
        wandb.log({
            f"{folder_name}/Layer_{layer_idx}": wandb.Image(Image.open(png_buf), caption=f"Epoch {epoch} - {step_tag}"),
            "epoch": epoch
        })
        
        # 将原始数据保存为 .npy 文件 (文件名也加入 step_tag 防止冲突)
        npy_filename = f"layer_{layer_idx}_{step_tag}_features_raw.npy"
        np.save(npy_filename, streams_data)
        wandb.save(npy_filename, policy="now")
        
        plt.close(fig) # 释放内存
        print(f">>> [WANDB] {step_tag} step Feature log uploaded.")
        
    except Exception as e:
        print(f"[WANDB ERROR] Feature log failed: {e}")
    finally:
        # 清理本地临时文件
        if 'npy_filename' in locals() and os.path.exists(npy_filename): 
            os.remove(npy_filename)

def log_mhc_matrices_to_wandb(model, epoch, args, is_eval=False, step_tag="last"):
    if wandb.run is None: return
    
    # --- 根据训练模式生成后缀 ---
    mode_suffix = ""
    if getattr(args, 'train_static_only', False):
        mode_suffix = "_static"
    elif getattr(args, 'train_dynamic_only', False):
        mode_suffix = "_dynamic"
    
    try:
        from PIL import ImageFont
        m = model.module if hasattr(model, 'module') else model
        blocks = m.net.blocks
        num_layers = len(blocks)
        
        # 核心尺寸配置：4位小数需要 55-60 像素宽度
        cell_size = 58  
        gap_m = 60      
        
        # 动态获取当前模型的形状
        sample_mhc = blocks[0].mhc_attn
        n_streams = sample_mhc.num_residual_streams
        n_fracs = getattr(sample_mhc, 'num_fracs', 1)
        sf_dim = n_streams * n_fracs 
        
        # 单张图（只有一组 3x3）的宽度计算
        # col0: n_fracs * 1, col1: sf_dim, col2: sf_dim
        # 注意：H_res 矩阵是 sf_dim x sf_dim，它是最宽的
        group_w = (sf_dim * 2 + n_fracs) * cell_size + gap_m * 4
        img_w = group_w + 150 # 留出左侧 Layer 标签空间
        
        # 每一层的高度：容纳 3 行矩阵，每行矩阵最高 sf_dim
        layer_h = (sf_dim * 3) * cell_size + gap_m * 4
        total_h = layer_h * num_layers + 180

        # 尝试加载字体
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
            font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
            font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        except:
            font = ImageFont.load_default()
            font_title = font_sub = font

        # 分两次生成：一次 Attention，一次 MLP
        mhc_types = [("Attention", "mhc_attn", (0, 100, 255)), ("MLP", "mhc_mlp", (255, 50, 50))]
        
        for type_name, attr_name, theme_color in mhc_types:
            canvas = Image.new('RGB', (int(img_w), int(total_h)), (255, 255, 255))
            draw = ImageDraw.Draw(canvas)

            mode_str = "EVAL" if is_eval else "TRAIN"
            draw.text((30, 30), f"mHC {type_name} Deep Analysis - {mode_str} - Epoch {epoch} [{step_tag}]", fill=(0,0,0), font=font_title)
            
            # 在顶部画出 3 列的标题
            col_titles = ["Static Base (Sigmoid/Sinkhorn)", "Dynamic Adjustment (scaled)", "Final Constrained Mapping"]
            # 这里的坐标需要根据列宽动态计算
            
            for i, block in enumerate(blocks):
                y_base = 130 + i * layer_h
                mhc = getattr(block, attr_name)
                
                # 层数标签
                draw.text((15, y_base + (sf_dim * cell_size)), f"L{i}", fill=(0,0,0), font=font_title)

                # 构造当前模块的 3x3 矩阵阵列
                # Row 0: H_pre, Row 1: H_res, Row 2: H_post
                mats = [
                    [mhc.last_alpha_pre_static, mhc.last_dynamic_alpha_adj[:, :mhc.num_input_views_fracs], mhc.last_alpha_pre],
                    [mhc.last_alpha_residual_static, mhc.last_dynamic_alpha_adj[:, mhc.num_input_views_fracs:], mhc.last_alpha_residual],
                    [mhc.last_beta_post_static, mhc.last_dynamic_beta_adj, mhc.last_beta_post]
                ]

                row_labels = ["H_pre", "H_res", "H_post"]

                current_x = 100 # 起始 X
                for col in range(3):
                    max_cols_in_this_col = 0
                    
                    # 绘制列标题（仅在第一层画一次）
                    if i == 0:
                        draw.text((current_x, 90), col_titles[col], fill=theme_color, font=font_sub)

                    for row in range(3):
                        mat_tensor = mats[row][col]
                        if mat_tensor is None: continue
                        
                        mat = mat_tensor.cpu().float().numpy()
                        if mat.ndim == 1: mat = mat.reshape(-1, 1)

                        r_count, c_count = mat.shape[0], mat.shape[1]
                        max_cols_in_this_col = max(max_cols_in_this_col, c_count)

                        y_off = y_base + row * (sf_dim * cell_size + gap_m)
                        
                        # 行标签（仅在第一列画一次）
                        if col == 0:
                            draw.text((current_x - 85, y_off + (r_count * cell_size)//2 - 10), row_labels[row], fill=(100,100,100), font=font_sub)

                        for r in range(r_count):
                            for c in range(c_count):
                                v = float(mat[r, c])
                                
                                # 动态背景颜色
                                if type_name == "Attention":
                                    color = (255 - int(min(abs(v)*255, 255)), 255, 255 - int(min(abs(v)*100, 255)))
                                else:
                                    color = (255, 255 - int(min(abs(v)*150, 255)), 255 - int(min(abs(v)*150, 255)))

                                x0 = current_x + c * cell_size
                                y0 = y_off + r * cell_size
                                
                                draw.rectangle([x0, y0, x0 + cell_size, y0 + cell_size], fill=color, outline=(220, 220, 220))
                                val_str = f"{v:.4f}"
                                draw.text((x0 + 4, y0 + (cell_size // 2) - 6), val_str, fill=(0,0,0), font=font)
                    
                    current_x += max_cols_in_this_col * cell_size + gap_m

            # 保存并上传
            buf = io.BytesIO()
            canvas.save(buf, format='PNG')
            buf.seek(0)
            
            prefix_base = "Evaluation" if is_eval else "Evolution"
            folder_prefix = f"mHC_{prefix_base}{mode_suffix}/{type_name}"
            
            wandb.log({f"{folder_prefix}/{step_tag}_step": wandb.Image(
                Image.open(buf), caption=f"Epoch {epoch} {type_name} mHC - 4 Decimal Precision"
            )})

        print(f">>> [WANDB] Separated Attention & MLP Analysis uploaded.")

    except Exception as e:
        print(f"[MHC PLOT ERROR] Critical failure: {e}")

def train_one_epoch(model, model_without_ddp, data_loader, optimizer, device, epoch, 
                    log_writer=None, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    if isinstance(optimizer, list):
        for opt in optimizer:
            opt.zero_grad()
    else:
        optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (x, labels) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        # per iteration (instead of per epoch) lr scheduler
        if isinstance(optimizer, list):
            for opt in optimizer:
                lr_sched.adjust_learning_rate(opt, data_iter_step / len(data_loader) + epoch, args)
        else:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        # normalize image to [-1, 1]
        x = x.to(device, non_blocking=True).to(torch.float32).div_(255)
        x = x * 2.0 - 1.0
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            loss = model(x, labels)

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        if isinstance(optimizer, list):
            for opt in optimizer:
                opt.zero_grad()
        else:
            optimizer.zero_grad()

        loss.backward()

        if isinstance(optimizer, list):
            for opt in optimizer:
                opt.step()
        else:
            optimizer.step()

        torch.cuda.synchronize()

        model_without_ddp.update_ema()
        metric_logger.update(loss=loss_value)
        if isinstance(optimizer, list):
            lr = optimizer[0].param_groups[0]["lr"]  # Muon的lr
        else:
            lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)

        # Calculate global step for logging
        global_step = epoch * len(data_loader) + data_iter_step
        
        # Log to TensorBoard
        if log_writer is not None and data_iter_step % args.log_freq == 0:
            # Use epoch_1000x as the x-axis in TensorBoard to calibrate curves.
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', lr, epoch_1000x)
        
        # Log to W&B
        if wandb.run is not None and data_iter_step % args.log_freq == 0:
            wandb_log_dict = {
                'train_loss': loss_value_reduce,
                'lr': lr,
                'epoch': epoch,
                'step': data_iter_step + epoch * len(data_loader)
            }
            
            # Log separate learning rates for Muon + AdamW
            # --- [核心修复：鲁棒的 LR 记录逻辑] ---
            if isinstance(optimizer, list):
                # 遍历所有优化器，通过类名精准匹配，避免顺序调换导致记录张冠李戴
                for opt in optimizer:
                    opt_name = type(opt).__name__
                    if opt_name == "Muon":
                        wandb_log_dict['train_muon_lr'] = opt.param_groups[0]["lr"]
                    elif opt_name == "AdamW":
                        wandb_log_dict['train_adamw_lr'] = opt.param_groups[0]["lr"]
            else:
                # 兼容模式：非列表情况
                wandb_log_dict['lr'] = optimizer.param_groups[0]["lr"]
            # -------------------------------------
            
            # === Add mHC rank monitoring ===
            if misc.get_rank() == 0:
                full_rank_count = 0
                total_mhc = 0
                # Collect all mHC modules from the network
                for block in model_without_ddp.net.blocks:
                    for mhc in [block.mhc_attn, block.mhc_mlp]:
                        if hasattr(mhc, 'last_alpha_residual') and mhc.last_alpha_residual is not None:
                            mat = mhc.last_alpha_residual
                            # Compute rank
                            rank = torch.linalg.matrix_rank(mat).item()
                            if rank == mat.shape[-1]:  # full rank if rank equals matrix dimension
                                full_rank_count += 1
                            total_mhc += 1
                if total_mhc > 0:
                    full_rank_ratio = full_rank_count / total_mhc
                    wandb_log_dict['mhc_full_rank_ratio'] = full_rank_ratio

            wandb.log(wandb_log_dict)


def evaluate(model_without_ddp, args, epoch, batch_size=64, log_writer=None):
    # ==============================================================
    # [核心修复]：在函数开头初始化 fid。
    # 这样即使 Rank 1, 2, 3 跳过了计算逻辑，也能正常 return，不会报错。
    # ==============================================================
    fid = float('inf') 
    # ==============================================================
    model_without_ddp.eval()
    world_size = misc.get_world_size()
    local_rank = misc.get_rank()
    num_steps = args.num_images // (batch_size * world_size) + 1

    # Construct the folder name for saving generated images.
    save_folder = os.path.join(
        args.output_dir,
        "{}-steps{}-cfg{}-interval{}-{}-image{}-res{}".format(
            model_without_ddp.method, model_without_ddp.steps, model_without_ddp.cfg_scale,
            model_without_ddp.cfg_interval[0], model_without_ddp.cfg_interval[1], args.num_images, args.img_size
        )
    )
    print("Save to:", save_folder)
    if misc.get_rank() == 0 and not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # switch to ema params, hard-coded to be the first one
    model_state_dict = copy.deepcopy(model_without_ddp.state_dict())
    ema_state_dict = copy.deepcopy(model_without_ddp.state_dict())
    for i, (name, _value) in enumerate(model_without_ddp.named_parameters()):
        assert name in ema_state_dict
        ema_state_dict[name] = model_without_ddp.ema_params1[i]
    print("Switch to ema")
    model_without_ddp.load_state_dict(ema_state_dict)

    # ensure that the number of images per class is equal.
    class_num = args.class_num
    assert args.num_images % class_num == 0, "Number of images per class must be the same"
    class_label_gen_world = np.arange(0, class_num).repeat(args.num_images // class_num)
    class_label_gen_world = np.hstack([class_label_gen_world, np.zeros(50000)])

    # ==============================================================
    # [性能分析 Profiling]: 在生成评测之前，跑一个纯净的 bs=1 性能测试
    # ==============================================================
    if local_rank == 0:
        print("\n" + "="*60)
        print("🚀 [PROFILING] Benchmarking Inference Performance (bs=1)")
        dummy_label = torch.zeros(1, dtype=torch.long, device='cuda')
        # 1. Warmup (避免冷启动、算子编译时间和 cuDNN 缓存常驻显存干扰)
        print("   -> Warming up GPU for 3 runs...")
        for _ in range(3):
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                _ = model_without_ddp.generate(dummy_label)
        torch.cuda.synchronize()
        
        # 2. 稳态显存基线采集 (此时编译完成，常驻显存已固定)
        torch.cuda.reset_peak_memory_stats()
        base_vram_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
        
        # 3. 严格延迟测试 (Latency)
        print("   -> Measuring Latency over 5 runs...")
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        timings = []
        for _ in range(5):
            starter.record()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                _ = model_without_ddp.generate(dummy_label)
            ender.record()
            torch.cuda.synchronize()
            timings.append(starter.elapsed_time(ender))
            
        avg_time_ms = np.mean(timings)
        std_time_ms = np.std(timings)
        # 如果生成用了 50 步，单步耗时大约除以 50
        steps = getattr(model_without_ddp, 'steps', 50)
        
        # 获取执行时的峰值显存
        peak_vram_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
        
        # 核心：计算纯前向传播产生的激活值显存（Activation VRAM）
        activation_vram = peak_vram_alloc - base_vram_alloc
        
        # 核心：计算模型本身的纯权重显存（bfloat16=2 bytes）
        total_params = sum(p.numel() for p in model_without_ddp.parameters())
        pure_model_vram = (total_params * 2) / (1024 ** 3)
        
        # 【最终结论】：纯部署时的极限显存 = 纯权重 + bs=1的激活值
        pure_inference_vram = pure_model_vram + activation_vram
        
        # 尝试获取 CPU 内存
        import psutil
        process = psutil.Process()
        cpu_ram_gb = process.memory_info().rss / (1024 ** 3)
        
        print(f"   📊 [Metrics] Total Generation Latency (bs=1): {avg_time_ms:.2f} ± {std_time_ms:.2f} ms")
        print(f"   📊 [Metrics] Average Step Latency (bs=1):     {(avg_time_ms/steps):.2f} ms/step")
        print(f"   📊 [Metrics] CPU RAM Usage:                   {cpu_ram_gb:.3f} GB")
        print(f"   🌟 [PAPER METRIC] Pure Model Weights VRAM:    {pure_model_vram:.3f} GB")
        print(f"   🌟 [PAPER METRIC] bs=1 Activation VRAM:       {activation_vram:.3f} GB")
        print(f"   🌟 [PAPER METRIC] TRUE Inference VRAM (bs=1): {pure_inference_vram:.3f} GB (Write this in paper!)")
            
        print("="*60 + "\n")
        torch.cuda.reset_peak_memory_stats()  # 重置以便后续正常评测
    
    torch.distributed.barrier()
    # ==============================================================

    # Store sample images for wandb logging
    sample_images = []
    sample_labels = []
    max_samples_to_log = 16  # Log first 16 images to wandb

    for i in range(num_steps):
        print("Generation step {}/{}".format(i, num_steps))

        start_idx = world_size * batch_size * i + local_rank * batch_size
        end_idx = start_idx + batch_size
        labels_gen = class_label_gen_world[start_idx:end_idx]
        labels_gen = torch.Tensor(labels_gen).long().cuda()

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            sampled_images = model_without_ddp.generate(labels_gen)

        # ==============================================================
        # [关键新增]：在评测的第一个 Batch 结束后，保存 3x3 矩阵全景图
        # ==============================================================
        if i == 0 and misc.get_rank() == 0:
            print(">>> [EVAL] Capturing mHC matrices: first / middle / last step snapshots...")
            m = model_without_ddp

            # --- 依次恢复快照，调用 log，再恢复回 last（不影响后续生成）---
            for step_tag, snapshot_attr in [
                ("first",  "mhc_snapshot_first"),
                ("middle", "mhc_snapshot_middle"),
                ("last",   "mhc_snapshot_last"),
            ]:
                snapshot = getattr(m, snapshot_attr, None)
                if snapshot is not None:
                    m._restore_mhc_matrices(snapshot)
                    
                    # 1. 可视化 Alpha/Beta 矩阵
                    log_mhc_matrices_to_wandb(m, epoch, args, is_eval=True, step_tag=step_tag)
                    
                    # 2. 绘制层间和流间 CKA 分析图
                    log_cka_deep_analysis(m, epoch, args, step_tag=step_tag)
                    
                    # --- [建议移入这里]：观察 Layer 10 的特征分布是如何随扩散步变化的 ---
                    # 这样你就能看到“噪声”是如何慢慢变成“结构”的
                    print(f">>> [EVAL] Extracting Stream Features for {step_tag} step (Layer 10)...")
                    log_stream_features_to_wandb(m, epoch, args, layer_idx=10, step_tag=step_tag) 

            # 恢复成 last_step 状态（保持一致性）
            if hasattr(m, "mhc_snapshot_last") and m.mhc_snapshot_last is not None:
                m._restore_mhc_matrices(m.mhc_snapshot_last)

            print(f">>> [EVAL] Extracting Deep Stream Features (Layer 10)...")
            log_stream_features_to_wandb(m, epoch, args, layer_idx=10)
        # ==============================================================
        torch.distributed.barrier()

        # denormalize images
        sampled_images = (sampled_images + 1) / 2
        sampled_images = sampled_images.detach().cpu()

        # distributed save images
        for b_id in range(sampled_images.size(0)):
            img_id = i * sampled_images.size(0) * world_size + local_rank * sampled_images.size(0) + b_id
            if img_id >= args.num_images:
                break
            gen_img = np.round(np.clip(sampled_images[b_id].numpy().transpose([1, 2, 0]) * 255, 0, 255))
            gen_img = gen_img.astype(np.uint8)[:, :, ::-1]
            cv2.imwrite(os.path.join(save_folder, '{}.png'.format(str(img_id).zfill(5))), gen_img)
            
            # Collect samples for wandb logging (only from rank 0)
            if wandb.run is not None and local_rank == 0 and len(sample_images) < max_samples_to_log:
                # Convert BGR to RGB for wandb
                gen_img_rgb = gen_img[:, :, ::-1].copy()
                sample_images.append(gen_img_rgb)
                sample_labels.append(int(labels_gen[b_id].item()))

    torch.distributed.barrier()

    # back to no ema
    print("Switch back from ema")
    model_without_ddp.load_state_dict(model_state_dict)

    # compute FID and IS
    if log_writer is not None:
        if args.img_size == 256:
            fid_statistics_file = 'fid_stats/jit_in256_stats.npz'
        elif args.img_size == 512:
            fid_statistics_file = 'fid_stats/jit_in512_stats.npz'
        else:
            raise NotImplementedError
        
        try:
            metrics_dict = torch_fidelity.calculate_metrics(
                input1=save_folder,
                input2=None,
                fid_statistics_file=fid_statistics_file,
                cuda=True,
                isc=True,
                fid=True,
                kid=False,
                prc=False,
                verbose=False,
            )
            fid = metrics_dict['frechet_inception_distance']
            inception_score = metrics_dict['inception_score_mean']
            postfix = "_cfg{}_res{}".format(model_without_ddp.cfg_scale, args.img_size)
            log_writer.add_scalar('fid{}'.format(postfix), fid, epoch)
            log_writer.add_scalar('is{}'.format(postfix), inception_score, epoch)
            print("FID: {:.4f}, Inception Score: {:.4f}".format(fid, inception_score))
            
            # Log to W&B
            if wandb.run is not None:
                wandb.log({
                    'fid{}'.format(postfix): fid,
                    'is{}'.format(postfix): inception_score,
                    'epoch': epoch
                })
        except Exception as e:
            print(f"Warning: Failed to compute FID/IS metrics: {e}")
        
        # Clean up temporary folder
        if os.path.exists(save_folder):
            shutil.rmtree(save_folder)

    torch.distributed.barrier()
    # 2. 将 Rank 0 的 fid 广播给所有卡
    # 2. 【核心修复】：获取当前进程的设备并同步 FID 数值
    if torch.distributed.is_initialized():
        # 从模型参数中获取设备 (可能是 cuda:0, cuda:1 等)
        curr_device = next(model_without_ddp.parameters()).device
        
        # 将 fid 转为张量进行广播
        # 注意：Rank 0 手里是真实的数字，Rank 1-3 手里是初始化的 inf
        fid_tensor = torch.tensor([fid], dtype=torch.float32, device=curr_device)
        
        # 将 Rank 0 的数据广播给所有人
        torch.distributed.broadcast(fid_tensor, src=0)
        
        # 更新本地变量
        fid = fid_tensor.item()

    # 3. 打印最终同步后的结果（仅 Rank 0 打印即可）
    if misc.get_rank() == 0:
        print(f">>> [FINAL] Synchronized FID: {fid:.4f}")
    return fid