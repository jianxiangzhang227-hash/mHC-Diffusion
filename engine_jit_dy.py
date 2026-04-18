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
import io
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
try:
    import wandb
except ImportError:
    wandb = None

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
    """
    针对 Baseline (单流) 优化的 CKA 分析函数
    与 Finetune 版本逻辑完全一致，确保实验对比的公平性
    """
    if wandb.run is None: return
    
    # 路径命名保持一致，方便在 WandB 对比
    folder_prefix = "CKA_InterLayer_Baseline"
    
    print(f">>> [WANDB] Starting Baseline Inter-Layer CKA Analysis for {step_tag} step...")
    
    try:
        m = model.module if hasattr(model, 'module') else model
        blocks = m.net.blocks
        num_layers = len(blocks)
        
        # 获取图像 patch 数量，用于对齐序列长度（处理 In-context tokens）
        base_seq_len = (m.net.input_size // m.net.patch_size) ** 2
        
        # 1. 提取特征并对齐
        feats = []
        for i in range(num_layers):
            # 获取该层快照中的特征。
            # 注意：Baseline 存的名字是 last_activations
            f = blocks[i].last_activations.to(torch.float32) 
            
            # f 的形状是 [Batch, Seq, Dim]
            b_size, l_size, d_size = f.shape
            
            # 序列截断：统一只保留最后的图像 patch 部分（去除前面的 In-context tokens）
            if l_size > base_seq_len:
                f_cut = f[:, -base_seq_len:, :]
            else:
                f_cut = f
                
            # 展平为 [Samples (B*L), HiddenDim (D)]
            f_flat = f_cut.reshape(-1, d_size)
            feats.append(f_flat)

        # 获取计算设备
        device = feats[0].device

        # 2. 核心计算：层间 CKA (全 GPU 执行)
        cka_matrix_gpu = torch.zeros((num_layers, num_layers), device=device)

        with torch.no_grad():
            for i in range(num_layers):
                for j in range(i, num_layers):
                    # 使用与 Finetune 完全相同的 cka_linear_gpu 函数
                    val = cka_linear_gpu(feats[i], feats[j])
                    cka_matrix_gpu[i, j] = cka_matrix_gpu[j, i] = val

        # 挪回 CPU 绘图
        cka_matrix_np = cka_matrix_gpu.cpu().numpy()

        # 3. 绘图 (样式与 Finetune 保持高度一致)
        # 使用单重视角，热力图参数（cmap, annot, vmin, vmax）与 Finetune 对齐
        plt.figure(figsize=(25, 22))
        
        sns.heatmap(
            cka_matrix_np, 
            cmap="magma",       # 与 Finetune 一致
            vmin=0, vmax=1,     # 归一化范围一致
            annot=True,         # 显示数值
            fmt=".4f",          # 保留两位小数
            annot_kws={"size": 6}, 
            square=True,
            cbar_kws={"shrink": 0.8}
        )
        
        plt.title(f"Baseline JiT Inter-layer CKA - {step_tag} Step - Epoch {epoch}", fontsize=18)
        plt.xlabel("Layer Index", fontsize=14)
        plt.ylabel("Layer Index", fontsize=14)
        
        # 4. 上传
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=180)
        buf.seek(0)
        
        wandb.log({
            f"{folder_prefix}/{step_tag}_step": wandb.Image(Image.open(buf), caption=f"Epoch {epoch} {step_tag}")
        })
        
        plt.close() # 释放内存
        print(f">>> [WANDB] Baseline CKA for {step_tag} step uploaded.")

    except Exception as e:
        print(f"[WANDB CKA ERROR] Baseline failure: {e}")
def train_one_epoch(model, model_without_ddp, data_loader, optimizer, device, epoch, log_writer=None, args=None):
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
        # --- 替换这里的学习率调度 ---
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
            for opt in optimizer: opt.zero_grad()
        else:
            optimizer.zero_grad()

        loss.backward()

        # --- 替换原来的 optimizer.step() ---
        if isinstance(optimizer, list):
            for opt in optimizer: opt.step()
        else:
            optimizer.step()

        torch.cuda.synchronize()

        model_without_ddp.update_ema()

        metric_logger.update(loss=loss_value)
        if isinstance(optimizer, list):
            lr = optimizer[0].param_groups[0]["lr"]  # 记录第一个优化器(AdamW)的lr作参考
        else:
            lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        # --- [与 Finetune 对齐：WandB 日志] ---
        if wandb is not None and wandb.run is not None and data_iter_step % args.log_freq == 0:
            wandb.log({
                'train_loss': loss_value_reduce, # 移除斜杠，对齐 Finetune
                'lr': lr,
                'epoch': epoch,
                'step': data_iter_step + epoch * len(data_loader) # 显式记录 global step
            })
        # ------------------------------------
        if log_writer is not None:
            # Use epoch_1000x as the x-axis in TensorBoard to calibrate curves.
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            if data_iter_step % args.log_freq == 0:
                log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
                log_writer.add_scalar('lr', lr, epoch_1000x)


def evaluate(model_without_ddp, args, epoch, batch_size=64, log_writer=None):
    # --- [1. 核心修复：在函数最开始初始化] ---
    fid = float('inf') 
    # ---------------------------------------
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

    for i in range(num_steps):
        print("Generation step {}/{}".format(i, num_steps))

        start_idx = world_size * batch_size * i + local_rank * batch_size
        end_idx = start_idx + batch_size
        labels_gen = class_label_gen_world[start_idx:end_idx]
        labels_gen = torch.Tensor(labels_gen).long().cuda()

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            sampled_images = model_without_ddp.generate(labels_gen)
        # ==============================================================
        # [核心新增]：层间 CKA 一致性分析逻辑 (仅针对第一个 Batch)
        # ==============================================================
        if i == 0 and misc.get_rank() == 0:
            print(">>> [EVAL] Baseline CKA Analysis: first / middle / last step snapshots...")
            m = model_without_ddp

            # 依次恢复快照并计算 CKA (逻辑与 Finetune 完全对齐)
            for tag in ["first", "middle", "last"]:
                # 1. 从 Denoiser 的 step_snapshots 字典中取出快照
                # 注意：确保你在 denoiser.py 里定义的是 self.step_snapshots
                snapshot = m.step_snapshots.get(tag, None)
                
                if snapshot is not None:
                    # 2. 恢复该步数的特征到各个 Block 的 last_activations 属性中
                    m._restore_block_snapshots(snapshot)
                    
                    # 3. 调用计算函数 (它会去读取 Block 里的属性并画图上传)
                    log_cka_deep_analysis(m, epoch, args, step_tag=tag)

            # 4. [重要] 恢复回 'last' 状态，确保后续指标计算(FID等)使用的是最终生成的特征
            if 'last' in m.step_snapshots:
                m._restore_block_snapshots(m.step_snapshots['last'])
                
            print(">>> [EVAL] Baseline Inter-layer CKA Analysis uploaded.")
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
        # --- [与 Finetune 对齐：WandB 指标上传] ---
        if wandb is not None and wandb.run is not None and local_rank == 0:
            postfix = "_cfg{}_res{}".format(model_without_ddp.cfg_scale, args.img_size)
            wandb.log({
                'fid{}'.format(postfix): fid,
                'is{}'.format(postfix): inception_score,
                'epoch': epoch,
            })
        postfix = "_cfg{}_res{}".format(model_without_ddp.cfg_scale, args.img_size)
        log_writer.add_scalar('fid{}'.format(postfix), fid, epoch)
        log_writer.add_scalar('is{}'.format(postfix), inception_score, epoch)
        print("FID: {:.4f}, Inception Score: {:.4f}".format(fid, inception_score))
        shutil.rmtree(save_folder)
    # --- [2. 核心修复：同步所有 Rank 的 FID 数值] ---
    # 这一步确保 Rank 1-7 也能拿到 Rank 0 算出来的真实分数，而不是保持 inf
    if torch.distributed.is_initialized():
        # 创建一个张量用于同步
        # 注意：这里要确保使用正确的设备
        device = next(model_without_ddp.parameters()).device
        fid_tensor = torch.tensor([fid], dtype=torch.float32, device=device)
        
        # 将 Rank 0 的数据广播给所有人
        torch.distributed.broadcast(fid_tensor, src=0)
        
        # 更新所有进程本地的 fid 变量
        fid = fid_tensor.item()
    # --------------------------------------------
    torch.distributed.barrier()
    return fid
