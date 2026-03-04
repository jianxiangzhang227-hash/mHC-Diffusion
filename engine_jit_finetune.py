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

def log_stream_features_to_wandb(model, epoch, layer_idx=10):
    if wandb.run is None: return
    print(f">>> [WANDB] Extracting full stream features from Layer {layer_idx}...")
    
    try:
        # 1. 抓取数据并精确重塑
        m = model.module if hasattr(model, 'module') else model
        target_mhc = m.net.blocks[layer_idx].mhc_attn
        if not hasattr(target_mhc, 'last_input_residuals'): return
        
        raw_res = target_mhc.last_input_residuals.detach().cpu().float()
        res_permuted = raw_res.permute(0, 2, 1, 3)
        streams_data = res_permuted[0].numpy()

        n_streams, seq_len, hidden_dim = streams_data.shape
        print(f"    -> Extracted Shape: {streams_data.shape} (S, L, D)")

        # 2. 绘制 SVG 矢量图 (使用 matplotlib)
        fig, axes = plt.subplots(nrows=n_streams, ncols=1, figsize=(20, 4 * n_streams), 
                                 gridspec_kw={'hspace': 0.4})
        fig.suptitle(f"Layer {layer_idx} Input Streams (Epoch {epoch})", fontsize=24)
        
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
        
        # 3. 将图像渲染为 PNG 格式并存入内存
        png_buf = io.BytesIO()
        plt.savefig(png_buf, format='png', dpi=100, bbox_inches='tight') # 高 DPI 保证清晰度
        fig.savefig(f"layer_{layer_idx}_features.svg")
        png_buf.seek(0)
        plt.close(fig)
        
        # 将原始数据保存为 .npy 文件
        npy_path = f"layer_{layer_idx}_features_raw.npy"
        np.save(npy_path, streams_data)
        
        # 4. 上传到 WandB
        # 直接上传 PNG 内存对象
        wandb.log({
            f"layer_input_Features/Layer_{layer_idx}": wandb.Image(Image.open(png_buf), caption=f"Epoch {epoch}"),
            "epoch": epoch
        })
        
        # 上传原始数据文件
        wandb.save(npy_path, policy="now")
        
        print(">>> [WANDB] Feature PNG and Raw .npy uploaded.")
        
    except Exception as e:
        print(f"[WANDB ERROR] Feature log failed: {e}")
    finally:
        # 清理本地临时文件
        if 'npy_path' in locals() and os.path.exists(npy_path): os.remove(npy_path)

def log_mhc_matrices_to_wandb(model, epoch, is_eval=False, step_tag="last"):
    if wandb.run is None: return
    try:
        from PIL import ImageFont
        m = model.module if hasattr(model, 'module') else model
        blocks = m.net.blocks
        num_layers = len(blocks)
        cell_size, gap_m, gap_group = 70, 50, 120  # 大幅提升cell_size
        n = blocks[0].mhc_attn.num_residual_streams
        
        group_w = (n * 3) * cell_size + gap_m * 3
        img_w = group_w * 2 + gap_group + 200
        layer_h = (n * 3) * cell_size + gap_m * 3
        total_h = layer_h * num_layers + 180

        canvas = Image.new('RGB', (img_w, total_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)

        # 尝试加载更大字体，失败则用默认
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
            font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        except:
            font = ImageFont.load_default()
            font_title = font

        mode_str = "EVAL_MODE" if is_eval else "TRAIN_MODE"
        draw.text((20, 20), f"mHC FULL DEEP ANALYSIS - {mode_str} - Epoch {epoch}", fill=(0,0,0), font=font_title)
        draw.text((100, 55), "--- ATTENTION MHC ROUTING ---", fill=(0,0,255), font=font_title)
        draw.text((100 + group_w + gap_group, 55), "--- MLP MHC ROUTING ---", fill=(255,0,0), font=font_title)

        for i, block in enumerate(blocks):
            y_base = 120 + i * layer_h
            draw.text((10, y_base + layer_h//2), f"L{i}", fill=(0,0,0), font=font_title)

            for g_idx, mhc in enumerate([block.mhc_attn, block.mhc_mlp]):
                group_x_off = 80 + g_idx * (group_w + gap_group)

                mats = [
                    [mhc.last_alpha_pre_static, mhc.last_dynamic_alpha_adj[:, :1], mhc.last_alpha_pre],
                    [mhc.last_alpha_residual_static, mhc.last_dynamic_alpha_adj[:, 1:], mhc.last_alpha_residual],
                    [mhc.last_beta_post_static, mhc.last_dynamic_beta_adj, mhc.last_beta_post]
                ]

                for row in range(3):
                    for col in range(3):
                        if mats[row][col] is None: continue
                        mat = mats[row][col].cpu().float().numpy()

                        x_off = group_x_off + col * (n * cell_size + gap_m)
                        y_off = y_base + row * (n * cell_size + gap_m // 2)

                        c_count = mat.shape[1] if mat.ndim > 1 else 1

                        for r in range(n):
                            for c in range(c_count):
                                v = float(mat[r, c]) if mat.ndim > 1 else float(mat[r])
                                if g_idx == 0:
                                    color = (255 - int(min(abs(v)*255, 255)), 255, 255 - int(min(abs(v)*100, 255)))
                                else:
                                    color = (255, 255 - int(min(abs(v)*150, 255)), 255 - int(min(abs(v)*150, 255)))

                                x0 = x_off + c * cell_size
                                y0 = y_off + r * cell_size
                                draw.rectangle([x0, y0, x0+cell_size, y0+cell_size], fill=color, outline=(180,180,180))
                                draw.text((x0 + 6, y0 + cell_size//2 - 8), f"{v:.4f}", fill=(0,0,0), font=font)

        buf = io.BytesIO()
        canvas.save(buf, format='PNG')
        buf.seek(0)
        prefix = "Evaluation" if is_eval else "Evolution"
        # step_tag 决定子文件夹：first_step / middle_step / last_step
        wandb.log({f"mHC_{prefix}/{step_tag}_step/Full_Attn_MLP_3x3": wandb.Image(
            Image.open(buf), caption=f"Epoch {epoch} [{step_tag}]"
        )})

    except Exception as e:
        print(f"Plot Error: {e}")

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
                if len(optimizer) >= 2:
                    # 模式：Muon + AdamW
                    # 我们之前约定 Muon 永远在 index 0，AdamW 永远在末尾
                    wandb_log_dict['train_muon_lr'] = optimizer[0].param_groups[0]["lr"]
                    wandb_log_dict['train_adamw_lr'] = optimizer[-1].param_groups[0]["lr"]
                else:
                    # 模式：只有 1 个优化器（通常是 AdamW）
                    # 此时它既是列表的第一个也是最后一个
                    wandb_log_dict['train_adamw_lr'] = optimizer[0].param_groups[0]["lr"]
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
                    log_mhc_matrices_to_wandb(m, epoch, is_eval=True, step_tag=step_tag)

            # 恢复成 last_step 状态（保持一致性）
            if hasattr(m, "mhc_snapshot_last") and m.mhc_snapshot_last is not None:
                m._restore_mhc_matrices(m.mhc_snapshot_last)

            print(f">>> [EVAL] Extracting Deep Stream Features (Layer 10)...")
            log_stream_features_to_wandb(m, epoch, layer_idx=10)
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