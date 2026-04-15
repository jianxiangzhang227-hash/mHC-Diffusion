import argparse
import datetime
import numpy as np
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from util.crop import center_crop_arr
import util.misc as misc

import copy
from engine_jit_lora import train_one_epoch, evaluate

from denoiser_lora import Denoiser
import zipfile
import io
from PIL import Image  # 必须添加这个，否则 ZipDataset 里的 Image.open 会报错
from torch.utils.data import Dataset # 你的代码片段里有这个
import torch._inductor.config as inductor_config
inductor_config.pattern_matcher = False
# --------------------------------------------
def get_args_parser():
    parser = argparse.ArgumentParser('JiT', add_help=False)

    # architecture
    parser.add_argument('--model', default='JiT-B/16', type=str, metavar='MODEL',
                        help='Name of the model to train')
    parser.add_argument('--img_size', default=256, type=int, help='Image size')
    parser.add_argument('--attn_dropout', type=float, default=0.0, help='Attention dropout rate')
    parser.add_argument('--proj_dropout', type=float, default=0.0, help='Projection dropout rate')

    # training
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='Epochs to warm up LR')
    parser.add_argument('--batch_size', default=128, type=int,
                        help='Batch size per GPU (effective batch size = batch_size * # GPUs)')
    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='Learning rate (absolute)')
    parser.add_argument('--blr', type=float, default=5e-5, metavar='LR',
                        help='Base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='Minimum LR for cyclic schedulers that hit 0')
    parser.add_argument('--lr_schedule', type=str, default='constant',
                        help='Learning rate schedule')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='Weight decay (default: 0.0)')
    parser.add_argument('--ema_decay1', type=float, default=0.9999,
                        help='The first ema to track. Use the first ema for sampling by default.')
    parser.add_argument('--ema_decay2', type=float, default=0.9996,
                        help='The second ema to track')
    parser.add_argument('--P_mean', default=-0.8, type=float)
    parser.add_argument('--P_std', default=0.8, type=float)
    parser.add_argument('--noise_scale', default=1.0, type=float)
    parser.add_argument('--t_eps', default=5e-2, type=float)
    parser.add_argument('--label_drop_prob', default=0.1, type=float)

    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='Starting epoch')
    parser.add_argument('--num_workers', default=12, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for faster GPU transfers')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # sampling
    parser.add_argument('--sampling_method', default='heun', type=str,
                        help='ODE samping method')
    parser.add_argument('--num_sampling_steps', default=50, type=int,
                        help='Sampling steps')
    parser.add_argument('--cfg', default=1.0, type=float,
                        help='Classifier-free guidance factor')
    parser.add_argument('--interval_min', default=0.0, type=float,
                        help='CFG interval min')
    parser.add_argument('--interval_max', default=1.0, type=float,
                        help='CFG interval max')
    parser.add_argument('--num_images', default=50000, type=int,
                        help='Number of images to generate')
    parser.add_argument('--eval_freq', type=int, default=40,
                        help='Frequency (in epochs) for evaluation')
    parser.add_argument('--online_eval', action='store_true')
    parser.add_argument('--evaluate_gen', action='store_true')
    parser.add_argument('--gen_bsz', type=int, default=256,
                        help='Generation batch size')

    # dataset
    parser.add_argument('--data_path', default='./data/imagenet', type=str,
                        help='Path to the dataset')
    parser.add_argument('--class_num', default=1000, type=int)

    # checkpointing
    parser.add_argument('--output_dir', default='./output_dir',
                        help='Directory to save outputs (empty for no saving)')
    parser.add_argument('--resume', default='',
                        help='Folder that contains checkpoint to resume from')
    parser.add_argument('--save_last_freq', type=int, default=5,
                        help='Frequency (in epochs) to save checkpoints')
    parser.add_argument('--log_freq', default=100, type=int)
    parser.add_argument('--device', default='cuda',
                        help='Device to use for training/testing')

    # distributed training
    parser.add_argument('--world_size', default=1, type=int,
                        help='Number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='URL used to set up distributed training')
    # wandb arguments
    parser.add_argument('--use_wandb', action='store_true')
    parser.add_argument('--wandb_project', default='JiT-Base', type=str)
    parser.add_argument('--wandb_run_name', default=None, type=str)
    parser.add_argument('--wandb_id', default=None, type=str, help='WandB Run ID for resuming')
    parser.add_argument('--wandb_log_model', action='store_true')
    # --- 新增参数 ---
    parser.add_argument('--pretrained_path', default='', type=str,
                        help='Path to the vanilla pre-trained JiT checkpoint')
    # ----------------
    return parser


class ZipDataset(Dataset):
    def __init__(self, image_path='/blob/hwq/data/imagenet/train.zip', label_path='/blob/hwq/data/imagenet/train_map.txt', transform=None):
        self.image_path = image_path
        self.transforms = transform
        self.zip_handle = None
        with open(label_path,'r') as f:
            self.txtlines = f.readlines()
    
    def __len__(self):
        return len(self.txtlines)
      
    def __getitem__(self, idx):
        line = self.txtlines[idx]
        name,label = line.split()
        label = int(label)

        if self.zip_handle is None:
            self.zip_handle = zipfile.ZipFile(self.image_path,'r')
        image = Image.open(io.BytesIO(self.zip_handle.read(name)))
        image = image.convert('RGB')

        if self.transforms is not None:
            image = self.transforms(image)
            
        return image, label
def main(args):
    misc.init_distributed_mode(args)
    print('Job directory:', os.path.dirname(os.path.realpath(__file__)))
    print("Arguments:\n{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # Set seeds for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()

    # Set up TensorBoard logging (only on main process)
    if global_rank == 0 and args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.output_dir)
    else:
        log_writer = None
    # --- 插入开始 ---
    if args.use_wandb and global_rank == 0:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            id=args.wandb_id,    # 支持传入之前的 ID 续传
            resume="allow",
            config=vars(args)
        )
        # 定义指标映射
        wandb.define_metric("fid", step_metric="epoch")
        wandb.define_metric("is", step_metric="epoch")
    # --- 插入结束 ---
    # Data augmentation transforms
    transform_train = transforms.Compose([
        transforms.Lambda(lambda img: center_crop_arr(img, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.PILToTensor()
    ])

    zip_file_path = '/blob/hwq/data/imagenet/train.zip' 
    map_file_path = '/blob/hwq/data/imagenet/train_map.txt'

    print(f"Loading ZipDataset from {zip_file_path}...")
    
    dataset_train = ZipDataset(
        image_path=zip_file_path, 
        label_path=map_file_path, 
        transform=transform_train
    )
    print(dataset_train)
    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
    )
    print("Sampler_train =", sampler_train)

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True
    )

    torch._dynamo.config.cache_size_limit = 128
    torch._dynamo.config.optimize_ddp = False

    # Create denoiser
# 1. 创建原始模型
    model = Denoiser(args)

    # --- [核心新增：注入 LoRA 逻辑] ---
    from peft import LoraConfig, get_peft_model
    
    # 配置 LoRA
    lora_config = LoraConfig(
        r=128,               # LoRA 的秩，可以根据显存调整（如 8, 16, 32）
        lora_alpha=256,      # 缩放系数，通常是 r 的 2 倍
        # 根据你的 model_jit.py，我们需要拦截 Attention 里的 qkv/proj 
        # 以及 SwiGLUFFN 里的 w12/w3
        target_modules=["qkv", "proj", "w12", "w3"], 
        lora_dropout=0.05,
        bias="none"
    )
    
    # 包装模型：这步会自动冻结 JiT 骨干，只解冻 LoRA 参数
    model = get_peft_model(model, lora_config)
    # --------------------------------

    print("Model =", model)
    # 这里的 n_params 统计会自动只计算 requires_grad=True 的 LoRA 参数
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Number of trainable parameters (LoRA only): {:.6f}M".format(n_params / 1e6))

    model.to(device)

    eff_batch_size = args.batch_size * misc.get_world_size()
    if args.lr is None:  # only base_lr (blr) is specified
        args.lr = args.blr * eff_batch_size / 256

    print("Base lr: {:.2e}".format(args.lr * 256 / eff_batch_size))
    print("Actual lr: {:.2e}".format(args.lr))
    print("Effective batch size: %d" % eff_batch_size)

    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
    model_without_ddp = model.module

    # Set up optimizer with weight decay adjustment for bias and norm layers
    param_groups = misc.add_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)
# === 加载逻辑开始 ===
    best_fid = float('inf')
    load_path = ""
    is_resume = False
    
    # 1. 确定优先级
    if args.resume:
        load_path = os.path.join(args.resume, "checkpoint-last.pth")
        is_resume = True
    elif args.pretrained_path:
        load_path = args.pretrained_path
        is_resume = False

    # 重要：获取内部真正的 Denoiser 对象，它是 update_ema 方法的所有者
    internal_denoiser = model_without_ddp.get_base_model()

    if load_path and os.path.exists(load_path):
        checkpoint = torch.load(load_path, map_location='cpu')
        
        # 定义内部映射函数：针对 Denoiser 的视角（不包含 base_model.model. 前缀）
        def apply_denoiser_mapping(raw_dict):
            if not raw_dict: return {}
            new_dict = {}
            target_modules = ["qkv", "proj", "w12", "w3"]
            for k, v in raw_dict.items():
                # 第一步：如果是带 PEFT 前缀的 Key（断点续传），把前缀去掉
                clean_k = k.replace("base_model.model.", "")
                
                # 第二步：针对预训练权重，把 .weight 映射到 .base_layer.weight
                # 只有当 internal_denoiser 已经有了 base_layer 结构时才映射
                for m_name in target_modules:
                    if f".{m_name}.weight" in clean_k and f".{m_name}.base_layer.weight" not in clean_k:
                        clean_k = clean_k.replace(f".{m_name}.weight", f".{m_name}.base_layer.weight")
                    if f".{m_name}.bias" in clean_k and f".{m_name}.base_layer.bias" not in clean_k:
                        clean_k = clean_k.replace(f".{m_name}.bias", f".{m_name}.base_layer.bias")
                
                new_dict[clean_k] = v
            return new_dict

        # 2. 加载主模型参数到 internal_denoiser
        raw_model_state = checkpoint.get('model', checkpoint.get('model_ema1'))
        mapped_model_state = apply_denoiser_mapping(raw_model_state)
        msg = internal_denoiser.load_state_dict(mapped_model_state, strict=False)
        
        if global_rank == 0:
            print(f"✓ Main model loaded into Denoiser from {load_path}")

        # 3. 恢复或初始化 EMA 参数 (必须挂载在 internal_denoiser 上)
        ema1_dict = apply_denoiser_mapping(checkpoint.get('model_ema1', {}))
        ema2_dict = apply_denoiser_mapping(checkpoint.get('model_ema2', {}))

        internal_denoiser.ema_params1 = []
        internal_denoiser.ema_params2 = []

        # 使用 internal_denoiser.named_parameters() 确保顺序和 update_ema 一致
        # 由于 Peft 已经注入，此时 parameters() 已经包含了 LoRA A/B 矩阵
        for name, param in internal_denoiser.named_parameters():
            # 处理 EMA 1
            if name in ema1_dict:
                internal_denoiser.ema_params1.append(ema1_dict[name].data.clone().cuda())
            else:
                internal_denoiser.ema_params1.append(param.data.clone().cuda())
            
            # 处理 EMA 2
            if name in ema2_dict:
                internal_denoiser.ema_params2.append(ema2_dict[name].data.clone().cuda())
            else:
                internal_denoiser.ema_params2.append(param.data.clone().cuda())

        if global_rank == 0:
            print(f"✓ EMA buffers initialized on internal Denoiser.")

        # 4. 断点恢复优化器等
        if is_resume:
            if 'optimizer' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer'])
            if 'epoch' in checkpoint:
                args.start_epoch = checkpoint['epoch'] + 1
            if 'best_fid' in checkpoint and checkpoint['best_fid'] is not None:
                best_fid = checkpoint['best_fid']

        del checkpoint
    else:
        # 5. 从头训练初始化
        internal_denoiser.ema_params1 = [p.data.clone().cuda() for p in internal_denoiser.parameters()]
        internal_denoiser.ema_params2 = [p.data.clone().cuda() for p in internal_denoiser.parameters()]
        print("Training from scratch: EMA initialized on Denoiser.")
    # === 加载逻辑结束 ===
    # Evaluate generation
    if args.evaluate_gen:
        print("Evaluating checkpoint at {} epoch".format(args.start_epoch))
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            with torch.no_grad():
                evaluate(model_without_ddp, args, 0, batch_size=args.gen_bsz, log_writer=log_writer)
        return

    # Training loop
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        train_one_epoch(model, model_without_ddp, data_loader_train, optimizer, device, epoch, log_writer=log_writer, args=args)

        # Save checkpoint periodically
        if epoch % args.save_last_freq == 0 or epoch + 1 == args.epochs:
            misc.save_model(
                args=args,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                epoch=epoch,
                epoch_name="last"
            )

        if epoch % 100 == 0 and epoch > 0:
            misc.save_model(
                args=args,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                epoch=epoch
            )

        # Perform online evaluation at specified intervals
        if args.online_eval and (epoch % args.eval_freq == 0 or epoch + 1 == args.epochs):
            torch.cuda.empty_cache()
            with torch.no_grad():
                # 修改 evaluate 接收返回值
                current_fid = evaluate(model_without_ddp, args, epoch, batch_size=args.gen_bsz, log_writer=log_writer)
            
            # --- 插入开始 ---
            if global_rank == 0:
                if current_fid < best_fid:
                    best_fid = current_fid
                    print(f"*** NEW BEST FID: {best_fid:.4f} ***")
                    misc.save_model(
                        args=args, model_without_ddp=model_without_ddp, optimizer=optimizer,
                        epoch=epoch, epoch_name="best", best_fid=best_fid
                    )
                    if args.use_wandb:
                        wandb.run.summary["best_fid"] = best_fid
            # --- 插入结束 ---
            torch.cuda.empty_cache()

        if misc.is_main_process() and log_writer is not None:
            log_writer.flush()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time:', total_time_str)

    # --- 插入开始 ---
    if args.use_wandb and global_rank == 0:
        import wandb
        wandb.finish()
    # --- 插入结束 ---
if __name__ == '__main__':
    args = get_args_parser().parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)