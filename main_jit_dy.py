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
from engine_jit_dy import train_one_epoch, evaluate

from denoiser_dy import Denoiser
import zipfile
import io
from PIL import Image  # 必须添加这个，否则 ZipDataset 里的 Image.open 会报错
from torch.utils.data import Dataset # 你的代码片段里有这个
from muon import Muon
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Install with: pip install wandb")
import torch._inductor.config as inductor_config
inductor_config.pattern_matcher = False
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
    # =================================================================
    # 1. 微调与路径控制 (Finetuning & Path Control)
    # =================================================================
    parser.add_argument('--finetune', action='store_true',
                        help='开启微调模式：冻结骨干，只训练 DyConnection 参数')
    parser.add_argument('--pretrained_path', type=str, default='',
                        help='预训练 JiT 骨干权重的路径 (用于初始化)')
    parser.add_argument('--full_finetune', action='store_true',
                        help='如果开启，则不冻结参数，全量训练 JiT+Dy')
    
    # =================================================================
    # 2. Muon 优化器参数 (Muon Optimizer Settings)
    # =================================================================
    parser.add_argument('--use_muon', action='store_true',
                        help='是否使用 Muon 优化器处理动态投影矩阵')
    parser.add_argument('--muon_lr', type=float, default=0.02,
                        help='Muon 优化器的学习率')
    parser.add_argument('--jit_use_muon', action='store_true', help='Use Muon for JiT backbone')
    parser.add_argument('--jit_blr', type=float, default=None, help='Base learning rate for JiT (AdamW)')
    parser.add_argument('--jit_muon_lr', type=float, default=0.02, help='Learning rate for JiT (Muon)')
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

    # 1. 创建模型 (内部已改为 DyConnection 结构)
    model = Denoiser(args)
    
    # [对齐] 检查 Finetune 模式标志
    print(f"\n[DEBUG CHECK] Model Finetune Mode: {getattr(args, 'finetune', False)}")
    model.to(device)

    # ===============================================
    # 核心修复 1: 学习率绝对计算逻辑 (严格对齐 Finetune)
    # 必须在构建优化器和参数分流之前完成
    # ===============================================
    eff_batch_size = args.batch_size * misc.get_world_size()
    if args.lr is None:  # only base_lr (blr) is specified
        args.lr = args.blr * eff_batch_size / 256
        
    # 计算 JiT 骨干的学习率 (即使大多时候它被冻结，逻辑上也需要保持完整)
    args.jit_lr = None
    if getattr(args, 'jit_blr', None) is not None:
        args.jit_lr = args.jit_blr * eff_batch_size / 256
    elif (not getattr(args, 'finetune', False)) or getattr(args, 'full_finetune', False):
        # 如果是全量训练且没指定 jit_blr，默认跟随主 lr
        args.jit_lr = args.lr

    print("Base lr: {:.2e}".format(args.lr * 256 / eff_batch_size))
    print("Actual lr: {:.2e}".format(args.lr))
    print("Effective batch size: %d" % eff_batch_size)

    # ========================================
    # 【关键顺序修复】(严格对齐 Finetune)
    # 1. 先创建 DDP 包装
    # 2. 初始化 EMA
    # 3. 加载预训练权重/断点
    # 4. 冻结参数（finetune模式）
    # 5. 最后创建解耦优化器
    # ========================================
    
    # find_unused_parameters=True 必需: 微调时会冻结参数，导致某些参数没有梯度
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
    model_without_ddp = model.module

    # ===============================================
    # Step 0: 初始化 EMA（在加载前）
    # ===============================================
    model_without_ddp.ema_params1 = copy.deepcopy(list(model_without_ddp.parameters()))
    model_without_ddp.ema_params2 = copy.deepcopy(list(model_without_ddp.parameters()))

    # ===============================================
    # Step 1: 加载预训练权重
    # ===============================================
    checkpoint_path = os.path.join(args.resume, "checkpoint-last.pth") if getattr(args, 'resume', '') else None
    
    finetune_mode = getattr(args, 'finetune', False)
    finetune_freeze = False  # 默认不冻结
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        # 1. 断点续训
        print("\n" + "="*70)
        print("[RESUME MODE] Resuming training from checkpoint...")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'], strict=False)

        ema_state_dict1 = checkpoint.get('model_ema1', {})
        ema_state_dict2 = checkpoint.get('model_ema2', {})
        model_without_ddp.ema_params1 = [ema_state_dict1.get(name, param.data).cuda() if isinstance(ema_state_dict1, dict) else param.data.cuda() for name, param in model_without_ddp.named_parameters()]
        model_without_ddp.ema_params2 = [ema_state_dict2.get(name, param.data).cuda() if isinstance(ema_state_dict2, dict) else param.data.cuda() for name, param in model_without_ddp.named_parameters()]
        
        print(f"✓ Resumed model weights from {args.resume}")
        print(f"✓ Restored EMA states")
        print("="*70 + "\n")
        finetune_freeze = finetune_mode

    elif finetune_mode:
        # 2. 微调初始化加载基础 JiT 模型
        print("\n" + "!"*30 + " [PRETRAINED WEIGHT CHECK] " + "!"*30)
        if not os.path.exists(args.pretrained_path):
            raise ValueError(f"Finetune path missing: {args.pretrained_path}")
            
        checkpoint = torch.load(args.pretrained_path, map_location='cpu')
        raw_state_dict = checkpoint.get('model_ema1', checkpoint.get('model', None))

        # 自动前缀处理
        model_keys = list(model_without_ddp.state_dict().keys())
        ckpt_keys = list(raw_state_dict.keys())
        state_dict = raw_state_dict
        if any(k.startswith('net.') for k in model_keys) and not ckpt_keys[0].startswith('net.'):
            state_dict = {'net.' + k: v for k, v in raw_state_dict.items()}

        msg = model_without_ddp.load_state_dict(state_dict, strict=False)
        backbone_missing = [k for k in msg.missing_keys if '.dy_' not in k]
        
        print(f"✓ Total Missing keys: {len(msg.missing_keys)} (Expected Dy params)")
        print(f"✓ CRITICAL: Missing Backbone keys: {len(backbone_missing)}")
        
        if len(backbone_missing) > 0:
            print("\n[ERROR] Backbone mismatch. Random weights detected!")
            sys.exit(1)

        # 同步 EMA
        model_without_ddp.ema_params1 = [p.data.clone().cuda() for p in model_without_ddp.parameters()]
        model_without_ddp.ema_params2 = [p.data.clone().cuda() for p in model_without_ddp.parameters()]
        print("✓ Pretrained backbone verified. EMA Initialized.")
        print("!"*70 + "\n")
        finetune_freeze = True

    # ===============================================
    # Step 2: 冻结参数（微调模式）
    # ===============================================
    if finetune_freeze:
        is_full = getattr(args, 'full_finetune', False)

        print("\n" + "="*70)
        if is_full:
            print("[FULL FINETUNE MODE] All parameters are set to TRAINABLE.")
        else:
            print("[PARAM FREEZING] Finetuning Mode: DYNAMIC PARAMS ONLY")

        frozen_params = 0
        trainable_params = 0
        
        for name, param in model_without_ddp.named_parameters():
            if is_full:
                param.requires_grad = True
            else:
                # 只放开 DyConnection 中的参数（并且排除 buffer，因为 buffer 不在这里面）
                is_dy = ('.dy_attn.' in name or '.dy_mlp.' in name)
                param.requires_grad = is_dy

            if param.requires_grad:
                trainable_params += param.numel()
            else:
                frozen_params += param.numel()
        
        print(f"✓ Frozen backbone parameters:    {frozen_params / 1e6:.2f} M")
        print(f"✓ Trainable parameters:          {trainable_params / 1e6:.2f} M")
        print("="*70 + "\n")

    print("Model =", model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {n_params/1e6:.6f}M (freeze enabled: {finetune_freeze})")

    if wandb.run is not None:
        wandb.config.update({"n_params_millions": n_params / 1e6, "finetune_mode": finetune_freeze}, allow_val_change=True)

    # =================================================================
    # Step 3: 深度解耦优化器构建 (JiT 骨干 vs Dy 插件)
    # =================================================================
    from muon import Muon

    # 定义 6 个参数池
    pools = {
        'Dy_Muon':        {'params': [], 'opt': 'Muon_Dy',  'muon': True,  'decay': False, 'lr': getattr(args, 'muon_lr', 0.02)},
        'Dy_AdamW_Dec':   {'params': [], 'opt': 'AdamW_Dy', 'muon': False, 'decay': True,  'lr': args.lr},
        'Dy_AdamW_NoDec': {'params': [], 'opt': 'AdamW_Dy', 'muon': False, 'decay': False, 'lr': args.lr},
        
        'JiT_Muon':       {'params': [], 'opt': 'Muon_JiT',  'muon': True,  'decay': False, 'lr': getattr(args, 'jit_muon_lr', 0.02)},
        'JiT_AdamW_Dec':  {'params': [], 'opt': 'AdamW_JiT', 'muon': False, 'decay': True,  'lr': args.jit_lr},
        'JiT_AdamW_NoDec':{'params': [], 'opt': 'AdamW_JiT', 'muon': False, 'decay': False, 'lr': args.jit_lr},
    }

    if global_rank == 0:
        print("\n" + "="*100)
        print(f"{'PARAMETER NAME':<60} | {'POOL':<15} | {'LR':<10} | {'SIZE'}")
        print("-" * 100)

    for name, param in model_without_ddp.named_parameters():
        if not param.requires_grad:
            continue
        
        is_dy = ('.dy_attn.' in name or '.dy_mlp.' in name)
        
        # 判定 Muon: 必须是矩阵且排除特定层 (1D Scale, Bias, Norm 等)
        is_matrix = param.ndim >= 2
        is_norm = 'norm' in name
        is_scale = '_scale' in name
        is_emb = 'embedding_table' in name
        
        can_muon = is_matrix and not is_norm and not is_scale and not is_emb

        # 判定 Weight Decay: 排除 Bias, Norm, Scale, 各种 Embeddings
        no_decay = any(k in name for k in ['bias', 'norm', '_scale', 'pos_embed', 'posemb'])

        if is_dy:
            if getattr(args, 'use_muon', False) and can_muon:
                pool_key = 'Dy_Muon'
            elif no_decay:
                pool_key = 'Dy_AdamW_NoDec'
            else:
                pool_key = 'Dy_AdamW_Dec'
        else:
            if getattr(args, 'jit_use_muon', False) and can_muon:
                pool_key = 'JiT_Muon'
            elif no_decay:
                pool_key = 'JiT_AdamW_NoDec'
            else:
                pool_key = 'JiT_AdamW_Dec'

        pools[pool_key]['params'].append(param)
        
        if global_rank == 0:
            p_size = f"{param.numel()/1e6:.2f}M"
            lr_str = f"{pools[pool_key]['lr']:.2e}" if pools[pool_key]['lr'] is not None else "None"
            print(f"{name[4:64]:<60} | {pool_key:<15} | {lr_str:<10} | {p_size}")

    # --- 构造优化器实例 ---
    optimizers = []
    adamw_groups = []
    
    # 收集所有的 AdamW 参数组
    for k in ['Dy_AdamW_Dec', 'Dy_AdamW_NoDec', 'JiT_AdamW_Dec', 'JiT_AdamW_NoDec']:
        if len(pools[k]['params']) > 0:
            # 安全降级，防止没分配 lr 时报错
            group_lr = pools[k]['lr'] if pools[k]['lr'] is not None else 1e-4
            weight_decay = args.weight_decay if 'Dec' in k and 'NoDec' not in k else 0.0
            adamw_groups.append({
                'params': pools[k]['params'], 
                'lr': group_lr, 
                'weight_decay': weight_decay
            })
    
    if len(adamw_groups) > 0:
        optimizers.append(torch.optim.AdamW(adamw_groups, betas=(0.9, 0.95)))

    # 收集 Muon 参数组
    if len(pools['Dy_Muon']['params']) > 0:
        optimizers.append(Muon(pools['Dy_Muon']['params'], lr=getattr(args, 'muon_lr', 0.02), momentum=getattr(args, 'muon_momentum', 0.95)))
    if len(pools['JiT_Muon']['params']) > 0:
        optimizers.append(Muon(pools['JiT_Muon']['params'], lr=getattr(args, 'jit_muon_lr', 0.02), momentum=getattr(args, 'muon_momentum', 0.95)))

    # 兜底：如果啥都没有，给个空壳防止下面代码遍历 list 报错
    if not optimizers:
        optimizers.append(torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-4))

    optimizer = optimizers

    if global_rank == 0:
        print("-" * 100)
        print(f"{'OPTIMIZER POOL':<20} | {'COUNT':<10} | {'TOTAL PARAMS':<15} | {'LEARNING RATE'}")
        for k, v in pools.items():
            count = len(v['params'])
            if count > 0:
                total = sum(p.numel() for p in v['params']) / 1e6
                lr_str = f"{v['lr']:.2e}" if v['lr'] is not None else "None"
                print(f"{k:<20} | {count:<10} | {total:>10.2f} M   | {lr_str}")
        print("="*100 + "\n")
    
    # ===============================================
    # Step 4: 加载状态 (Epoch 和 优化器) - 智能匹配版
    # ===============================================
    if global_rank == 0:
        print(f"\n[STEP 4 DEBUG] Checking checkpoint compatibility...")

    if checkpoint_path and os.path.exists(checkpoint_path) and 'checkpoint' in locals():
        if 'epoch' in checkpoint:
            args.start_epoch = checkpoint.get('epoch', 0) + 1
            print(f"✓ Resuming from epoch {args.start_epoch}")
            
        if getattr(args, 'evaluate_gen', False):
            print("! [Evaluation Mode] Skipping optimizer restore to avoid structural conflicts.")
        elif 'optimizer' in checkpoint:
            # 统一转为列表处理
            local_optimizers = optimizer if isinstance(optimizer, list) else [optimizer]
            ckpt_optimizer_states = checkpoint['optimizer'] if isinstance(checkpoint['optimizer'], list) else [checkpoint['optimizer']]
            
            # 为了安全，复制一份快照状态列表
            unused_ckpt_states = list(ckpt_optimizer_states)
            
            print(f"\n>>> [RESUME] Starting Robust Optimizer Matching ({len(local_optimizers)} optimizers)...")

            for i, local_opt in enumerate(local_optimizers):
                # 1. 提取本地优化器的特征 (获取第一个参数组的所有 Key)
                local_keys = set(local_opt.param_groups[0].keys())
                local_type = "Muon" if 'momentum' in local_keys else "AdamW"
                local_groups = len(local_opt.param_groups)
                
                matched_state_idx = -1
                
                # 2. 在快照中寻找特征一致的状态
                for j, state_dict in enumerate(unused_ckpt_states):
                    ckpt_keys = set(state_dict['param_groups'][0].keys())
                    ckpt_type = "Muon" if 'momentum' in ckpt_keys else "AdamW"
                    ckpt_groups = len(state_dict['param_groups'])
                    
                    # 匹配准则：类型(签名)一致 且 参数组数量一致
                    if local_type == ckpt_type and local_groups == ckpt_groups:
                        matched_state_idx = j
                        break
                
                # 3. 执行加载
                if matched_state_idx != -1:
                    state_to_load = unused_ckpt_states.pop(matched_state_idx)
                    local_opt.load_state_dict(state_to_load)
                    print(f"  ✓ Success: Local Opt {i} ({local_type}) matched with Checkpoint State.")
                else:
                    print(f"  [!] CRITICAL WARNING: Local Opt {i} ({local_type}, {local_groups} groups) FOUND NO MATCH!")
                    print(f"      This optimizer will start with FRESH states (Momentum will be reset).")

            print(">>> [RESUME] Optimizer state restoration complete.\n")
        
        del checkpoint
        if global_rank == 0: print("✓ Checkpoint handling complete.\n")
    # ===============================================
    # Evaluation Only Mode
    # ===============================================
    if args.evaluate_gen:
        print("Evaluating checkpoint at {} epoch".format(args.start_epoch))
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            with torch.no_grad():
                evaluate(model_without_ddp, args, 0, batch_size=args.gen_bsz, log_writer=log_writer)
        return

    # ===============================================
    # Training Loop
    # ===============================================
    best_fid = float('inf')
    if 'checkpoint' in locals() and checkpoint is not None:
        best_fid = checkpoint.get('best_fid', float('inf'))
        if global_rank == 0:
            print(f"DEBUG: Resumed best_fid: {best_fid}")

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
                epoch_name="last",
                best_fid=best_fid
            )

            if global_rank == 0 and args.use_wandb and getattr(args, 'wandb_log_model', False):
                checkpoint_path = os.path.join(args.output_dir, "checkpoint-last.pth")
                if os.path.exists(checkpoint_path):
                    wandb.save(checkpoint_path, base_path=args.output_dir, policy="live")
                    print(f">>> Successfully synced {checkpoint_path} to W&B at epoch {epoch}")  

        if epoch % 100 == 0 and epoch > 0:
            misc.save_model(
                args=args,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                epoch=epoch,
                best_fid=best_fid
            )

        # Online evaluation
        if getattr(args, 'online_eval', False) and (epoch % args.eval_freq == 0 or epoch + 1 == args.epochs):
            torch.cuda.empty_cache()
            
            with torch.no_grad():
                current_fid = evaluate(
                    model_without_ddp, args, epoch, 
                    batch_size=args.gen_bsz, log_writer=log_writer
                )
            
            if global_rank == 0:
                if current_fid < best_fid:
                    best_fid = current_fid
                    print(f"\n" + "★"*60)
                    print(f"★ NEW BEST FID REACHED: {best_fid:.4f} at Epoch {epoch}")
                    print("★"*60 + "\n")
                    
                    misc.save_model(
                        args=args, 
                        model_without_ddp=model_without_ddp, 
                        optimizer=optimizer,
                        epoch=epoch, 
                        epoch_name="best", 
                        best_fid=best_fid
                    )
                    
                    if args.use_wandb and wandb.run is not None:
                        best_ckpt_local_path = os.path.join(args.output_dir, "checkpoint-best.pth")
                        if os.path.exists(best_ckpt_local_path):
                            wandb.save(best_ckpt_local_path, base_path=args.output_dir, policy="now")
                        wandb.run.summary["best_fid"] = best_fid

            torch.cuda.empty_cache()

        if misc.is_main_process() and log_writer is not None:
            log_writer.flush()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time:', total_time_str)

    if wandb.run is not None:
        wandb.log({"total_training_time_seconds": int(total_time)})
        wandb.finish()

if __name__ == '__main__':
    args = get_args_parser().parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)