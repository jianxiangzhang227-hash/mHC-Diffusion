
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
from engine_jit_muonv2 import train_one_epoch, evaluate

from denoiser_finetune import Denoiser
import zipfile
import io
from PIL import Image  # 必须添加这个，否则 ZipDataset 里的 Image.open 会报错
from torch.utils.data import Dataset # 你的代码片段里有这个
from muon import Muon

# 添加wandb支持
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Install with: pip install wandb")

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

    parser.add_argument('--use_muon', action='store_true',
                    help='Use Muon optimizer for matrix parameters')
    parser.add_argument('--muon_lr', type=float, default=0.02,
                    help='Learning rate for Muon optimizer')
    parser.add_argument('--muon_momentum', type=float, default=0.95,
                    help='Momentum for Muon optimizer')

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
    parser.add_argument('--use_wandb', action='store_true',
                        help='Use Weights & Biases for logging')
    parser.add_argument('--wandb_project', default='jit-mhcv2-training', type=str,
                        help='W&B project name')
    parser.add_argument('--wandb_entity', default=None, type=str,
                        help='W&B entity (username or team name)')
    parser.add_argument('--wandb_run_name', default=None, type=str,
                        help='W&B run name (auto-generated if not specified)')
    parser.add_argument('--wandb_log_images', action='store_true',
                        help='Log generated images to W&B')
    parser.add_argument('--wandb_log_model', action='store_true',
                        help='Log model checkpoints to W&B as artifacts')
    parser.add_argument('--wandb_id', default=None, type=str, 
                        help='手动指定wandb的运行ID。如果想恢复之前的实验，请传入之前的ID')

    parser.add_argument('--finetune', action='store_true',
                        help='Enable finetune mode (loads base JiT model and trains mHC)')
    parser.add_argument('--pretrained_path', type=str, default='',
                        help='Path to the pretrained base JiT model checkpoint')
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

    # Initialize wandb (only on main process)
    if args.use_wandb and WANDB_AVAILABLE and global_rank == 0:
        if args.wandb_run_name is None:
            args.wandb_run_name = f"{args.model}_bs{args.batch_size * num_tasks}_lr{args.lr if args.lr else args.blr}"
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            id=args.wandb_id,                # 这里指定 ID
            resume="allow",           # 必须配合 allow 才能实现“存在即续传，不存在即新建”
            config=vars(args),
            dir=args.output_dir
        )
        print(f"Initialized W&B run: {wandb.run.name}")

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
    model = Denoiser(args)
    print(f"\n[DEBUG CHECK] Model Finetune Mode: {model.net.finetune_mode}")
    if getattr(args, 'finetune', False) and not model.net.finetune_mode:
        raise RuntimeError("CRITICAL ERROR: Args has --finetune, but Model is running in Standard Mode! Check Denoiser.__init__.")
    model.to(device)

    eff_batch_size = args.batch_size * misc.get_world_size()
    if args.lr is None:  # only base_lr (blr) is specified
        args.lr = args.blr * eff_batch_size / 256

    print("Base lr: {:.2e}".format(args.lr * 256 / eff_batch_size))
    print("Actual lr: {:.2e}".format(args.lr))
    print("Effective batch size: %d" % eff_batch_size)

    # ========================================
    # 【关键顺序修复】
    # 1. 先创建 DDP 包装
    # 2. 然后加载checkpoint（如果需要）
    # 3. 然后冻结参数（finetune模式）
    # 4. 最后创建优化器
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
    # Step 1: 加载预训练权重（优先级最高）
    # ===============================================
    checkpoint_path = os.path.join(args.resume, "checkpoint-last.pth") if args.resume else None
    finetune_mode = getattr(args, 'finetune', False)
    finetune_freeze = False  # 默认不冻结
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        # 1. 断点续训：恢复完整的训练状态（包括优化器状态）
        print("\n" + "="*70)
        if finetune_mode:
            print("[FINETUNE RESUME MODE] Resuming finetune training from checkpoint...")
        else:
            print("[FULL TRAINING RESUME MODE] Resuming full training from checkpoint...")
        
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'], strict=False)

        ema_state_dict1 = checkpoint.get('model_ema1', {})
        ema_state_dict2 = checkpoint.get('model_ema2', {})
        model_without_ddp.ema_params1 = [ema_state_dict1.get(name, param.data).cuda() if isinstance(ema_state_dict1, dict) else param.data.cuda() for name, param in model_without_ddp.named_parameters()]
        model_without_ddp.ema_params2 = [ema_state_dict2.get(name, param.data).cuda() if isinstance(ema_state_dict2, dict) else param.data.cuda() for name, param in model_without_ddp.named_parameters()]
        
        print(f"✓ Resumed model weights from {args.resume}")
        print(f"✓ Restored EMA states")
        print("="*70 + "\n")
        del checkpoint
        
        # 【关键修复】即使在 resume 模式，如果 --finetune 也被设置，必须冻结参数！
        finetune_freeze = finetune_mode

    elif finetune_mode:
        # =================================================================
        # 首次启动微调阶段：加载【预训练骨干】，初始化【待训练 mHC】
        # =================================================================
        print("\n" + "="*70)
        print("[MHC FINETUNE: START]")
        print("Step 1: Loading optimal backbone weights (Identity Source)...")
        
        if not os.path.exists(args.pretrained_path):
            raise ValueError(f"Pretrained backbone path missing: {args.pretrained_path}")
            
        checkpoint = torch.load(args.pretrained_path, map_location='cpu')
        
        # 1. 权重源选择：优先加载 model_ema1 (3.6 FID 的来源)
        if 'model_ema1' in checkpoint:
            state_dict = checkpoint['model_ema1']
            print("✓ Detected 'model_ema1'. Using high-precision weights.")
        else:
            state_dict = checkpoint['model']
            print("! Using standard 'model' weights.")
        
        # 2. 名字对齐：为骨干权重补齐 Denoiser 要求的 'net.' 前缀
        checkpoint_sample_key = list(state_dict.keys())[0]
        model_sample_key = list(model_without_ddp.state_dict().keys())[0]
        if model_sample_key.startswith('net.') and not checkpoint_sample_key.startswith('net.'):
            state_dict = {'net.' + k: v for k, v in state_dict.items()}

        # 3. 严格保护：过滤掉权重文件中任何可能干扰 mHC 初始化的键
        filtered_state_dict = {k: v for k, v in state_dict.items() if '.mhc_attn.' not in k and '.mhc_mlp.' not in k}

        # 4. 执行加载：将 3.6 FID 的基因注入当前模型
        msg = model_without_ddp.load_state_dict(filtered_state_dict, strict=False)
        
        # 5. 核心同步：由于采样函数使用 ema_params1，必须立刻将加载好的权重同步过去
        # 否则你在第 0 步评测时，模型会因为“EMA 还没更新”而跑出随机结果
        model_without_ddp.ema_params1 = [p.data.clone().cuda() for p in model_without_ddp.parameters()]
        model_without_ddp.ema_params2 = [p.data.clone().cuda() for p in model_without_ddp.parameters()]
        
        # 验证：检查 mHC 是否保持了你设定的极端退化值 (如 20.0 或 100.0)
        sample_mhc = model_without_ddp.net.blocks[0].mhc_attn.static_alpha
        print(f"✓ Backbone loaded. mHC Initial Alpha: {sample_mhc.data[0,0].item():.2f} (Identity Check)")
        print(f"✓ EMA buffers synchronized with pretrained backbone.")
        print("="*70 + "\n")
        
        del checkpoint
        # 触发接下来的 Step 2 冻结逻辑，确保只训练 mHC
        finetune_freeze = True

    else:
        # 3. 从头全量训练
        print("\n[Training from scratch - no checkpoint loaded]")
        print("\n[Training from scratch - no checkpoint loaded]")
        finetune_freeze = False

    # Step 2: 冻结参数（微调模式）
    if finetune_freeze:
        print("\n" + "="*70)
        print("[PARAM FREEZING] Freezing base JiT backbone, keeping mHC trainable...")
        frozen_params = 0
        trainable_params = 0
        trained_param_names = []
        
        for name, param in model_without_ddp.named_parameters():
            # 【精确的过滤逻辑】
            # mHC 模块在 JiTBlock 中被命名为 mhc_attn 和 mhc_mlp
            if '.mhc_attn.' in name or '.mhc_mlp.' in name:
                param.requires_grad = True
                trainable_params += param.numel()
                trained_param_names.append(name)
            else:
                param.requires_grad = False
                frozen_params += param.numel()
        
        print(f"✓ Frozen backbone parameters:    {frozen_params / 1e6:.2f} M")
        print(f"✓ Trainable mHC parameters:      {trainable_params / 1e6:.2f} M")
        print("="*70 + "\n")

    # 最后再打印总的可训练参数
    print("Model =", model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {n_params/1e6:.6f}M (freeze enabled: {finetune_freeze})")

    # Log model info to wandb
    if wandb.run is not None:
        wandb.config.update({"n_params_millions": n_params / 1e6, "finetune_mode": finetune_freeze}, allow_val_change=True)

    # Step 3: 创建优化器（必须在冻结参数之后）
    if args.use_muon:
        try:
            from muon import Muon
        except Exception:
            Muon = None

        if Muon is not None:
            print("Using Muon + AdamW mixed optimizer")
            muon_params = []
            adamw_params = []
            for name, param in model_without_ddp.named_parameters():
                if param.requires_grad:  # 只添加requires_grad=True的参数
                    if param.ndim >= 2:  # matrix params -> Muon
                        muon_params.append(param)
                    else:
                        adamw_params.append(param)

            print(f"Muon: {len(muon_params)} matrix params, AdamW: {len(adamw_params)} vector params")

            muon_optimizer = Muon(muon_params, lr=args.muon_lr, momentum=args.muon_momentum)
            adamw_optimizer = torch.optim.AdamW(adamw_params, lr=args.lr, betas=(0.9, 0.95),
                                                weight_decay=args.weight_decay)

            optimizer = [muon_optimizer, adamw_optimizer]
        else:
            print("Muon not available, falling back to AdamW")
            param_groups = misc.add_weight_decay(model_without_ddp, args.weight_decay)
            optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    else:
        param_groups = misc.add_weight_decay(model_without_ddp, args.weight_decay)
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))

    print(optimizer)
    
    # ===============================================
    # Step 4: 加载优化器状态（仅在断点续训时）
    # ===============================================
    if checkpoint_path and os.path.exists(checkpoint_path) and not finetune_freeze:
        # 只在断点续训模式加载优化器
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if 'optimizer' in checkpoint and 'epoch' in checkpoint:
            if isinstance(optimizer, list):
                if isinstance(checkpoint.get('optimizer'), list):
                    for i, opt in enumerate(optimizer):
                        if i < len(checkpoint['optimizer']):
                            opt.load_state_dict(checkpoint['optimizer'][i])
                            print(f"✓ Loaded optimizer {i} state")
            else:
                optimizer.load_state_dict(checkpoint['optimizer'])
                print(f"✓ Loaded optimizer state")
            args.start_epoch = checkpoint.get('epoch', 0) + 1
            print(f"✓ Resuming from epoch {args.start_epoch}")
        del checkpoint
    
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

            if global_rank == 0 and args.use_wandb and args.wandb_log_model:
                # 这里的路径必须和 misc.save_model 保存的路径一致，通常是 checkpoint-last.pth
                checkpoint_path = os.path.join(args.output_dir, "checkpoint-last.pth")
                
                if os.path.exists(checkpoint_path):
                    # 使用 wandb.save 会自动覆盖云端的旧文件，只保留最新的一份
                    # policy="live" 表示文件一更新就上传
                    wandb.save(checkpoint_path, base_path=args.output_dir, policy="live")
                    print(f">>> Successfully synced {checkpoint_path} to W&B at epoch {epoch}")  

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
                evaluate(model_without_ddp, args, epoch, batch_size=args.gen_bsz, log_writer=log_writer)
            torch.cuda.empty_cache()

        if misc.is_main_process() and log_writer is not None:
            log_writer.flush()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time:', total_time_str)

    # Log final training time to wandb
    if wandb.run is not None:
        wandb.log({"total_training_time_seconds": int(total_time)})
        wandb.finish()


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)