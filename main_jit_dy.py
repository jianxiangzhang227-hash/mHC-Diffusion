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
    # --- 新增：加载预训练权重的路径 ---
    parser.add_argument('--finetune', action='store_true',
                        help='Enable fine-tuning mode (only train dynamic controllers)')
    parser.add_argument('--pretrained_path', default='', type=str,
                        help='Path to the pre-trained backbone checkpoint')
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
    model = Denoiser(args)

    print("Model =", model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Number of trainable parameters: {:.6f}M".format(n_params / 1e6))

    model.to(device)

    eff_batch_size = args.batch_size * misc.get_world_size()
    if args.lr is None:  # only base_lr (blr) is specified
        args.lr = args.blr * eff_batch_size / 256

    print("Base lr: {:.2e}".format(args.lr * 256 / eff_batch_size))
    print("Actual lr: {:.2e}".format(args.lr))
    print("Effective batch size: %d" % eff_batch_size)

    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
    model_without_ddp = model.module

    # Set up optimizer with weight decay adjustment for bias and norm layers
    best_fid = float('inf')
    # =================================================================
    # Step 1: 确定加载优先级与初步加载
    # =================================================================
    checkpoint_path = os.path.join(args.resume, "checkpoint-last.pth") if args.resume else None
    should_freeze = False
    
    # 情况 A: 断点续传 (Resume) - 优先级最高
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Resuming from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 自动处理可能存在的模型 Key 前缀不匹配
        model_without_ddp.load_state_dict(checkpoint['model'])
        
        # 恢复 EMA 状态 (带安全检查)
        ema_s1 = checkpoint['model_ema1']
        ema_s2 = checkpoint['model_ema2']
        # 这里的 zip 逻辑比列表索引更稳健，确保名值对齐
        model_without_ddp.ema_params1 = [ema_s1[n].cuda() if n in ema_s1 else p.data.clone().cuda() 
                                         for n, p in model_without_ddp.named_parameters()]
        model_without_ddp.ema_params2 = [ema_s2[n].cuda() if n in ema_s2 else p.data.clone().cuda() 
                                         for n, p in model_without_ddp.named_parameters()]
        
        if args.finetune:
            should_freeze = True
            
    # 情况 B: 开启全新的微调 (Finetune Init)
    elif args.finetune:
        print(f"\n" + "!"*20 + " [DEBUG: WEIGHT LOADING] " + "!"*20)
        if not os.path.exists(args.pretrained_path):
            raise ValueError(f"Pretrained path missing: {args.pretrained_path}")
            
        checkpoint = torch.load(args.pretrained_path, map_location='cpu')
        raw_state_dict = checkpoint.get('model', checkpoint.get('model_ema1'))

        # --- Debug 日志 1: 查看权重文件里的 Key 长什么样 ---
        ckpt_keys = list(raw_state_dict.keys())
        print(f"Checkpoint First 3 Keys: {ckpt_keys[:3]}")

        # --- Debug 日志 2: 查看当前内存模型里的 Key 长什么样 ---
        model_keys = list(model_without_ddp.state_dict().keys())
        print(f"Model First 3 Keys:      {model_keys[:3]}")

        # 执行加载
        msg = model_without_ddp.load_state_dict(raw_state_dict, strict=False)
        
        # --- Debug 日志 3: 分析加载结果 ---
        # 找出那些 既不是新加的 ctrl_，又没有被加载上的 骨干参数
        backbone_missing = [k for k in msg.missing_keys if "ctrl_" not in k]
        
        print(f"Total Missing Keys: {len(msg.missing_keys)}")
        print(f"CRITICAL: Backbone parameters NOT loaded: {len(backbone_missing)}")
        
        if len(backbone_missing) > 0:
            print(f"Example of failed backbone key: '{backbone_missing[0]}'")
            print("FAILED: Pretrained weights were NOT injected into the backbone.")
        else:
            print("SUCCESS: All backbone weights matched and loaded.")
        print("!"*60 + "\n")

        # 保持后续逻辑不变...
        model_without_ddp.ema_params1 = [p.data.clone().cuda() for p in model_without_ddp.parameters()]
        model_without_ddp.ema_params2 = [p.data.clone().cuda() for p in model_without_ddp.parameters()]
        should_freeze = True
        
    # 情况 C: 从头开始训练
    else:
        print("Training from scratch.")
        model_without_ddp.ema_params1 = [p.data.clone().cuda() for p in model_without_ddp.parameters()]
        model_without_ddp.ema_params2 = [p.data.clone().cuda() for p in model_without_ddp.parameters()]

    # =================================================================
    # Step 2: 执行冻结策略 (只解冻动态分支)
    # =================================================================
    if should_freeze:
        model_without_ddp.requires_grad_(False)
        for name, param in model_without_ddp.named_parameters():
            # 匹配你 model_jit.py 中新定义的控制器名称
            if "ctrl_attn" in name or "ctrl_mlp" in name:
                param.requires_grad = True
        
        if global_rank == 0:
            trained = [n for n, p in model_without_ddp.named_parameters() if p.requires_grad]
            print(f"✓ Finetune setup: Backbone frozen. Trainable layers: {len(trained)}")
            print(f"✓ Total trainable parameters: {sum(p.numel() for p in model_without_ddp.parameters() if p.requires_grad)/1e6:.2f} M")

    # =================================================================
    # Step 3: 创建优化器 (必须在 requires_grad 设置之后)
    # =================================================================
    # add_weight_decay 内部会过滤 requires_grad=True 的参数
    param_groups = misc.add_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))

    # =================================================================
    # Step 4: 恢复运行状态 (仅限 Resume 情况)
    # =================================================================
    if checkpoint_path and os.path.exists(checkpoint_path) and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        args.start_epoch = checkpoint['epoch'] + 1
        if 'best_fid' in checkpoint:
            best_fid = checkpoint['best_fid']
        print(f"✓ Optimizer state, Epoch ({args.start_epoch}), and Best_FID ({best_fid:.4f}) restored.")
    
    if 'checkpoint' in locals():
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