import argparse
import datetime
import numpy as np
import os
import time
from pathlib import Path
import sys
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from util.crop import center_crop_arr
import util.misc as misc

import copy
from engine import train_one_epoch, evaluate

from denoiser import Denoiser
from collections import OrderedDict
from PIL import Image
from torch.utils.data import Dataset
from muon import Muon
from peft import LoraConfig, get_peft_model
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
    parser.add_argument('--num_streams', default=4, type=int,
                        help='Number of residual streams for mHC architecture')
    parser.add_argument('--num_fracs', default=1, type=int, help='Number of fractional channel splits')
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
    parser.add_argument('--full_finetune', action='store_true',
                        help='If true, train all parameters including backbone. If false, only train mHC.')
    parser.add_argument('--pretrained_path', type=str, default='',
                        help='Path to the pretrained base JiT model checkpoint')
    parser.add_argument('--use_checkpoint', action='store_true',
                        help='Enable activation checkpointing to save VRAM')
    parser.add_argument('--fix_hres_identity', action='store_true',
                        help='Force H_res to be a fixed Identity matrix (no cross-stream mixing)')
    parser.add_argument('--train_static_only', action='store_true',
                        help='Only train static mHC parameters (static_alpha/beta).')
    parser.add_argument('--train_dynamic_only', action='store_true',
                        help='Only train dynamic mHC parameters (dynamic_alpha_fn/beta_fn and scales).')

    parser.add_argument('--jit_use_muon', action='store_true', help='Use Muon for JiT backbone')
    parser.add_argument('--jit_blr', type=float, default=None, help='Base learning rate for JiT (AdamW)')
    parser.add_argument('--jit_muon_lr', type=float, default=0.02, help='Learning rate for JiT (Muon)')
    parser.add_argument('--use_long_res', action='store_true', help='Enable DiverseDiT-style long residual connections and train those parameters')
    # LoRA Specific
    parser.add_argument('--use_lora', action='store_true', help='Use LoRA on top of mHC-JiT')
    parser.add_argument('--lora_r', type=int, default=16, help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=32, help='LoRA alpha')
    return parser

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
            id=args.wandb_id,                
            resume="allow",           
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

    train_dir = args.data_path
    print(f"Loading ImageFolder from {train_dir}...")

    dataset_train = datasets.ImageFolder(
        root=train_dir,
        transform=transform_train
    )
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
    model.net.use_checkpoint = args.use_checkpoint
    print(f"\n[DEBUG CHECK] Model Finetune Mode: {model.net.finetune_mode}")
    if getattr(args, 'finetune', False) and not model.net.finetune_mode:
        raise RuntimeError("CRITICAL ERROR: Args has --finetune, but Model is running in Standard Mode! Check Denoiser.__init__.")
    model.to(device)

    eff_batch_size = args.batch_size * misc.get_world_size()
    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256
        
    args.jit_lr = None
    if args.jit_blr is not None:
        args.jit_lr = args.jit_blr * eff_batch_size / 256
    elif (not args.finetune) or args.full_finetune:
        args.jit_lr = args.lr

    print("Base lr: {:.2e}".format(args.lr * 256 / eff_batch_size))
    print("Actual lr: {:.2e}".format(args.lr))
    print("Effective batch size: %d" % eff_batch_size)

    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
    model_without_ddp = model.module

    model_without_ddp.ema_params1 = copy.deepcopy(list(model_without_ddp.parameters()))
    model_without_ddp.ema_params2 = copy.deepcopy(list(model_without_ddp.parameters()))

    checkpoint_path = os.path.join(args.resume, "checkpoint-last.pth") if args.resume else None
    
    finetune_mode = getattr(args, 'finetune', False)
    finetune_freeze = False  
    
    if checkpoint_path and os.path.exists(checkpoint_path):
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
        
        finetune_freeze = finetune_mode

    elif finetune_mode:
        if global_rank == 0: print("[RESUME DEBUG] Match! Entering Condition: Finetune Init (New Start)")
        print("\n" + "!"*30 + " [H-MODEL WEIGHT CHECK] " + "!"*30)
        if not os.path.exists(args.pretrained_path):
            raise ValueError(f"Finetune path missing: {args.pretrained_path}")
            
        checkpoint = torch.load(args.pretrained_path, map_location='cpu')
        raw_state_dict = checkpoint.get('model_ema1', checkpoint.get('model', None))

        def strip_prefix(state_dict, prefix):
            return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state_dict.items()}

        def normalize_state_dict(state_dict, model_keys):
            if len(state_dict) == 0:
                return state_dict
            sample_key = next(iter(state_dict))
            if sample_key.startswith('module.'):
                state_dict = strip_prefix(state_dict, 'module.')
                sample_key = next(iter(state_dict))
            if any(k.startswith('net.') for k in model_keys) and not sample_key.startswith('net.'):
                state_dict = {'net.' + k: v for k, v in state_dict.items()}
            elif not any(k.startswith('net.') for k in model_keys) and sample_key.startswith('net.'):
                state_dict = strip_prefix(state_dict, 'net.')
            return state_dict

        model_keys = list(model_without_ddp.state_dict().keys())
        state_dict = normalize_state_dict(raw_state_dict, model_keys)

        msg = model_without_ddp.load_state_dict(state_dict, strict=False)
        
        backbone_missing = [k for k in msg.missing_keys if '.mhc_' not in k and '.long_res.' not in k]
        
        print(f"✓ Matched keys count: {len(state_dict.keys()) - len(msg.unexpected_keys) if hasattr(msg, 'unexpected_keys') else 'Checked'}")
        print(f"✓ Total Missing keys: {len(msg.missing_keys)}")
        print(f"✓ CRITICAL: Missing Backbone keys: {len(backbone_missing)}")
        
        if len(backbone_missing) > 0:
            print("\n[!!!] THE FOLLOWING BACKBONE LAYERS ARE RANDOM (NOT LOADED):")
            for k in backbone_missing[:10]:
                print(f"    - {k}")
            print(f"    ... and {len(backbone_missing)-10} more.")
            print("\n[ERROR] Your checkpoint does not match the H-Model architecture (Depth/Dim mismatch).")
            print("Please verify if you are loading a JiT-B checkpoint into a JiT-H model.")
            sys.exit(1)

        model_without_ddp.ema_params1 = [p.data.clone().cuda() for p in model_without_ddp.parameters()]
        model_without_ddp.ema_params2 = [p.data.clone().cuda() for p in model_without_ddp.parameters()]
        
        print("✓ H-Model Identity path verified. Backbone 100% loaded.")
        print("!"*70 + "\n")
        finetune_freeze = True

    if getattr(args, 'use_lora', False):
        from peft import LoraConfig, get_peft_model
        print(f"\nInjecting LoRA with rank={args.lora_r}, alpha={args.lora_alpha}...")
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["qkv", "proj", "w12", "w3"],
            lora_dropout=0.0,
            bias="none",
        )
        model_without_ddp.net = get_peft_model(model_without_ddp.net, lora_config)
        if global_rank == 0:
            model_without_ddp.net.print_trainable_parameters()

        model_without_ddp.ema_params1 = [p.data.clone().cuda() for p in model_without_ddp.parameters()]
        model_without_ddp.ema_params2 = [p.data.clone().cuda() for p in model_without_ddp.parameters()]
        print("✓ EMA re-synced after LoRA injection.\n")

    if finetune_freeze:
        ft_static = getattr(args, 'train_static_only', False)
        ft_dynamic = getattr(args, 'train_dynamic_only', False)
        is_full = getattr(args, 'full_finetune', False)

        if ft_static and ft_dynamic:
            print("[WARNING] Both static and dynamic only flags detected. Defaulting to BOTH.")
            ft_static, ft_dynamic = False, False

        print("\n" + "="*70)
        if is_full:
            print("[FULL FINETUNE MODE] All parameters are set to TRAINABLE.")
        else:
            subset_str = "STATIC ONLY" if ft_static else ("DYNAMIC ONLY" if ft_dynamic else "ALL mHC")
            print(f"[PARAM FREEZING] Finetuning Mode: {subset_str}")

        frozen_params = 0
        trainable_params = 0
        trained_param_names = []
        
        for name, param in model_without_ddp.named_parameters():
            if is_full:
                param.requires_grad = True
            else:
                is_mhc = ('.mhc_attn.' in name or '.mhc_mlp.' in name)
                is_long_res = getattr(args, 'use_long_res', False) and '.long_res.' in name
                is_lora = ('lora_A' in name or 'lora_B' in name)

                if is_mhc:
                    is_static_name = ('static_alpha' in name or 'static_beta' in name or 'norm.weight' in name)
                    is_dynamic_name = ('dynamic_alpha_fn' in name or 'dynamic_beta_fn' in name or '_scale' in name)
                    is_condition_name = ('alpha_modulation' in name or 'beta_modulation' in name)
                    
                    if ft_static:
                        param.requires_grad = is_static_name or is_condition_name
                    elif ft_dynamic:
                        param.requires_grad = is_dynamic_name or is_condition_name
                    else:
                        param.requires_grad = True
                elif is_lora or is_long_res:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

            if param.requires_grad:
                trainable_params += param.numel()
                trained_param_names.append(name)
            else:
                frozen_params += param.numel()
        
        print(f"✓ Frozen backbone parameters:    {frozen_params / 1e6:.2f} M")
        print(f"✓ Trainable parameters ({subset_str if not is_full else 'Full'}): {trainable_params / 1e6:.2f} M")
        print("="*70 + "\n")

    if global_rank == 0:
        try:
            sample_mhc_param = model_without_ddp.net.blocks[0].mhc_attn.static_alpha
            num_streams_in_model = sample_mhc_param.shape[0]
            print("\n" + "★"*50)
            print("[mHC ARCHITECTURE CHECK]")
            print(f"-> Target Number of Streams (n) = {num_streams_in_model}")
            print(f"-> Static Alpha Shape: {list(sample_mhc_param.shape)}")
        except Exception as e:
            print(f"\n[WARNING] Could not extract mHC streams info: {e}\n")

    print("Model =", model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {n_params/1e6:.6f}M (freeze enabled: {finetune_freeze})")
    if global_rank == 0:
        try:
            sample_mhc_param = model_without_ddp.net.blocks[0].mhc_attn.static_alpha
            num_streams_in_model = sample_mhc_param.shape[0]
            print("\n" + "★"*50)
            print("[mHC ARCHITECTURE CHECK]")
            print(f"-> Target Number of Streams (n) = {num_streams_in_model}")
            print(f"-> Static Alpha Shape: {list(sample_mhc_param.shape)}")
        except Exception as e:
            print(f"\n[WARNING] Could not extract mHC streams info: {e}\n")

    if wandb.run is not None:
        wandb.config.update({"n_params_millions": n_params / 1e6, "finetune_mode": finetune_freeze}, allow_val_change=True)

    pools = {
        'mHC_Muon':       {'params': [], 'opt': 'Muon_mHC',  'muon': True,  'decay': False, 'lr': args.muon_lr},
        'mHC_AdamW_Dec':  {'params': [], 'opt': 'AdamW_mHC', 'muon': False, 'decay': True,  'lr': args.lr},
        'mHC_AdamW_NoDec':{'params': [], 'opt': 'AdamW_mHC', 'muon': False, 'decay': False, 'lr': args.lr},
        
        'Condition_AdamW_Dec':  {'params': [], 'opt': 'AdamW_Cond', 'muon': False, 'decay': True,  'lr': args.lr},
        'Condition_AdamW_NoDec':{'params': [], 'opt': 'AdamW_Cond', 'muon': False, 'decay': False, 'lr': args.lr},

        'LongRes_AdamW_Dec':  {'params': [], 'opt': 'AdamW_LRC', 'muon': False, 'decay': True,  'lr': args.lr},
        'LongRes_AdamW_NoDec':{'params': [], 'opt': 'AdamW_LRC', 'muon': False, 'decay': False, 'lr': args.lr},

        'LoRA_AdamW_Dec':  {'params': [], 'opt': 'AdamW_LoRA', 'muon': False, 'decay': True,  'lr': args.lr},
        'LoRA_AdamW_NoDec':{'params': [], 'opt': 'AdamW_LoRA', 'muon': False, 'decay': False, 'lr': args.lr},

        'JiT_Muon':       {'params': [], 'opt': 'Muon_JiT',  'muon': True,  'decay': False, 'lr': args.jit_muon_lr},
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
        
        is_mhc = ('.mhc_attn.' in name or '.mhc_mlp.' in name)
        is_condition = is_mhc and ('alpha_modulation' in name or 'beta_modulation' in name)
        is_long_res = getattr(args, 'use_long_res', False) and '.long_res.' in name
        is_lora = ('lora_A' in name or 'lora_B' in name)
        
        is_matrix = param.ndim >= 2
        is_logit_or_gate = any(k in name for k in ['static_alpha', 'static_beta'])
        is_norm = 'norm' in name
        is_emb = 'embedding_table' in name
        
        can_muon = is_matrix and not is_logit_or_gate and not is_norm and not is_emb and not is_condition
        no_decay = any(k in name for k in ['bias', 'norm', '_scale', 'static_alpha', 'static_beta', 'pos_embed', 'posemb', 'lora_B'])

        if is_condition:
            if no_decay:
                pool_key = 'Condition_AdamW_NoDec'
            else:
                pool_key = 'Condition_AdamW_Dec'
        elif is_long_res:
            if no_decay:
                pool_key = 'LongRes_AdamW_NoDec'
            else:
                pool_key = 'LongRes_AdamW_Dec'
        elif is_mhc:
            if args.use_muon and can_muon:
                pool_key = 'mHC_Muon'
            elif no_decay:
                pool_key = 'mHC_AdamW_NoDec'
            else:
                pool_key = 'mHC_AdamW_Dec'
        elif is_lora:
            if no_decay:
                pool_key = 'LoRA_AdamW_NoDec'
            else:
                pool_key = 'LoRA_AdamW_Dec'
        else:
            if args.jit_use_muon and can_muon:
                pool_key = 'JiT_Muon'
            elif no_decay:
                pool_key = 'JiT_AdamW_NoDec'
            else:
                pool_key = 'JiT_AdamW_Dec'

        pools[pool_key]['params'].append(param)
        
        if global_rank == 0:
            p_size = f"{param.numel()/1e6:.2f}M"
            print(f"{name[4:64]:<60} | {pool_key:<15} | {pools[pool_key]['lr']:.2e} | {p_size}")

    optimizers = []

    adamw_groups = [
        {'params': pools['mHC_AdamW_Dec']['params'],   'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': pools['mHC_AdamW_NoDec']['params'], 'lr': args.lr, 'weight_decay': 0.0},
        
        {'params': pools['Condition_AdamW_Dec']['params'],   'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': pools['Condition_AdamW_NoDec']['params'], 'lr': args.lr, 'weight_decay': 0.0},
        {'params': pools['LongRes_AdamW_Dec']['params'],   'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': pools['LongRes_AdamW_NoDec']['params'], 'lr': args.lr, 'weight_decay': 0.0},

        {'params': pools['LoRA_AdamW_Dec']['params'],  'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': pools['LoRA_AdamW_NoDec']['params'],'lr': args.lr, 'weight_decay': 0.0},
    ]
    if len(pools['JiT_AdamW_Dec']['params']) + len(pools['JiT_AdamW_NoDec']['params']) > 0:
        adamw_groups.extend([
            {'params': pools['JiT_AdamW_Dec']['params'],   'lr': args.jit_lr, 'weight_decay': args.weight_decay},
            {'params': pools['JiT_AdamW_NoDec']['params'], 'lr': args.jit_lr, 'weight_decay': 0.0},
        ])
    
    if any(len(g['params']) > 0 for g in adamw_groups):
        optimizers.append(torch.optim.AdamW(adamw_groups, betas=(0.9, 0.95)))

    if len(pools['mHC_Muon']['params']) > 0:
        optimizers.append(Muon(pools['mHC_Muon']['params'], lr=args.muon_lr, momentum=args.muon_momentum))

    if len(pools['JiT_Muon']['params']) > 0:
        optimizers.append(Muon(pools['JiT_Muon']['params'], lr=args.jit_muon_lr, momentum=args.muon_momentum))

    optimizer = optimizers

    if global_rank == 0:
        print("-" * 100)
        print(f"{'OPTIMIZER POOL':<20} | {'COUNT':<10} | {'TOTAL PARAMS':<15} | {'LEARNING RATE'}")
        for k, v in pools.items():
            count = len(v['params'])
            total = sum(p.numel() for p in v['params']) / 1e6
            if count > 0:
                print(f"{k:<20} | {count:<10} | {total:>10.2f} M   | {v['lr']:.2e}")
        print("="*100 + "\n")
    
    if global_rank == 0:
        has_checkpoint_obj = 'checkpoint' in locals()
        print(f"\n[STEP 4 DEBUG] Checking checkpoint compatibility...")

    if checkpoint_path and os.path.exists(checkpoint_path) and 'checkpoint' in locals():
        if 'epoch' in checkpoint:
            args.start_epoch = checkpoint.get('epoch', 0) + 1
            print(f"✓ Resuming from epoch {args.start_epoch}")
            
        if getattr(args, 'evaluate_gen', False):
            print("! [Evaluation Mode] Skipping optimizer restore to avoid structural conflicts.")
        elif 'optimizer' in checkpoint:
            local_optimizers = optimizer if isinstance(optimizer, list) else [optimizer]
            ckpt_optimizer_states = checkpoint['optimizer'] if isinstance(checkpoint['optimizer'] , list) else [checkpoint['optimizer']]
            
            print(f"Attempting to match {len(local_optimizers)} local optimizers with {len(ckpt_optimizer_states)} states from checkpoint...")

            for i, local_opt in enumerate(local_optimizers):
                local_group_count = len(local_opt.param_groups)
                matched = False
                
                for state_idx, state_dict in enumerate(ckpt_optimizer_states):
                    ckpt_group_count = len(state_dict['param_groups'])
                    
                    if local_group_count == ckpt_group_count:
                        try:
                            local_opt.load_state_dict(state_dict)
                            print(f"  ✓ Matched & Loaded: Local Opt {i} <-> Ckpt State {state_idx} (Groups: {local_group_count})")
                            matched = True
                            break 
                        except Exception as e:
                            continue 

                if not matched:
                    print(f"  ! Warning: Could not find a matching state for Local Opt {i} (Groups: {local_group_count}). Starting fresh.")
        
        del checkpoint
        if global_rank == 0: print("✓ Checkpoint handling complete.\n")
    
    if args.evaluate_gen:
        print("Evaluating checkpoint at {} epoch".format(args.start_epoch))
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            with torch.no_grad():
                evaluate(model_without_ddp, args, 0, batch_size=args.gen_bsz, log_writer=log_writer)
        return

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
        if epoch % args.save_last_freq == 0 or epoch + 1 == args.epochs:
            misc.save_model(
                args=args,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                epoch=epoch,
                epoch_name="last",
                best_fid=best_fid  
            )

            if global_rank == 0 and args.use_wandb and args.wandb_log_model:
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

        if args.online_eval and (epoch % args.eval_freq == 0 or epoch + 1 == args.epochs):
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
                    print(f"★ Saving best checkpoint...")
                    print("★"*60 + "\n")
                    
                    # 调用你改好的 save_model
                    # 注意：确保你的 save_model 现在接受 best_fid 作为一个参数，或者它能从上下文读取
                    misc.save_model(
                        args=args, 
                        model_without_ddp=model_without_ddp, 
                        optimizer=optimizer,
                        epoch=epoch, 
                        epoch_name="best", # 强制保存为 checkpoint-best.pth
                        best_fid=best_fid   # 传入当前的最佳 FID
                    )
                    # 2. 【关键新增】：同步最佳权重到 WandB 云端
                    if args.use_wandb and wandb.run is not None:
                        # 构造本地文件路径（确保与 save_model 逻辑一致）
                        best_ckpt_local_path = os.path.join(args.output_dir, "checkpoint-best.pth")
                        
                        if os.path.exists(best_ckpt_local_path):
                            # 使用 wandb.save 上传
                            # base_path 设置为 output_dir 可以让云端目录结构更整洁
                            # policy="now" 表示立即开始上传，不等待训练结束
                            wandb.save(best_ckpt_local_path, base_path=args.output_dir, policy="now")
                            print(f">>> [WANDB] Successfully synced best model to cloud: {best_ckpt_local_path}")
                    # 同步到 WandB 的汇总面板，方便直观查看
                    if wandb.run is not None:
                        wandb.run.summary["best_fid"] = best_fid
            # ------------------------------------------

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