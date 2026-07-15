import math


def adjust_learning_rate(optimizer, epoch, args):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if epoch < args.warmup_epochs:
        scale = epoch / args.warmup_epochs 
    else:
        if args.lr_schedule == "constant":
            scale = 1.0
        elif args.lr_schedule == "cosine":
            scale = args.min_lr / args.lr + (1.0 - args.min_lr / args.lr) * 0.5 * \
                (1. + math.cos(math.pi * (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)))
        else:
            raise NotImplementedError
            
    for param_group in optimizer.param_groups:
        # 获取该参数组专属的 base_lr (如果是 Muon，它就是 muon_lr；如果是 AdamW，它就是 lr)
        base_lr = param_group.get('base_lr', args.lr)
        
        if "lr_scale" in param_group:
            param_group["lr"] = base_lr * scale * param_group["lr_scale"]
        else:
            param_group["lr"] = base_lr * scale
            
    return args.lr * scale
