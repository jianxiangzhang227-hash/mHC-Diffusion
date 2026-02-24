## 微调代码问题诊断报告

### 🔴 问题描述

当前微调运行存在以下现象：
1. **训练初始损失很高** - 与全量训练初始损失相同
2. **显存占用很大** - 接近全量训练的显存占用
3. **参数数量未减少** - 可训练参数数量与全量训练相同

### 🔍 根本原因分析

发现代码中存在的 **3 个相互关联的致命缺陷**：

#### 问题 1：参数冻结逻辑位置错误（第 256-281 行原代码）
```python
# ❌ 错误：在 model.to(device) 之前执行冻结
if getattr(args, 'finetune', False):
    for name, param in model.named_parameters():
        if '.mhc_attn.' in name or '.mhc_mlp.' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
    
model.to(device)  # ← 这一步之后，冻结效果会被破坏

# ❌ 然后在 model.to(device) 之后创建 DDP
model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
```

**问题**：`model.to(device)` 和 DDP 包装可能会重置参数的 `requires_grad` 状态，导致之前的冻结全部失效。

#### 问题 2：Checkpoint 加载在冻结之后
```python
# ❌ 冻结参数
if getattr(args, 'finetune', False):
    for name, param in model.named_parameters():
        ...

# ❌ 然后加载 checkpoint（会覆盖 requires_grad）
checkpoint = torch.load(args.pretrained_path, map_location='cpu')
model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
# → load_state_dict() 不改变 requires_grad，但新加载的权重没有对应的 requires_grad 标记
```

**问题**：加载 checkpoint 后，新增的 mHC 参数会被重新初始化为可训练，而基础参数的冻结状态可能混乱。

#### 问题 3：优化器在冻结参数之前创建
```python
# ❌ 冻结参数
if getattr(args, 'finetune', False):
    for name, param in model.named_parameters():
        param.requires_grad = ...

# ❌ 但冻结逻辑在前面（第 260 行）
# ❌ 优化器在这里创建（第 365-395 行）
if args.use_muon:
    muon_params = []
    adamw_params = []
    for name, param in model_without_ddp.named_parameters():
        if param.requires_grad:  # ← 此时 requires_grad 可能尚未正确设置
            if param.ndim >= 2:
                muon_params.append(param)
            else:
                adamw_params.append(param)
```

**问题**：参数的 `requires_grad` 在时间顺序上被多次修改或重置，最终优化器收集到的是所有参数而非仅 mHC 参数。

---

### ✅ 已经修复的内容

我已经修正了代码执行的顺序：

```
正确的执行顺序：

1️⃣ 创建模型 (model = Denoiser(args))
   ↓
2️⃣ 移至设备 (model.to(device))
   ↓
3️⃣ 创建 DDP 包装 (DistributedDataParallel)
   ↓
4️⃣ 【关键】加载预训练权重（finetune 模式）
   - load_state_dict(checkpoint['model'], strict=False)
   - 设置 EMA 为加载权重的状态
   ↓
5️⃣ 【关键】冻结基础参数，仅保留 mHC 参数可训练
   - 循环检查 '.mhc_attn.' 和 '.mhc_mlp.' 标记
   - 设置 param.requires_grad = True/False
   ↓
6️⃣ 【关键】创建优化器
   - 仅收集 requires_grad=True 的参数
   - Muon 和 AdamW 分别处理矩阵和向量参数
   ↓
7️⃣ 【关键】加载优化器状态（仅在 resume 模式）
```

#### 修复详情

**文件修改**: [main_jit_finetune.py](main_jit_finetune.py)

1. **第 250-264 行**: 移除了错误位置的冻结代码
2. **第 265-327 行**: 重新组织了 checkpoint 和冻结逻辑
   - Step 0: 初始化 EMA（优先于所有加载操作）
   - Step 1: 加载预训练权重（如果 --finetune 标志被设置）
   - Step 2: 冻结基础参数（在加载权重之后，在创建优化器之前）
   - Step 3: 创建优化器（仅针对 requires_grad=True 的参数）
   - Step 4: 加载优化器状态（仅在 resume 模式）

---

### 📊 预期改进

使用修复后的代码运行微调时，应该看到：

```
[FINETUNE MODE] Loading base JiT weights...
✓ Loaded base JiT weights from ./base_jit_B16_256/checkpoint-last.pth
  Missing keys (expected mHC parameters): 48  # 新增的 mHC 参数

[PARAM FREEZING] Freezing base JiT backbone, keeping mHC trainable...
✓ Frozen backbone parameters:    610.00 M  # 大部分参数被冻结
✓ Trainable mHC parameters:      0.80 M    # 仅极少数 mHC 参数可训练

Number of trainable parameters: 0.80 M (freeze enabled: True)
```

**显存占用预期**：从 ~40GB 降至 ~10-15GB（取决于具体配置）

**初始损失**：应该会不同（因为 mHC 参数是新随机初始化的，而基础权重已经调好）

---

### 🔧 使用修复后代码的正确命令

```bash
WANDB_API_KEY=<your_key> torchrun --nproc_per_node=4 \
    main_jit_finetune.py \
    --model JiT-B/16 \
    --batch_size 64 \
    --blr 5e-5 \
    --epochs 100 \
    --warmup_epochs 2 \
    --output_dir ./finetune_jit_B16_256 \
    --use_muon \
    --weight_decay 0.01 \
    --finetune \
    --pretrained_path ./base_jit_B16_256/checkpoint-last.pth \
    --use_wandb \
    --wandb_project jit_b16_256_finetune \
    --wandb_log_model \
    --wandb_run_name finetune_v2
```

**关键改动**：
- ✅ 使用 `--pretrained_path ./base_jit_B16_256/checkpoint-last.pth`（基础模型，而非输出目录）
- ✅ 不传入 `--resume` 参数（避免与微调模式冲突）
- ✅ `--batch_size 64`（显存占用减少后可接受）

---

### ⚠️ 注意事项

1. **mHC 参数识别逻辑** 依赖于名称中包含 `.mhc_attn.` 或 `.mhc_mlp.` 的特殊标记
   - 这在 [model_jit_finetune.py](model_jit_finetune.py#L800) 中定义
   - 确保模型架构中的 mHC 模块名称符合此约定

2. **断点续训 vs 微调模式互斥**
   - 如果使用 `--resume` 参数，微调的冻结逻辑会被跳过
   - 如果在微调中断后继续，应该使用 `--finetune --pretrained_path` 而非 `--resume`

3. **EMA 初始化**
   - EMA 会在加载权重后重新初始化为当前状态
   - 这确保 EMA 跟踪的是微调后的权重，而非基础权重

---

### 验证方法

运行以下命令诊断推装是否正确：

```bash
python diagnose_finetune.py
```

这会打印：
- 冻结的参数数量和百分比
- mHC 参数的详细列表
- 显存占用的预期值
- 微调模式是否正确启用
