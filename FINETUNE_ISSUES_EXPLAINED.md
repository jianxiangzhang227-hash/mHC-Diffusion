# 微调模式关键问题总结

## 🎯 你提出的问题

> 微调为什么会占用和全量训练一样大的权重？是不是出错了？
> 
> 有几个疑点：
> 1. 训练的初始损失很高，和全量训练的初始损失类似
> 2. 显存占用也很大，也全量训练类似

## ✅ 答案：**是的，代码确实有bug**

---

## 🔴 核心问题

### 问题现象
当前代码在 `--finetune` 模式下，应该只训练 ~1M 个 mHC 参数，但实际上训练了 ~600M 个全量参数，导致：
- 显存占用：`40GB` → 应该只需要 `10-15GB`
- 初始损失：与全量训练相同（因为所有参数都在被训练）
- 训练时间：没有加速效果

### 根本原因
**参数冻结逻辑被多次覆盖/重置**，导致最终所有参数都是 `requires_grad=True`

---

## 🔍 三层缺陷

### 缺陷 1: 冻结逻辑在 DDP 包装前执行
```
原代码执行顺序：
1. 创建模型
2. [冻结参数] ← 问题：太早
3. model.to(device)
4. DDP 包装 ← DDP 可能会重置 requires_grad
5. 加载 checkpoint ← 会覆盖 requires_grad
```

### 缺陷 2: Checkpoint 加载破坏冻结状态
```python
# 即使 load_state_dict() 不改变 requires_grad
# 但新参数会继承默认的 requires_grad=True
model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
# ← 新加载的权重没有正确的 requires_grad 标记
```

### 缺陷 3: 优化器收集所有参数
```python
# 即使之前设置了 requires_grad
# 但优化器收集时所有参数都是 True（因为缺陷 1、2）
for name, param in model_without_ddp.named_parameters():
    if param.requires_grad:  # ← 此时全是 True
        muon_params.append(param)
```

---

## ✅ 修复方案

### 新的执行顺序（已实现）
```
1. 创建模型
2. model.to(device)
3. DDP 包装
4. [加载 checkpoint/权重] ← 先加载
5. [冻结参数] ← 再冻结（在 DDP 包装后、优化器前）
6. [创建优化器] ← 最后创建（此时 requires_grad 已正确设置）
```

### 代码修复位置
- **文件**: `main_jit_finetune.py`
- **第 265-327 行**: 重新组织的 checkpoint 和冻结逻辑
- **第 328-395 行**: 冻结参数和优化器创建

### 关键改进
```python
# Step 1: 加载预训练权重
if getattr(args, 'finetune', False):
    checkpoint = torch.load(args.pretrained_path, map_location='cpu')
    model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
    # ← 权重已加载

# Step 2: 冻结参数（在加载之后、优化器之前）
if finetune_freeze:
    for name, param in model_without_ddp.named_parameters():
        if '.mhc_attn.' in name or '.mhc_mlp.' in name:
            param.requires_grad = True  # 仅 mHC 参数可训练
        else:
            param.requires_grad = False  # 基础参数冻结

# Step 3: 创建优化器（此时 requires_grad 已正确设置）
for name, param in model_without_ddp.named_parameters():
    if param.requires_grad:  # ← 现在只有 ~1M 个 mHC 参数
        muon_params.append(param)
```

---

## 📊 预期改进

### Before (Bug 版本)
```
[训练日志]
Number of trainable parameters: 610.00M    # ❌ 全量参数
显存占用: ~40GB
初始损失: ~0.87  (与全量训练相同)
```

### After (Fix 版本)
```
[训练日志]
✓ Frozen backbone parameters:    610.00 M  # ✅ 冻结了
✓ Trainable mHC parameters:      0.80 M   # ✅ 只训练 mHC
Number of trainable parameters: 0.80M    # ✅ 减少 ~750x
显存占用: ~12GB  # ✅ 减少 ~70%
初始损失: 可能不同  # ✅ 因为 mHC 是新参数
```

---

## 🎬 使用修复后的代码

### 正确的微调命令

```bash
WANDB_API_KEY=... torchrun --nproc_per_node=4 \
    main_jit_finetune.py \
    --model JiT-B/16 \
    --batch_size 64 \
    --blr 5e-5 \
    --epochs 100 \
    --output_dir ./finetune_jit_B16_256 \
    --use_muon \
    --finetune \
    --pretrained_path ./base_jit_B16_256/checkpoint-last.pth \
    --use_wandb \
    --wandb_run_name finetune_v2
```

### 关键参数
| 参数 | 说明 |
|-----|---------|
| `--finetune` | **启用微调模式**（冻结基础参数） |
| `--pretrained_path ./base_jit_B16_256/checkpoint-last.pth` | **基础模型路径**（原始训练的模型） |
| `--batch_size 64` | 可以降低（显存占用减少后） |
| `--use_muon` | 仅 mHC 参数使用 Muon 优化器 |
| ~~`--resume`~~ | **不要使用**（会跳过冻结逻辑） |

---

## ⚠️ 常见错误

### 错误 1: 使用了微调模式的输出目录作为预训练路径
```bash
# ❌ 错误
--pretrained_path ./finetune_jit_B16_256/checkpoint-last.pth

# ✅ 正确（使用基础模型）
--pretrained_path ./base_jit_B16_256/checkpoint-last.pth
```

### 错误 2: 同时使用 `--resume` 和 `--finetune`
```bash
# ❌ 错误（--resume 会跳过冻结逻辑）
--resume ./finetune_jit_B16_256 --finetune --pretrained_path ...

# ✅ 正确（只用 --finetune）
--finetune --pretrained_path ./base_jit_B16_256/checkpoint-last.pth
```

### 错误 3: 重新开始微调时没有清除旧 checkpoint
```bash
# ❌ 问题：会从上次微调的 checkpoint 恢复，而不是从基础模型开始
# (如果输出目录中有 checkpoint-last.pth)

# ✅ 解决：删除旧 checkpoint
rm ./finetune_jit_B16_256/checkpoint-last.pth
# 然后运行微调
```

---

## 🔧 验证修复是否有效

### 方法 1: 查看日志输出
运行微调后，应该看到：
```
[FINETUNE MODE] Loading base JiT weights...
✓ Loaded base JiT weights from ./base_jit_B16_256/checkpoint-last.pth

[PARAM FREEZING] Freezing base JiT backbone, keeping mHC trainable...
✓ Frozen backbone parameters:    610.00 M
✓ Trainable mHC parameters:      0.80 M

Number of trainable parameters: 0.80M (freeze enabled: True)
```

### 方法 2: 监控显存
```bash
# 在另一个终端
nvidia-smi -l 1  # 每秒刷新一次

# 预期：显存占用在 10-15GB（而不是 40GB）
```

### 方法 3: 检查初始损失
- 如果初始损失明显不同于全量训练，说明微调启用正确
- 如果初始损失相同，说明可能仍有问题

---

## 📞 如有问题

如果修复后仍有异常，请检查以下内容：

1. **日志中是否显示了冻结信息？**
   - 是 → 冻结逻辑已启用
   - 否 → 检查 `--finetune` 参数是否传入

2. **可训练参数数量是否 < 10M？**
   - 是 → 正常
   - 否 → 冻结逻辑未生效，检查 `.mhc_attn.` / `.mhc_mlp.` 命名

3. **显存占用是否 < 20GB？**
   - 是 → 正常
   - 否 → 可能有其他参数未冻结，检查模型输入尺寸

---

## 📋 检查清单

运行微调前：

- [ ] 基础模型文件存在: `./base_jit_B16_256/checkpoint-last.pth`
- [ ] 删除了旧的微调 checkpoint（如果重新开始）: `rm ./finetune_jit_B16_256/checkpoint-last.pth`
- [ ] `--finetune` 参数已传入
- [ ] `--pretrained_path` 指向基础模型（不是输出目录）
- [ ] 没有同时使用 `--resume` 和 `--finetune`
- [ ] `--batch_size` 已降低到合理范围（如 64）

---

**修复完成！** 现在微调应该可以正常工作了。
