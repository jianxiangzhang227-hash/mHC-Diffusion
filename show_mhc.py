import torch
import torch.nn.functional as F
import wandb
import os
import io
from PIL import Image, ImageDraw

# ==========================================
# 1. 核心算法 (完全复制自你的 model 代码)
# ==========================================
def l1norm(t, dim):
    return F.normalize(t, p = 1, dim = dim)

def sinkhorn_knopps(log_alpha, iters = 20):
    if iters <= 0:
        return log_alpha
    # 注意：输入 log_alpha 期望是 [..., S, S]
    dtype = log_alpha.dtype
    log_alpha = log_alpha.float()
    log_alpha = log_alpha - log_alpha.amax(dim = -2, keepdim = True).detach()
    alpha = log_alpha.exp()
    for _ in range(iters):
        alpha = l1norm(alpha, dim = -2)
        alpha = l1norm(alpha, dim = -1)
    return alpha.to(dtype)

# ==========================================
# 2. 配置与下载
# ==========================================


LOCAL_NAME = "finetune_jit_B16_256_n4_hres_i/checkpoint-last.pth"


# ==========================================
# 3. 权重解析
# ==========================================
ckpt = torch.load(LOCAL_NAME, map_location='cpu')
# 优先取 EMA1 (3.38 FID 权重)
state_dict = ckpt.get('model_ema1', ckpt['model'])

# 自动探测层数
layer_count = 0
while f"net.blocks.{layer_count}.mhc_attn.static_alpha" in state_dict:
    layer_count += 1
print(f"检测到模型层数: {layer_count}")

# 获取流数 n (基于 static_alpha 的第一维)
sample_alpha = state_dict["net.blocks.0.mhc_attn.static_alpha"]
n = sample_alpha.shape[0]

# ==========================================
# 4. PIL 绘图逻辑
# ==========================================
cell_size = 45
gap_w = 60
gap_h = 15
img_w = (n + n + 1) * cell_size + gap_w * 3 + 120
img_h = (n * cell_size + gap_h) * layer_count + 100

canvas = Image.new('RGB', (img_w, img_h), (255, 255, 255))
draw = ImageDraw.Draw(canvas)

print("正在执行 Sinkhorn 变换并绘制矩阵图...")

for i in range(layer_count):
    y_off = i * (n * cell_size + gap_h) + 60
    
    # 1. 提取原始权重
    alpha_raw = state_dict[f"net.blocks.{i}.mhc_attn.static_alpha"]
    beta_raw = state_dict[f"net.blocks.{i}.mhc_attn.static_beta"]

    # --- H_pre (读入) ---
    # 【修改点】强制转换为 bfloat16 后再做 sigmoid
    h_pre_bf16 = torch.sigmoid(alpha_raw[:, :1].to(torch.bfloat16))
    h_pre = h_pre_bf16.float().numpy() # 转回 float 仅为了 PIL 绘图方便
    
    x_start = 40
    for r in range(n):
        v = float(h_pre[r, 0])
        color = (255 - int(v*255), 255 - int(v*100), 255)
        draw.rectangle([x_start, y_off+r*cell_size, x_start+cell_size, y_off+(r+1)*cell_size], fill=color, outline=(200,200,200))
        draw.text((x_start+8, y_off+r*cell_size+15), f"{v:.4f}", fill=(0,0,0))

    # --- H_res (流混合) ---
    # 【修改点】Sinkhorn 的输入也需要是 bfloat16
    h_res_logits_bf16 = alpha_raw[:, 1:].to(torch.bfloat16)
    # 这里的 sinkhorn_knopps 内部会自动处理运算
    h_res_bf16 = sinkhorn_knopps(h_res_logits_bf16.unsqueeze(0), iters=20).squeeze(0)
    h_res = h_res_bf16.float().numpy()
    
    x_start = 40 + cell_size + gap_w
    for r in range(n):
        for c in range(n):
            v = float(h_res[r, c])
            color = (255 - int(v*255), 255, 255 - int(v*255))
            x0, y0 = x_start + c*cell_size, y_off + r*cell_size
            draw.rectangle([x0, y0, x0+cell_size, y0+cell_size], fill=color, outline=(200,200,200))
            t_color = (255,255,255) if v > 0.6 else (0,0,0)
            draw.text((x0+8, y0+15), f"{v:.4f}", fill=t_color)

    # --- H_post (写回) ---
    # 【关键修改点】将 beta 转换为 bfloat16，模拟 autocast 环境
    h_post_bf16 = torch.sigmoid(beta_raw.to(torch.bfloat16)) * 2
    h_post = h_post_bf16.float().numpy()
    
    x_start = 40 + cell_size + gap_w + n*cell_size + gap_w
    for r in range(n):
        v = float(h_post[r, 0]) if h_post.ndim > 1 else float(h_post[r])
        color = (255, 255 - int(v*150), 255 - int(v*150))
        x0, y0 = x_start, y_off + r*cell_size
        draw.rectangle([x0, y0, x0+cell_size, y0+cell_size], fill=color, outline=(200,200,200))
        # 此时输出的 v 应该会从 0.27 变回你图中看到的 0.26
        draw.text((x0+8, y0+15), f"{v:.4f}", fill=(0,0,0))

# 绘制表头
header_y = 20
draw.text((40, header_y), "H_pre (Read)", fill=(0,0,255))
draw.text((40 + cell_size + gap_w, header_y), "H_res (Mixing)", fill=(0,150,0))
draw.text((40 + cell_size + gap_w + n*cell_size + gap_w, header_y), "H_post (Write)", fill=(255,0,0))

# 保存图片
output_path = "mhc_weights_analysis-n4-lo-froz.png"
canvas.save(output_path)
print(f"\n可视化完成！图片已保存至: {os.path.abspath(output_path)}")