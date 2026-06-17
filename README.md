## Just image Transformer (JiT) for Pixel-space Diffusion
*(with mHC & DiverseDiT Long Residual Connections extensions)*

[![arXiv](https://img.shields.io/badge/arXiv%20paper-2511.13720-b31b1b.svg)](https://arxiv.org/abs/2511.13720)&nbsp;

<p align="center">
  <img src="demo/visual.jpg" width="100%">
</p>

This repository builds upon the PyTorch/GPU re-implementation of the paper [Back to Basics: Let Denoising Generative Models Denoise](https://arxiv.org/abs/2511.13720) (JiT), extending it with Manifold-Constrained Hyper-Connections (mHC) and Long Residual Connections (LRC) for advanced fine-tuning and diverse representation learning.

### Dataset
Download [ImageNet](http://image-net.org/download) dataset, and place it in your `IMAGENET_PATH`.

### Installation

First, clone the code and enter the directory:
```bash
git clone https://github.com/jianxiangzhang227-hash/jit_mhc.git
cd jit_mhc
```

Create and activate the base conda environment:
```bash
conda env create -f environment.yaml
conda activate jit
```

Next, if you get `undefined symbol: iJIT_NotifyEvent` when importing `torch`, fix it by reinstalling torch:
```bash
pip uninstall torch
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

### Pretrained Models (JiT Weights)

Our extensions are built on top of the original JiT model. You will need to download the official **JiT Pretrained Weights** before fine-tuning:
1. Visit the original JiT repository: [LTH14/JiT](https://github.com/LTH14/JiT)
2. Download the desired checkpoint (e.g., `JiT-B/16` or `JiT-H/16`) from their releases or provided links.
3. Place the downloaded `.pth` files in your desired directory and point the `--pretrained_path` argument to it during fine-tuning.

### Usage Examples

We provide one-click runnable command examples below. Please remember to adjust paths like `--pretrained_path` and `--output_dir` to your own local directories.

#### 1. Fine-tuning with mHC and Long Residuals
This is the recommended command for fine-tuning an existing JiT model using mHC modules and Long Residual Connections (`--use_long_res`).
```bash
torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
main.py \
--model JiT-B/16 \
--proj_dropout 0.0 \
--P_mean -0.8 --P_std 0.8 \
--img_size 256 --noise_scale 1.0 \
--batch_size 64 --blr 2e-4 \
--use_muon --muon_lr 0.01 \
--epochs 100 --warmup_epochs 2 \
--gen_bsz 64 --num_images 50000 \
--cfg 3.0 --interval_min 0.1 --interval_max 1.0 \
--output_dir /path/to/your/output_dir \
--online_eval --eval_freq 2 \
--finetune \
--pretrained_path /path/to/your/checkpoint-last-b-16.pth \
--data_path /path/to/your/imagenet/train \
--save_last_freq 1 --num_workers 4 \
--use_long_res
```

#### 2. Training from Scratch
If you want to train the model from scratch (without `--finetune`), you can drop the pretrained path and finetune flags:
```bash
torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
main.py \
--model JiT-B/16 \
--proj_dropout 0.0 \
--P_mean -0.8 --P_std 0.8 \
--img_size 256 --noise_scale 1.0 \
--batch_size 128 --blr 5e-5 \
--epochs 600 --warmup_epochs 5 \
--gen_bsz 128 --num_images 50000 \
--cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
--output_dir /path/to/your/output_dir \
--data_path /path/to/your/imagenet/train \
--online_eval --eval_freq 10 \
--num_workers 4 \
--use_long_res
```

#### 3. Evaluation
To evaluate a trained checkpoint (e.g., calculating FID):
```bash
torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
main.py \
--model JiT-B/16 \
--img_size 256 --noise_scale 1.0 \
--gen_bsz 256 --num_images 50000 \
--cfg 3.0 --interval_min 0.1 --interval_max 1.0 \
--resume /path/to/your/checkpoint_directory \
--data_path /path/to/imagenet \
--use_long_res \
--evaluate_gen
```

### Acknowledgements

We thank Google TPU Research Cloud (TRC) for granting us access to TPUs, and the MIT ORCD Seed Fund Grants for supporting GPU resources.
Original JiT implementation: [Tianhong Li and Kaiming He](https://arxiv.org/abs/2511.13720).
