## Just image Transformer (JiT) for Pixel-space Diffusion
*(with mHC & DiverseDiT Long Residual Connections extensions)*

[![arXiv](https://img.shields.io/badge/arXiv%20paper-2511.13720-b31b1b.svg)](https://arxiv.org/abs/2511.13720)&nbsp;


This repository builds upon the PyTorch/GPU re-implementation of the paper [Back to Basics: Let Denoising Generative Models Denoise](https://arxiv.org/abs/2511.13720) (JiT), extending it with Manifold-Constrained Hyper-Connections (mHC) and Long Residual Connections (LRC) for advanced fine-tuning and diverse representation learning.

### Dataset
Download [ImageNet](http://image-net.org/download) and pass its training directory directly through `--data_path`. Use ImageFolder layout: `/path/to/imagenet/train/<class_name>/<image_file>`. The current entrypoint also constructs this dataset during evaluation, so evaluation requires a valid data directory.

### Installation

First, clone the code and enter the directory:
```bash
git clone https://github.com/jianxiangzhang227-hash/mHC-Diffusion.git
cd mHC-Diffusion
```

Use Linux with NVIDIA GPUs and a CUDA 12.4-compatible driver (distributed training uses NCCL). Create and activate the base conda environment:
```bash
conda env create -f environment.yaml
conda activate mhc_jit
python -m pip check
```

The existing Python 3.10 / PyTorch 2.5.1 / torchvision 0.20.1 / CUDA 12.4 versions are retained. `Pillow` and `psutil` are listed explicitly for image loading and evaluation memory reporting. Muon and the JiT torch-fidelity fork are installed by `environment.yaml`; no submodule initialization is needed. Keep W&B and PEFT installed even if their optional features are disabled, because the entrypoint imports or accesses them.

Run `python main.py --help` after installation. For experiment reproducibility, save `conda env export > environment-resolved.yaml` and `python -m pip freeze > requirements-resolved.txt`; some dependencies and Git references are not version-locked.

Next, if you get `undefined symbol: iJIT_NotifyEvent` when importing `torch`, fix it by reinstalling torch:
```bash
python -m pip uninstall torch
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

### Pretrained Models (JiT Weights)

Our extensions are built on top of the original JiT model. You will need to download the official **JiT Pretrained Weights** before fine-tuning:
1. Visit the original JiT repository: [LTH14/JiT](https://github.com/LTH14/JiT)
2. Download the desired checkpoint (e.g., `JiT-B/16` or `JiT-H/16`) from their releases or provided links.
3. Place the downloaded `.pth` files in your desired directory and point the `--pretrained_path` argument to it during fine-tuning.

### Usage Examples

Run the commands from the repository root so `fid_stats/` resolves correctly. Replace the dataset, checkpoint, and output paths. Examples use eight GPUs; for one GPU, set `--nproc_per_node=1` and reduce the batch size as needed. `--batch_size` is per GPU. The AdamW learning rate defaults to `blr * global_batch_size / 256`; Muon learning rates are also scaled by `global_batch_size / 256`.

#### 1. Fine-tuning with mHC and Long Residuals
This is the recommended command for fine-tuning an existing JiT model using mHC modules and Long Residual Connections (`--use_long_res`).
```bash
torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
main.py \
--model JiT-B/16 \
--proj_dropout 0.0 \
--P_mean -0.8 --P_std 0.8 \
--img_size 256 --noise_scale 1.0 \
--batch_size 64 --blr 2e-5 \
--use_muon --muon_lr 0.001 \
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
--data_path /path/to/imagenet/train \
--output_dir /path/to/evaluation_output \
--finetune \
--use_long_res \
--evaluate_gen
```

### Resuming and evaluation settings

For fine-tuning continuation, reuse the training command with `--finetune --resume /path/to/checkpoint_directory` instead of `--pretrained_path`. The directory must contain `checkpoint-last.pth`; a checkpoint `.pth` file is also accepted. Keep the original model variant, image size, stream count, fractional splits, and routing flags, as well as optimizer and learning-rate settings.

The evaluation example above assumes a fine-tuned checkpoint, so it includes `--finetune`. Omit that flag for checkpoints trained from scratch. Match `--use_long_res`, `--num_streams` (default 4), and `--num_fracs` (default 1) to training. `--num_images` must be divisible by `--class_num` (default 1000); standard FID evaluation uses 50,000 samples. The included reference statistics support image sizes 256 and 512.

Add `--use_checkpoint` to reduce training activation memory. W&B logging can be enabled with `--use_wandb --wandb_project YOUR_PROJECT`.

For the full method, use the default mHC parameter training mode. The experimental `--train_static_only` / `--train_dynamic_only` filters currently freeze shallow-feature projection parameters; fresh long-range projections remain zero in these restricted modes. Experimental LoRA resumption requires further validation.

Datasets, checkpoints, generated images, experiment logs, and local paper files are excluded from version control.

### Acknowledgements

We thank Google TPU Research Cloud (TRC) for granting us access to TPUs, and the MIT ORCD Seed Fund Grants for supporting GPU resources.
Original JiT implementation: [Tianhong Li and Kaiming He](https://arxiv.org/abs/2511.13720).
