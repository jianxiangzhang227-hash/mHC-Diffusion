import wandb

api = wandb.Api(api_key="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")

run = api.run("jianxiangzhang227-tongji-university/jit_L/ft_n4_random_1_u002")

for file in run.files():
    if file.name in ["checkpoint-best.pth", "checkpoint-last.pth"]:
        file.delete()
        print(f"已删除: {file.name}")