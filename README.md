从0实现一个llm，vlm。欢迎fork，star。

本仓库的灵感来自于现在大模型不一定大的就好，小参数量的模型的性能上限并没有被真实发现，因此本仓库从0实现llm和vlm，会从数据处理开始入手，方便社区可以魔改模型架构和训练策略，并且可以快速得到验证，最终会有一个又小，速度又快，性能又强的多模态模型。

## 按需读取 JSONL

预训练和 SFT 都使用只读 mmap。直接把 UTF-8 JSONL 文件传给 `--data-path` 即可。

```bash
python train/pretrain_sft.py --train-type pretrain --data-path train.jsonl --num-workers 2
```

首次加载会顺序扫描文件，在同目录生成 `train.jsonl.idx`。每条记录的起始位置占 8 字节。多个训练进程通过 `train.jsonl.idx.lock` 协调索引构建。后续启动会复用索引，文件标识、大小或修改时间变化时自动重建。训练中请勿改写数据文件。

索引会跳过空行和去掉首尾空白后缺少外层花括号的行。每次取样时才解析对应的 JSON 对象，语法错误会报告文件名和字节偏移。打乱顺序时，每个训练进程还需保存一份排列，样本数低于 2³¹ 时每条占 4 字节。

## 保存和读取 checkpoint

普通训练和 FSDP2 都会在 `--save-dir` 下生成 `step_1000/` 这样的定期检查点，训练结束时保存到 `final/`。默认根目录是 `checkpoints/`。

| 文件 | 内容 |
| --- | --- |
| `model.pt` | 模型权重，可用 `torch.load(..., weights_only=True)` 单独读取。默认跳过冻结的视觉塔 |
| `config.json` | 模型结构和视觉预处理配置 |
| `optimizer.pt` | 优化器状态，提供优化器时生成 |
| `scaler.pt` | 混合精度缩放状态，提供 scaler 时生成 |
| `rng_state.pt` | 按进程保存的 Python、NumPy、PyTorch 和可用加速器的随机数状态 |
| `trainer_state.json` | 优化步数、轮次、数据位置和训练参数 |

以下命令均传入检查点目录。推理和 `--load-from` 仅读取 `config.json`、`model.pt`，视觉模型还需要能访问配置中指定的视觉塔。

```bash
python infer/simple_infer.py --ckpt checkpoints/final --prompt "你好"
python train/pretrain_sft.py --data-path train.jsonl --load-from checkpoints/final
python train/pretrain_sft.py --data-path train.jsonl --resume-from checkpoints/step_1000
```

`--resume-from` 会恢复训练状态并跳过当前轮已处理的批次。要复现连续训练，请保持数据及其顺序、进程数、批大小、梯度累积和学习率计划等训练设置一致。FSDP2 保存时会在 rank 0 的主机内存中汇总完整权重和优化器状态。

## 感谢

- jingyaogong/minimind 和jingyaogong/minimind-v
- datawhale全部关于手动写llm的仓库
