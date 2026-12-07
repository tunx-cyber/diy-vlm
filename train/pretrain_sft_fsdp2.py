"""预训练 / SFT：FSDP2。

启动:
    torchrun --standalone --nproc_per_node=4 train/pretrain_sft_fsdp2.py \
        --train-type sft --data-path sft_process.jsonl \
        --max-len 1024 --batch-size 8 --accumulation-steps 4 --dtype bf16

--load-from 只加载模型权重（不恢复 optimizer / step / epoch），从头开始训练；
--resume-from 才是续训。--load-from 同时兼容两种 ckpt：
  1. 普通 .pt 文件（train/pretrain_sft.py 存的）
  2. 本脚本 save_dcp 存的 DCP 目录
"""

import argparse
import math
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.make_dataset import PretrainDataset, SFTDataset, collate_fn
from model.config import ModelConfig
from model.template import IMAGE_PAD_TOKEN
from model.tokenizer import tokenizer
from train.utils import (CONFIG_VERSION, build_model_from_config, count_parameters,
                         get_lr, image_config_to_dict, load_checkpoint,
                         normalize_vision_path, pick_device, resolve_autocast,
                         setup_seed, setup_logger)


# ============================================================
# 分布式初始化
# ============================================================
def setup_distributed():
    dist.init_process_group(backend="nccl", init_method="env://")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    return dist.get_rank(), dist.get_world_size(), device


# ============================================================
# FSDP2 分片（逐层 + 根模型）
# ============================================================
def apply_fsdp2(model, dtype):
    """
    FSDP2 推荐 bottom-up：先对重复的 Transformer 层分片，再对根模型分片。
    这样每层在自己前向时才 all-gather，其余层保持分片，显存峰值最低。
    """
    if dtype == "bf16":
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,   # 梯度归约用 fp32 保数值稳定
            output_dtype=torch.bfloat16,
            cast_forward_inputs=False,
        )
    elif dtype == "fp16":
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.float16,
            reduce_dtype=torch.float32,
            output_dtype=torch.float16,
            cast_forward_inputs=False,
        )
    else:  # fp32
        mp_policy = MixedPrecisionPolicy()

    # 逐层分片：model.layers 是你的 TransformerBlock 列表
    for layer in model.model.layers:
        fully_shard(layer, mp_policy=mp_policy)

    # 根模型分片：处理 embedding / head / norm 等剩余参数
    fully_shard(model, mp_policy=mp_policy)
    return model


# ============================================================
# DCP 检查点（适配 FSDP2 分片状态，支持不同卡数恢复）
# ============================================================
def save_dcp(path, model, optimizer, step, epoch, extra=None, model_config=None):
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "epoch": epoch,
    }
    if extra:
        state["extra"] = extra
    if model_config:
        state["model_config"] = model_config
    dcp.save(state, checkpoint_id=path)


def is_dcp_checkpoint(path) -> bool:
    """DCP 目录里带 .metadata；普通 ckpt 是单个 .pt 文件。"""
    return os.path.isdir(path) and os.path.exists(os.path.join(path, ".metadata"))


def load_dcp(path, model, optimizer=None):
    """加载 DCP ckpt；optimizer=None 时只加载模型权重。"""
    state = {"model": model.state_dict()}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    dcp.load(state, checkpoint_id=path)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    return state.get("step", 0), state.get("epoch", 0), state


# ============================================================
# 参数
# ============================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="预训练 / SFT（FSDP2 多卡）")
    parser.add_argument("--data-path", default="fineweb.jsonl")
    parser.add_argument("--train-type", default="pretrain", choices=("pretrain", "sft"))
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32,
                        help="每张卡的 micro-batch")
    parser.add_argument("--accumulation-steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=16)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-norm", type=float, default=1.0)
    parser.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--log-file", type=str, default="train.log")
    parser.add_argument("--save-steps", type=int, default=2000)
    parser.add_argument("--save-dir", default="checkpoints")
    parser.add_argument("--resume-from", default=None, help="续训：恢复 optimizer / step / epoch")
    parser.add_argument("--load-from", default=None,
                        help="只加载模型权重，不恢复优化器与训练进度")
    parser.add_argument("--model-type", default="text", choices=("text", "vision"))
    parser.add_argument("--vision-model-path", default="google/siglip2-base-patch32-256")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=768)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--attn-heads", type=int, default=8)
    parser.add_argument("--intermediate-dim", type=int, default=768 * 8 // 3)
    parser.add_argument("--max-position-embeddings", type=int, default=32 * 1024)
    parser.add_argument("--rope-base", type=float, default=1e6)
    return parser.parse_args(argv)


def build_model_config(args) -> dict:
    config = ModelConfig(
        layers=args.layers,
        vocab_size=len(tokenizer),
        kv_heads=args.kv_heads,
        attn_heads=args.attn_heads,
        hidden_dim=args.hidden_dim,
        intermediate_dim=args.intermediate_dim,
        max_position_embeddings=args.max_position_embeddings,
        rope_base=args.rope_base,
    ).to_dict()
    config["config_version"] = CONFIG_VERSION
    config["model_type"] = args.model_type
    config["image_config"] = None
    if args.model_type == "vision":
        config["vision_model_path"] = normalize_vision_path(args.vision_model_path)
        config["image_token_id"] = tokenizer.convert_tokens_to_ids(IMAGE_PAD_TOKEN)
    return config


def build_model(args):
    model_config = build_model_config(args)
    model = build_model_from_config(model_config)
    if args.model_type == "vision":
        model_config["image_config"] = image_config_to_dict(model.image_config)
    return model, model_config


def build_dataset(args, image_config):
    cls = PretrainDataset if args.train_type == "pretrain" else SFTDataset
    return cls(args.data_path, tokenizer=tokenizer, max_len=args.max_len,
               image_config=image_config)


# ============================================================
# 训练主循环
# ============================================================
def train(args):
    rank, world_size, device = setup_distributed()
    is_main = (rank == 0)

    setup_seed(args.seed + rank)          # 每个 rank 不同 seed，避免数据顺序完全一致
    use_amp, amp_dtype = resolve_autocast(args, device)
    logger = setup_logger("pretrain_sft", args.log_file) if is_main else None

    if is_main:
        logger.info(f"world_size={world_size} device={device} dtype={args.dtype}")
        logger.info(args)

    # ---------- 模型 ----------
    model, model_config = build_model(args)

    # ---------- 仅加载权重（--load-from）----------
    # 普通 .pt：在分片前直接 load_state_dict 最省事（和 pretrain_sft.py 一致）
    # DCP 目录：必须等 FSDP2 分片后、按分片后的 state_dict 加载
    load_dcp_weights = False
    if args.load_from:
        if is_dcp_checkpoint(args.load_from):
            load_dcp_weights = True
        else:
            load_checkpoint(args.load_from, model, map_location="cpu")
            if is_main:
                logger.info(f"从 {args.load_from} 加载模型权重（仅权重，不续训）")

    model = model.to(device)
    model.train()

    # ---------- FSDP2 分片（必须在优化器之前） ----------
    model = apply_fsdp2(model, args.dtype if use_amp else "fp32")

    if load_dcp_weights:
        # 只取 model，不恢复 optimizer / step / epoch，训练从头开始
        load_dcp(args.load_from, model)
        if is_main:
            logger.info(f"从 {args.load_from} 加载模型权重（仅权重，不续训）")

    # ---------- 数据 ----------
    dataset = build_dataset(args, model.image_config)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,                 # 用 sampler，不再用 shuffle=True
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )

    total_params, trainable_params = count_parameters(model)
    if is_main:
        logger.info(f"参数总量={total_params / 1e6:.2f}M 可训练={trainable_params / 1e6:.2f}M")
        logger.info(f"样本 {len(dataset)} | 每卡 micro-batch {args.batch_size} | "
                    f"累积 {args.accumulation_steps} | 全局等效 batch "
                    f"{args.batch_size * args.accumulation_steps * world_size}")

    # ---------- 优化器（在 fully_shard 之后创建，拿到的才是 DTensor 参数） ----------
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=args.lr, betas=(0.9, 0.95),
                      weight_decay=args.weight_decay)

    # ---------- fp16 需要 ShardedGradScaler；bf16 / fp32 不需要 ----------
    scaler = None
    if use_amp and amp_dtype == torch.float16:
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
        scaler = ShardedGradScaler()

    steps_per_epoch = max(1, math.ceil(len(loader) / args.accumulation_steps))
    total_steps = steps_per_epoch * args.epochs

    global_step, start_epoch = 0, 0
    if args.resume_from:
        global_step, start_epoch, _ = load_dcp(args.resume_from, model, optimizer)
        if is_main:
            logger.info(f"从 {args.resume_from} 续训: step={global_step} epoch={start_epoch}")

    def optimizer_step():
        """梯度裁剪 + 更新参数。FSDP2 下 clip_grad_norm_ 对 DTensor 开箱即用。"""
        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_norm)
        lr = get_lr(global_step, total_steps, args.lr,
                    warmup_steps=args.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return float(grad_norm), lr

    optimizer.zero_grad(set_to_none=True)
    micro_in_window = 0
    loss_window = 0.0
    last_mean_loss = float("nan")
    last_grad_norm, last_lr = 0.0, args.lr
    started = time.perf_counter()
    last_log = started

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)         # 必须：每个 epoch 重新打乱各 rank 的数据分片

        for batch in loader:
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}

            # ---------- 梯度累积的同步控制 ----------
            # 非最后一个 micro-batch 不做梯度 reduce-scatter，省通信
            is_last_micro = (micro_in_window == args.accumulation_steps - 1)
            if hasattr(model, "set_requires_gradient_sync"):
                model.set_requires_gradient_sync(is_last_micro)

            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=use_amp and scaler is None):
                outputs = model(**batch)
                loss = outputs.loss
                if loss is None:
                    raise RuntimeError("模型没有返回 loss")
                if outputs.aux_loss is not None:
                    loss = loss + outputs.aux_loss
                loss_to_backward = loss / args.accumulation_steps

            if scaler is not None:
                scaler.scale(loss_to_backward).backward()
            else:
                loss_to_backward.backward()

            micro_in_window += 1
            loss_window += float(loss.detach())

            if micro_in_window < args.accumulation_steps:
                continue

            # ---------- 累积窗口结束，更新参数 ----------
            if hasattr(model, "set_requires_gradient_sync"):
                model.set_requires_gradient_sync(True)   # 恢复同步，确保下一步正常

            last_grad_norm, last_lr = optimizer_step()
            global_step += 1
            micro_in_window = 0
            mean_loss = loss_window / args.accumulation_steps
            last_mean_loss = mean_loss
            loss_window = 0.0

            if is_main and args.log_steps > 0 and global_step % args.log_steps == 0:
                now = time.perf_counter()
                window = now - last_log
                tokens = (args.batch_size * args.accumulation_steps
                          * world_size * args.max_len)
                logger.info(f"step {global_step}/{total_steps} | "
                            f"loss {mean_loss:.4f} | lr {last_lr:.2e} | "
                            f"grad_norm {last_grad_norm:.3f} | "
                            f"{tokens / max(window, 1e-6):.0f} tok/s")
                last_log = now

            if args.save_steps > 0 and global_step % args.save_steps == 0:
                path = os.path.join(args.save_dir, f"step_{global_step}")
                save_dcp(path, model, optimizer, global_step, epoch,
                         extra={"train_args": vars(args)},
                         model_config=model_config)
                if is_main:
                    logger.info(f"已保存 {path}")

    # 末尾不完整的累积窗口也要更新
    if micro_in_window > 0:
        if hasattr(model, "set_requires_gradient_sync"):
            model.set_requires_gradient_sync(True)
        last_grad_norm, last_lr = optimizer_step()
        global_step += 1

    final_path = os.path.join(args.save_dir, "final")
    save_dcp(final_path, model, optimizer, global_step, args.epochs,
             extra={"train_args": vars(args)},
             model_config=model_config)

    elapsed = time.perf_counter() - started
    if is_main:
        logger.info(f"[done] {global_step} 步，耗时 {elapsed / 60:.1f} min，"
                    f"最后 loss {last_mean_loss:.4f}")
        logger.info(f"[done] 权重已保存到 {final_path}")

    dist.destroy_process_group()
    return model


def main(argv=None):
    args = parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()