"""预训练 / SFT：FSDP2。

启动:
    torchrun --standalone --nproc_per_node=4 train/pretrain_sft_fsdp2.py \
        --train-type sft --data-path sft_process.jsonl \
        --max-len 1024 --batch-size 8 --accumulation-steps 4 --dtype bf16

--load-from 从检查点目录加载模型，--resume-from 同时恢复训练状态。
单卡与 FSDP2 共享同一种检查点目录结构。
"""

import argparse
import math
import os
import sys
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.optim import AdamW

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.pretrain_sft import (build_dataset, build_loader, build_model,
                                epoch_batches, training_progress)
from train.utils import (count_parameters, get_lr, load_checkpoint, load_weights,
                         resolve_autocast, save_checkpoint, setup_seed, setup_logger)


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
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume-from", help="从 checkpoint 目录恢复训练进度、优化器、scaler 和 RNG")
    source.add_argument("--load-from", help="从 checkpoint 目录加载模型，重新开始训练")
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

    model = model.to(device)
    model.train()

    # ---------- FSDP2 分片（必须在优化器之前） ----------
    model = apply_fsdp2(model, args.dtype if use_amp else "fp32")

    if args.load_from:
        load_weights(args.load_from, model, fsdp=True, config=model_config)
        if is_main:
            logger.info(f"从 {args.load_from} 加载模型权重（仅权重，不续训）")

    # ---------- 数据 ----------
    dataset = build_dataset(args, model.image_config)
    loader = build_loader(dataset, args, rank, world_size)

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

    global_step, start_epoch, resume = 0, 0, None
    if args.resume_from:
        global_step, start_epoch, resume = load_checkpoint(
            args.resume_from, model, optimizer, scaler, fsdp=True)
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
        for batch_idx, batch in epoch_batches(loader, epoch, start_epoch, resume):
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
                save_checkpoint(path, model, optimizer, scaler, step=global_step, epoch=epoch,
                                extra=training_progress(args, loader, batch_idx),
                                model_config=model_config, fsdp=True)
                if is_main:
                    logger.info(f"已保存 {path}")

    # 末尾不完整的累积窗口也要更新
    if micro_in_window > 0:
        if hasattr(model, "set_requires_gradient_sync"):
            model.set_requires_gradient_sync(True)
        last_grad_norm, last_lr = optimizer_step()
        global_step += 1

    final_path = os.path.join(args.save_dir, "final")
    save_checkpoint(final_path, model, optimizer, scaler, step=global_step, epoch=args.epochs,
                    extra=training_progress(args, loader), model_config=model_config, fsdp=True)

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
