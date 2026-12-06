import math
import os
import random
import logging

import numpy as np
import torch
import torch.distributed as dist

def setup_logger(name: str = "train", log_file: str = "train.log") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False          # 防止重复输出到 root logger

    # 统一格式：时间 | 级别 | 模块:行号 | 消息
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 文件 handler
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    logger.addHandler(fh)
    return logger

def get_lr(current_step, total_steps, lr, warmup_steps=0):
    if warmup_steps > 0 and current_step <= warmup_steps:
        return lr * current_step / warmup_steps
    angle = math.pi * (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))


def init_distributed_mode():
    if int(os.environ.get("RANK", -1)) == -1:
        return 0

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def make_attention_mask(input_ids: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    """右 padding 的 0/1 attention mask。

    训练时必须把它传给模型：dataset 用 pad_token_id 把每条样本补齐到 max_len，
    不传 mask 的话真实 token 会 attend 一长串 padding，hidden state 会被污染。
    """
    return (input_ids != pad_token_id).long()


def setup_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_autocast(args, device: torch.device):
    """返回 (是否启用 autocast, autocast dtype)。

    bf16 不需要 loss scaling；fp16 必须配 GradScaler，否则梯度下溢成 0。
    """
    name = args.dtype
    if name == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            name = "bf16"
        elif device.type == "cuda":
            name = "fp16"
        else:
            # CPU / MPS 上 bf16 autocast 支持不全，默认退回 fp32
            name = "fp32"
    if name == "fp32":
        return False, torch.float32
    return True, torch.bfloat16 if name == "bf16" else torch.float16


# ---------------------------------------------------------------------------
# model config 的保存 / 恢复
# ---------------------------------------------------------------------------

CONFIG_VERSION = 1

# 这些键会原样传给 TextModel / VisionModel 的 __init__
_CORE_CONFIG_KEYS = (
    "layers", "vocab_size", "kv_heads", "attn_heads", "hidden_dim",
    "intermediate_dim", "max_position_embeddings", "rope_base",
    "rope_scaling", "norm_eps", "dropout",
)


def image_config_to_dict(image_config):
    """SiglipImageConfig -> dict；None / dict 原样处理。"""
    if image_config is None or isinstance(image_config, dict):
        return image_config
    fields = getattr(type(image_config), "__dataclass_fields__", None)
    if fields is not None:
        return {name: getattr(image_config, name) for name in fields}
    return dict(vars(image_config))


def _image_config_from_dict(data):
    if data is None or not isinstance(data, dict):
        return data
    from model.vision import SiglipImageConfig
    known = set(SiglipImageConfig.__dataclass_fields__)
    return SiglipImageConfig(**{k: v for k, v in data.items() if k in known})


def normalize_vision_path(path):
    """本地视觉塔目录存绝对路径，避免换个工作目录推理就找不到。"""
    if path and os.path.isdir(path):
        return os.path.abspath(path)
    return path


def build_model_from_config(config: dict):
    """只凭 checkpoint 里的 model_config 重建 TextModel / VisionModel。

    config 既可以是 dict，也可以是 model.config.ModelConfig。
    """
    from model.model import TextModel, VisionModel

    if hasattr(config, "to_dict"):
        config = config.to_dict()
    cfg = dict(config or {})
    model_type = cfg.get("model_type") or (
        "vision" if cfg.get("vision_model_path") else "text")

    common = {k: cfg[k] for k in _CORE_CONFIG_KEYS if k in cfg}
    required = {"layers", "vocab_size", "attn_heads", "hidden_dim"}
    missing = required - set(common)
    if missing:
        raise ValueError(
            f"checkpoint 里的模型配置缺少必要字段 {sorted(missing)}；"
            f"现有字段: {sorted(cfg)}")

    if cfg.get("use_moe"):
        raise NotImplementedError(
            "checkpoint 是 MoE 模型，但 TextModel 还没有接入 MoE 路由，"
            "暂时无法只凭配置重建")

    if model_type == "vision":
        vision_path = cfg.get("vision_model_path")
        if not vision_path:
            raise ValueError("视觉模型的配置里缺少 vision_model_path")
        image_token_id = cfg.get("image_token_id")
        if image_token_id is None:
            raise ValueError("视觉模型的配置里缺少 image_token_id")
        model = VisionModel(
            vision_model_path=vision_path,
            image_token_id=int(image_token_id),
            **common,
        )
        model.vision_model_path = vision_path
        if cfg.get("image_config") is not None:
            model.image_config = _image_config_from_dict(cfg["image_config"])
    else:
        model = TextModel(**common)
        model.image_config = None

    # 方便调用方直接拿到这份配置 / 做后续保存
    model.model_config = dict(cfg)
    return model


def load_model_from_checkpoint(path, device="cpu", map_location="cpu"):
    """读取 checkpoint -> 按内置 model_config 建模型 -> 加载权重。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 checkpoint: {path}")

    state = torch.load(path, map_location=map_location, weights_only=False)
    if "model" not in state:
        raise KeyError(f"{path} 里没有 'model' 权重，不是本项目的 checkpoint")

    model_config = state.get("model_config")
    if not model_config:
        raise KeyError(
            f"{path} 里没有 model_config，无法自动重建模型；"
            "请用当前版本的 save_checkpoint 重新保存 checkpoint")
    if hasattr(model_config, "to_dict"):
        model_config = model_config.to_dict()

    model = build_model_from_config(model_config)
    missing, unexpected = model.load_state_dict(state["model"], strict=False)

    excluded = tuple(state.get("exclude_prefixes") or ())
    bad = [k for k in missing if not k.startswith(excluded)]
    if bad:
        raise RuntimeError(
            f"加载 {path} 时缺少权重: {bad[:5]}（共 {len(bad)} 个）；"
            "checkpoint 里的 model_config 和权重对不上")
    if unexpected:
        raise RuntimeError(
            f"加载 {path} 时有多余权重: {unexpected[:5]}（共 {len(unexpected)} 个）")

    model.to(device)
    model.eval()
    return model


def filter_state_dict(model, exclude_prefixes):
    excluded = tuple(exclude_prefixes)
    if not excluded:
        return model.state_dict()
    return {k: v for k, v in model.state_dict().items()
            if not k.startswith(excluded)}


def save_checkpoint(path, model, optimizer=None, scaler=None,
                    step=0, epoch=0, extra=None, model_config=None,
                    exclude_prefixes=("vision_encoder.",)):
    """保存检查点，同时写入重建模型所需的全部配置。

    - model_config：必填，由训练脚本根据训练参数显式生成
    - 冻结的视觉塔不进 checkpoint（默认排除 vision_encoder.）：
      它只读不训，存进去只会让每个 ckpt 白胖几百 MB
    """
    if model_config is None:
        raise ValueError("save_checkpoint 需要显式传入 model_config")
    if hasattr(model_config, "to_dict"):
        model_config = model_config.to_dict()

    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)

    state = {
        "model": filter_state_dict(model, exclude_prefixes),
        "model_config": model_config,
        "step": step,
        "epoch": epoch,
        "exclude_prefixes": tuple(exclude_prefixes),
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    if extra:
        state["extra"] = extra
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)   # 先写临时文件再原子替换，防止 ckpt 写一半被中断
    return path


def load_checkpoint(path, model, optimizer=None, scaler=None, map_location="cpu"):
    """加载检查点，返回 (step, epoch, extra)。

    需要“只给 ckpt 路径就重建模型”时用 load_model_from_checkpoint。
    """
    state = torch.load(path, map_location=map_location, weights_only=False)
    exclude = tuple(state.get("exclude_prefixes", ()))
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    # 缺的键只能是被刻意排除的冻结权重，其余的说明架构对不上
    bad = [k for k in missing if not k.startswith(exclude)]
    if bad:
        raise RuntimeError(
            f"加载 {path} 时缺少权重: {bad[:5]}（共 {len(bad)} 个）；"
            "检查模型结构和 checkpoint 是否同源")
    if unexpected:
        raise RuntimeError(
            f"加载 {path} 时有多余权重: {unexpected[:5]}（共 {len(unexpected)} 个）")
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and "scaler" in state:
        scaler.load_state_dict(state["scaler"])
    return int(state.get("step", 0)), int(state.get("epoch", 0)), state.get("extra")


def count_parameters(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
