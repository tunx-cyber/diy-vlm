import json
import logging
import math
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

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


_MODEL_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "half": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "float": torch.float32,
    "torch.bfloat16": torch.bfloat16,
    "torch.float16": torch.float16,
    "torch.float32": torch.float32,
}


def resolve_model_dtype(dtype):
    """把配置里的 dtype 字符串（bf16/fp16/fp32/auto 等）转成 torch.dtype。

    返回 None 表示不转换（auto / None / 空字符串）。
    """
    if dtype is None or isinstance(dtype, torch.dtype):
        return dtype
    name = str(dtype).strip().lower()
    if name in ("", "auto"):
        return None
    if name not in _MODEL_DTYPE_MAP:
        raise ValueError(
            f"不支持的模型 dtype: {dtype!r}，可选: bf16 / fp16 / fp32 / auto")
    return _MODEL_DTYPE_MAP[name]


def build_model_from_config(config: dict):
    """只凭 checkpoint 里的 model_config 重建 TextModel / VisionModel。

    config 既可以是 dict，也可以是 model.config.ModelConfig。
    若配置里有 dtype（bf16/fp16/fp32），会把模型权重转换成对应数据类型；
    dtype 为 auto/None 时保持默认精度。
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

    target_dtype = resolve_model_dtype(cfg.get("dtype"))
    if target_dtype is not None:
        model = model.to(dtype=target_dtype)

    # 方便调用方直接拿到这份配置 / 做后续保存
    model.model_config = dict(cfg)
    return model


# ---------------------------------------------------------------------------
# 单卡和 FSDP2 共用的 checkpoint 目录
# ---------------------------------------------------------------------------

_DEFAULT_EXCLUDE = ("vision_encoder.",)


def _get_rng_state(distributed):
    # NumPy 的 ndarray 转为整数列表，整个文件可用 weights_only=True 读取。
    name, keys, pos, has_gauss, cached = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        if distributed:
            state["cuda"] = torch.cuda.get_rng_state()
        else:
            state["cuda_all"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def _set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available():
        if "cuda" in state:
            torch.cuda.set_rng_state(state["cuda"])
        for i, rng in enumerate(state.get("cuda_all", [])[:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(rng, i)
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


def _write_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _write_checkpoint(folder, config, weights, optim_state, scaler, rng_states, progress):
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=f".{folder.name}-") as tmp:
        staging = Path(tmp)
        _write_json(staging / "config.json", config)
        _write_json(staging / "trainer_state.json", progress)
        torch.save(weights, staging / "model.pt")
        torch.save(rng_states, staging / "rng_state.pt")
        if optim_state is not None:
            torch.save(optim_state, staging / "optimizer.pt")
        if scaler is not None:
            torch.save(scaler.state_dict(), staging / "scaler.pt")

        if not folder.exists():
            staging.replace(folder)
            return
        # 重用 final/ 时，所有文件写完再替换，保留用户另外放入的文件。
        for name in ("model.pt", "config.json", "rng_state.pt",
                     "optimizer.pt", "scaler.pt", "trainer_state.json"):
            if (staging / name).exists():
                (staging / name).replace(folder / name)
            else:
                (folder / name).unlink(missing_ok=True)


def save_checkpoint(path, model, optimizer=None, scaler=None,
                    step=0, epoch=0, extra=None, model_config=None,
                    exclude_prefixes=_DEFAULT_EXCLUDE, *, fsdp=False):
    """每个检查点一个目录。FSDP2 下所有进程参与汇总，只有 rank 0 写文件。"""
    if model_config is None:
        raise ValueError("save_checkpoint 需要显式传入 model_config")
    config = model_config.to_dict() if hasattr(model_config, "to_dict") else dict(model_config)
    excluded = tuple(exclude_prefixes)
    if excluded != _DEFAULT_EXCLUDE or "exclude_prefixes" in config:
        config["exclude_prefixes"] = excluded

    rng = _get_rng_state(fsdp)
    opts = None
    if fsdp:
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions, get_model_state_dict,
        )
        opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
        weights = get_model_state_dict(model, options=opts)
        rng_states = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
        dist.gather_object(rng, rng_states, dst=0)
    else:
        weights = model.state_dict()
        rng_states = [rng]

    optim_state = None
    if optimizer is not None:
        # 统一用参数名索引动量，单卡的整数编号无法直接映射到 FSDP2 分片。
        # 未训练时直接保留空状态，避免 get_optimizer_state_dict 触发一次 step。
        if optimizer.state:
            from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict
            optim_state = get_optimizer_state_dict(model, optimizer, options=opts)
        else:
            optim_state = optimizer.state_dict()
    if not fsdp or dist.get_rank() == 0:
        weights = {k: v for k, v in weights.items() if not k.startswith(excluded)}
        progress = {"step": step, "epoch": epoch, "extra": extra,
                    "has_optimizer": optim_state is not None, "has_scaler": scaler is not None}
        try:
            _write_checkpoint(Path(path), config, weights, optim_state, scaler, rng_states, progress)
        except Exception as exc:
            if fsdp:
                dist.broadcast_object_list([str(exc)], src=0)
            raise
    if fsdp:
        # 等待主进程写完，并把磁盘错误传给其他进程，避免它们卡在同步点。
        error = [None]
        dist.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise RuntimeError(f"写入 {path} 失败，{error[0]}")
    return path


def load_model_config(path):
    """独立读取模型配置，无需加载任何张量。"""
    return _read_json(Path(path) / "config.json")


def load_weights(path, model, map_location="cpu", *, fsdp=False, config=None):
    """只读模型权重和配置，不修改优化器、训练进度或随机数状态。"""
    if config is None:
        config = load_model_config(path)
    excluded = tuple(config.get("exclude_prefixes", _DEFAULT_EXCLUDE))
    weights = torch.load(Path(path) / "model.pt", map_location=map_location,
                         weights_only=True, mmap=fsdp)
    if fsdp:
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
        # 分片前检查键名，避免 strict=False 时未加载的分片静默沿用初始值。
        keys = model.state_dict().keys()
        missing, unexpected = keys - weights.keys(), weights.keys() - keys
    else:
        missing, unexpected = model.load_state_dict(weights, strict=False)
    bad = [k for k in missing if not k.startswith(excluded)]
    if bad or unexpected:
        raise RuntimeError(
            f"加载 {path} 时权重不匹配，缺少 {bad[:5]}，多余 {list(unexpected)[:5]}")
    if fsdp:
        set_model_state_dict(model, weights,
                             options=StateDictOptions(full_state_dict=True, strict=False))


def load_model_from_checkpoint(path, device="cpu", map_location="cpu"):
    """从目录中的 config.json 和 model.pt 重建推理模型。"""
    config = load_model_config(path)
    model = build_model_from_config(config)
    load_weights(path, model, map_location, config=config)
    return model.to(device).eval()


def load_checkpoint(path, model, optimizer=None, scaler=None, map_location="cpu",
                    *, fsdp=False, restore_rng=True):
    """恢复训练，返回 (step, epoch, extra)。只初始化权重时使用 load_weights。"""
    path = Path(path)
    state = _read_json(path / "trainer_state.json")
    load_weights(path, model, map_location, fsdp=fsdp)
    if optimizer is not None and state["has_optimizer"]:
        saved = torch.load(path / "optimizer.pt", map_location=map_location,
                           weights_only=True, mmap=fsdp)
        if fsdp and saved["state"]:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions, set_optimizer_state_dict,
            )
            set_optimizer_state_dict(model, optimizer, saved,
                                     options=StateDictOptions(full_state_dict=True))
        else:
            optimizer.load_state_dict(saved)
    if scaler is not None and state["has_scaler"]:
        saved = torch.load(path / "scaler.pt", map_location="cpu", weights_only=True)
        if saved:
            scaler.load_state_dict(saved)
    if restore_rng:
        states = torch.load(path / "rng_state.pt", map_location="cpu", weights_only=True)
        rank = dist.get_rank() if fsdp else 0
        # 增加卡数时，新增 rank 保留 setup_seed 设定的独立随机序列。
        if rank < len(states):
            _set_rng_state(states[rank])
    return int(state["step"]), int(state["epoch"]), state["extra"]


def count_parameters(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
