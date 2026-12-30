from dataclasses import dataclass, asdict, fields

@dataclass
class ModelConfig:
    layers: int = 8
    vocab_size: int = 6400
    kv_heads: int = 4
    attn_heads: int = 8
    hidden_dim: int = 768
    intermediate_dim: int = 768 * 8 // 3
    max_position_embeddings: int = 32 * 1024
    use_moe: bool = False
    num_experts: int = 4
    num_experts_per_token:int = 1
    rope_base: float = 1e6
    rope_scaling: dict | None = None
    norm_eps: float = 1e-6
    dropout: float = 0.0
    router_aux_loss_coef: float = 5e-4
    dtype: str = "bf16"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict, strict: bool = True) -> "ModelConfig":
        """从 dict 建配置，忽略不认识的历史遗留键。

        strict=True 时会检查关键字段是否存在：防止把 **HF 风格的 config.json**
        （字段名是 hidden_size / num_hidden_layers / num_attention_heads ...）
        误当成本项目 config 传进来 —— 那样所有键都会被忽略，最后静默用默认架构
        建模型，等到加载权重才报一堆 shape mismatch，非常难查。
        """
        known = {f.name for f in fields(cls)}
        if strict:
            required = {"layers", "hidden_dim", "attn_heads", "vocab_size"}
            missing = required - set(d)
            if missing:
                raise ValueError(
                    f"这不像本项目的 model config（缺少 {sorted(missing)}）。"
                    f"HF 的 config.json 字段名不同（hidden_size / num_hidden_layers），"
                    f"不要混用。收到的键: {sorted(d)[:8]}..."
                )
        return cls(**{k: v for k, v in d.items() if k in known})

DEFAULT_CONFIG = ModelConfig()
CONFIG_2b = ModelConfig(
    layers=20,
    hidden_dim=2048,
    kv_heads=8,
    attn_heads=16,
    intermediate_dim=6144
)