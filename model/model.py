import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.checkpoint import checkpoint
from typing import Optional, Tuple, List, Union
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x: torch.Tensor):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)+self.eps)

    def forward(self, x: torch.Tensor):
        return (self.weight*self.norm(x.float())).type_as(x)

def precompute_freqs_cis(
        dim: int,
        end: int = int(32 * 1024),
        rope_base: float = 1e6,
        rope_scaling: dict = None):
    """
    预计算 RoPE 的 cos/sin 表。

    参数:
        dim: RoPE 的维度，通常等于 head_dim，必须是偶数。
        end: 最大序列长度，即位置索引范围 [0, end)。
        rope_base: RoPE 的 base，常见为 10000 或 1e6。
        rope_scaling: 可选的 YaRN/RoPE 缩放配置。

    返回:
        freqs_cos: shape [end, dim]
        freqs_sin: shape [end, dim]
    """

    # RoPE 会把维度两两配对，因此 dim 必须是偶数。
    # 如果 dim 是奇数，下面 cat([cos, cos]) 得到的列数和 head_dim 对不上。
    if dim % 2 != 0:
        raise ValueError(f"RoPE 的 dim 必须是偶数，收到 {dim}")

    # 计算基础频率:
    # freqs[j] = 1 / base^(2j / dim)
    # 这里 arange(0, dim, 2) 取偶数维索引，再除以 dim，得到每个频率组的指数。
    # 结果形状为 [dim // 2]。
    freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))

    # attention 缩放因子，默认不缩放；YaRN 配置中可能使用。
    attn_factor = 1.0

    # 如果启用 RoPE scaling，这里实现类似 YaRN 的频率插值/缩放：
    # f'(i) = f(i) * ((1 - gamma) + gamma / factor)
    # 其中 gamma 由 ramp 控制，使不同频率维度的缩放程度平滑过渡。
    if rope_scaling:
        # 读取缩放配置。
        # origin_max_pos_embeddings: 原始训练时的最大位置长度。
        # factor: 缩放因子，例如把上下文从 2048 扩展到 16 倍。
        # beta_fast / beta_slow: 控制高频和低频部分的边界。
        # attn_factor: 对 cos/sin 额外乘的缩放因子。
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("origin_max_pos_embeddings", 2048),
            rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0),
            rope_scaling.get("beta_slow", 1.0),
            rope_scaling.get("attn_factor", 1.0)
        )

        # 只有目标长度超过原始最大长度时，才需要做位置缩放。
        if end / orig_max > 1.0:
            # 根据 beta 反推对应的频率维度索引。
            # 用于确定哪些维度属于“高频区/低频区”，从而做平滑 ramp。
            inv_dim = lambda b: (
                dim * math.log(orig_max / (b * 2 * math.pi))
            ) / (2 * math.log(rope_base))

            # low/high 是 ramp 的起止索引：
            # low 之前 ramp=0，保持原频率；
            # high 之后 ramp=1，频率被缩放；
            # low 到 high 之间线性过渡。
            low, high = (
                max(math.floor(inv_dim(beta_fast)), 0),
                min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            )

            # 生成 0 到 1 的 ramp。
            # max(high - low, 0.001) 防止 high == low 时除零。
            ramp = torch.clamp(
                (torch.arange(dim // 2, device=freqs.device).float() - low)
                / max(high - low, 0.001),
                0,
                1
            )

            # ramp=0 的维度保持原频率；
            # ramp=1 的维度变为 freqs / factor；
            # 中间维度平滑插值。
            freqs = freqs * (1 - ramp + ramp / factor)

    # 位置索引 t = [0, 1, 2, ..., end-1]，形状 [end]。
    t = torch.arange(end, device=freqs.device)

    # 计算每个位置和每个频率维度的角度:
    # freqs[i, j] = t[i] * freqs[j]
    # 结果形状为 [end, dim // 2]。
    freqs = torch.outer(t, freqs).float()

    # 为了让后面 rotate_half 能按前后两半配对，
    # 这里把 cos(freqs) 复制一份拼接到最后一维:
    # [cosθ_0, ..., cosθ_{d/2-1}, cosθ_0, ..., cosθ_{d/2-1}]
    # 形状从 [end, dim//2] 变成 [end, dim]。
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor

    # sin 表同理，形状 [end, dim]。
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor

    return freqs_cos, freqs_sin


def apply_rope_emb(q, k, cos, sin, unzqueeze_dim=1):
    """
    将 RoPE 应用到 q 和 k 上。

    参数:
        q, k: 一般形状为 [batch, seq, heads, head_dim]。
        cos, sin: precompute_freqs_cis 返回的 cos/sin 表，形状 [seq, head_dim]。
        unzqueeze_dim: 在 cos/sin 上插入维度的位置，使其能广播到 q/k 的形状。
                       默认 1，对应 q/k 为 [batch, seq, heads, head_dim] 的情况。
    """

    def rotate_half(x: torch.Tensor):
        """
        RoPE 的旋转辅助函数：
        将最后一维分成前后两半:
            x = [x1, x2]
        返回:
            [-x2, x1]

        例如:
            (1, 2, 3, 4) -> (3, 4, -1, -2)
        注意这里代码实际是:
            cat((-后半, 前半), dim=-1)
        即 [x1, x2] -> [-x2, x1]。
        """
        return torch.cat((
                -x[..., x.shape[-1] // 2:],   # 后半部分取负: -x2
                x[..., : x.shape[-1] // 2]    # 前半部分: x1
            ),
            dim=-1
        )

    # RoPE 旋转公式:
    # qx' = cos(theta) * qx - sin(theta) * qy
    # qy' = sin(theta) * qx + cos(theta) * qy
    #
    # 用 rotate_half 的写法等价于:
    # q_embed = q * cos + rotate_half(q) * sin
    # [x', y'] = [x*cos, y*cos] + [-y*sin, x*cos]
    #
    # cos/sin 原本形状是 [seq, dim]，
    # unsqueeze(unzqueeze_dim) 后变成 [seq, 1, dim]，
    # 这样可以按 head 维广播到 q 的 [batch, seq, heads, dim]。
    q_embed = ((q * cos.unsqueeze(unzqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unzqueeze_dim))).to(q.dtype)

    # k 同理。
    k_embed = ((k * cos.unsqueeze(unzqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unzqueeze_dim))).to(k.dtype)

    return q_embed, k_embed

def repeat_kv(x: torch.Tensor, n_rep: int):
    batch_size, seq_len, num_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (x[:, :, :, None, :].expand(batch_size,seq_len,num_kv_heads,n_rep,head_dim).\
        reshape(batch_size,seq_len,num_kv_heads*n_rep,head_dim))

class Attention(nn.Module):
    def __init__(
            self,
            kv_heads: int,
            attn_heads: int,
            hidden_dim: int,
            norm_eps: float = 1e-6,
            dropout: float = 0,
            is_causal: bool = True
        ):
        super().__init__()
        if attn_heads <= 0 or kv_heads <= 0:
            raise ValueError(f"attn_heads/kv_heads 必须为正数，收到 {attn_heads}/{kv_heads}")
        if hidden_dim % attn_heads != 0:
            raise ValueError(
                f"hidden_dim({hidden_dim}) 必须能被 attn_heads({attn_heads}) 整除，"
                "否则 head_dim 被截断，q_proj 的输出和 o_proj 的输入对不上")
        if attn_heads % kv_heads != 0:
            raise ValueError(
                f"attn_heads({attn_heads}) 必须是 kv_heads({kv_heads}) 的整数倍（GQA）")
        head_dim = hidden_dim // attn_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim({head_dim}) 必须是偶数：RoPE 按前半/后半切分")
        self.local_kv_heads = kv_heads  # k/v 的头数（GQA 下通常少于 q）
        self.local_heads = attn_heads    # q 的头数
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.n_rep = attn_heads // kv_heads  # 每个 kv head 要被 q head 复用的次数
        self.q_proj = nn.Linear(hidden_dim, self.head_dim * self.local_heads, bias=False)
        self.k_proj = nn.Linear(hidden_dim, self.head_dim * self.local_kv_heads, bias=False)
        self.v_proj = nn.Linear(hidden_dim, self.head_dim * self.local_kv_heads, bias=False)
        self.o_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=norm_eps)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.dropout = dropout

        # 配置放在 __init__ 里，不要在 forward 里改模块状态（对 torch.compile 不友好）
        self.is_causal = is_causal
        self.flash_attn = hasattr(F, 'scaled_dot_product_attention')

    def build_attn_mask(self, bsz: int, seq_len: int, kv_len: int, attention_mask, device, force: bool = False):
        """
        构造 attention mask，形状 [bsz, 1, seq_len, kv_len]。

        KV cache 推理时 seq_len 和 kv_len 不再相等：
          - prefill：seq_len == kv_len（一次性处理整个 prompt）
          - decode ：seq_len == 1，kv_len == past_len + 1（只有 1 个新 query，看全部历史 kv）

        因此 mask 的宽度必须是 kv_len 而不是 seq_len。
        """
        if attention_mask is not None and attention_mask.shape[-1] != kv_len:
            # 增量解码时 mask 必须覆盖 [0, past_len + 新 token)，否则 reshape 会报莫名其妙的 shape 错误
            raise ValueError(
                f"attention_mask 长度({attention_mask.shape[-1]})和 kv_len({kv_len})不一致："
                "增量解码时要保证 mask 覆盖 [0, past_len + 新 token)")
        if seq_len > kv_len:
            # query 比 key 还长时，因果 mask 右下角对齐会出现整行全 False，softmax 全 -inf → NaN
            raise ValueError(
                f"query 长度({seq_len})不能大于 key 长度({kv_len})："
                "请检查 past_key_value / attention_mask 的长度是否和输入对得上")

        # 【KV cache decode 关键分支】
        # decode 时 seq_len == 1：单个 query 可以看所有历史 kv，
        # 不需要任何因果 mask，直接返回 None（由后面的 SDPA 隐式处理成全 attention）。
        # prefill 且 kv_len == seq_len 时同理，交给 SDPA 的 is_causal 自己造 mask，省一次分配。
        if attention_mask is None and (seq_len == 1 or (kv_len == seq_len and not force)):
            return None

        if self.is_causal:
            # 右下角对齐的因果 mask：第 i 个 query 可以看到 j <= i + (kv_len - seq_len) 的 key。
            # prefill 时 kv_len == seq_len，退化为标准下三角；
            # decode 时 seq_len == 1，kv_len = past_len + 1，退化为整行 True（单 query 看全部历史 kv）。
            mask = torch.ones(seq_len, kv_len, dtype=torch.bool, device=device).tril(kv_len - seq_len)
        else:
            # 非因果注意力（例如 vision）只屏蔽 padding，不套因果 mask
            mask = torch.ones(seq_len, kv_len, dtype=torch.bool, device=device)

        mask = mask[None, None].expand(bsz, 1, seq_len, kv_len)

        if attention_mask is not None:
            # attention_mask 既可能是 0/1 的 int，也可能是 bool，统一按 bool 处理。
            # 宽度是 kv_len，覆盖历史 cache + 当前 token 的 padding 信息。
            mask = mask & attention_mask.reshape(bsz, 1, 1, kv_len).bool()

        return mask.contiguous()

    def forward(
            self,
            x: torch.Tensor,
            pos_embedding,
            past_key_value=None,
            use_cache=False,
            attention_mask=None
        ):
        """
        x: [bsz, seq_len, hidden_dim]
           - prefill: seq_len = prompt_len
           - decode : seq_len = 1（每步只输入 1 个新 token）

        past_key_value: (past_k, past_v)，形状均为 [bsz, past_len, kv_heads, head_dim]
           - prefill: 通常为 None（还没有历史）
           - decode : 上一步返回的完整历史 k/v

        use_cache: 是否返回本次拼接后的完整 k/v，供下一步 decode 使用。

        attention_mask: [bsz, kv_len]，覆盖 [0, past_len + seq_len) 的 padding 信息。
        """
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)

        # RoPE 只作用在当前输入的 token 上。
        # 历史 cache 里的 k 在它自己被算出来的那一步已经加过 RoPE 了，
        # 而且 RoPE 是相对位置编码，位置信息已经"编码进"k 里，所以历史 k 不需要重新旋转。
        # 这也是为什么 cos/sin 只需要覆盖当前 seq_len 的位置。
        cos, sin = pos_embedding
        xq, xk = apply_rope_emb(xq, xk, cos, sin)

        # ==================== KV cache 核心逻辑 ====================
        # 如果传入了 past_key_value（decode 阶段），说明 xk/xv 只包含"当前新 token"的 k/v，
        # 需要把它们拼接在历史之后，得到完整的 [bsz, past_len + seq_len, kv_heads, head_dim]。
        #
        #   decode 例子（past_len=100, 新 token=1）：
        #     past_k: [b, 100, H_kv, d]
        #     xk    : [b,   1, H_kv, d]
        #     xk    = cat → [b, 101, H_kv, d]
        #
        # 这样 query 只需要算 1 个位置，而 key/value 有 101 个位置，
        # 避免每步重新计算整个历史的 k/v，这是自回归推理加速的关键。
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)

        # 返回给下一步的 cache：
        #   - 如果 use_cache=True，返回拼接后的完整 k/v（长度 past_len + seq_len）
        #   - 否则不返回，节省显存
        past_kv = (xk, xv) if use_cache else None

        # kv_len 是完整 key/value 的长度：
        #   - prefill: kv_len == seq_len == prompt_len
        #   - decode : kv_len == past_len + 1，远大于 seq_len(=1)
        kv_len = xk.shape[1]

        # 转成 SDPA 期望的 [bsz, heads, len, head_dim]
        xq = xq.transpose(1, 2)
        # GQA：kv_heads 少于 q heads，需要把每个 kv head 复制 n_rep 份与 q head 对齐。
        # 注意 repeat 只发生在 attention 计算前，cache 里存的仍然是未复制的 kv_heads，省显存。
        xk = repeat_kv(xk, self.n_rep).transpose(1, 2)
        xv = repeat_kv(xv, self.n_rep).transpose(1, 2)

        # 构造 mask。force=not self.flash_attn：手写 attention 分支不会自动处理因果性，
        # 所以非 flash 路径必须显式构造 mask（即使是 prefill 且无 padding）。
        attn_mask = self.build_attn_mask(
            bsz, seq_len, kv_len, attention_mask, xq.device, force=not self.flash_attn
        )

        if self.flash_attn:
            output = F.scaled_dot_product_attention(
                xq, xk, xv,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                # 只有「没有 mask 且 q_len == kv_len」时，才让 SDPA 自己造因果 mask。
                # decode 时 kv_len > seq_len(=1)，条件不成立 → is_causal=False，
                # 单个 query 对全部历史 kv 做全 attention，正是增量解码需要的行为。
                is_causal=self.is_causal and attn_mask is None and kv_len == seq_len,
            )
        else:
            # 手写 attention：decode 时 xq 是 [b, h, 1, d]，xk^T 是 [b, h, d, kv_len]，
            # 得到 [b, h, 1, kv_len] 的分数，即"当前 token 对每个历史位置"的注意力分数。
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float('-inf'))
            output = self.attn_dropout(F.softmax(scores.float(), dim=-1).type_as(xq)) @ xv

        # [b, h, seq_len, d] -> [b, seq_len, hidden_dim]
        # decode 时这里得到 [b, 1, hidden_dim]，就是当前 token 的 attention 输出。
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv
        
class FeedForward(nn.Module):
    def __init__(
            self,
            hidden_size: int,
            intermediate_size: int
        ):
        super().__init__()
        self.gate = nn.Linear(hidden_size,intermediate_size,bias=False)
        self.down = nn.Linear(intermediate_size, hidden_size,bias=False)
        self.up   = nn.Linear(hidden_size, intermediate_size,bias=False)
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor):
        x = self.act_fn(self.gate(x)) * self.up(x)
        return self.down(x)

class MOEFeedForward(nn.Module):
    """MoE FFN 占位（路由逻辑还没接上）。

    子类请把路由的 auxiliary loss 写到 self.aux_loss；
    """

    def __init__(
            self,
            hidden_size,
            num_experts,
            activated_experts,
            intermediate_size,
            router_aux_loss_coef,
        ):
        super().__init__()
        self.num_experts = num_experts
        self.activated_experts = activated_experts
        self.router_aux_loss_coef = router_aux_loss_coef
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList([FeedForward(hidden_size=hidden_size, intermediate_size=intermediate_size)
                                      for _ in range(num_experts)])
    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        scores = F.softmax(self.gate(x_flat),dim=-1)
        topk_weights, topk_idx = torch.topk(scores, k = self.activated_experts, dim=-1, sorted=False)
        if self.activated_experts > 1:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1,keepdim=True)+1e-20)
        else:
            top1 = torch.topk(F.softmax(self.gate(x_flat.detach()), dim=-1), k=1, dim=-1, sorted=False)[0]
            topk_weights = top1 - top1.detach() + 1.0

        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weights[mask].view(-1,1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                y[0,0] += 0

        if self.training and self.router_aux_loss_coef > 0:
            load = F.one_hot(token_idx, self.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.num_experts * self.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)

class DecoderBlock(nn.Module):
    def __init__(
            self,
            layer_id:int, 
            kv_heads: int,
            attn_heads: int,
            hidden_dim: int,
            intermediate_dim:int,
            norm_eps: float = 1e-6,
            dropout: float = 0,
            use_moe: bool = False,
            num_experts: int = 4,
            activated_experts: int = 1,
            router_aux_loss_coef: float = 5e-4
        ):
        super().__init__()
        self.attention = Attention(
            kv_heads=kv_heads,
            attn_heads=attn_heads,
            hidden_dim=hidden_dim,
            norm_eps=norm_eps,
            dropout=dropout,
        )
        self.pre_norm = RMSNorm(hidden_dim,eps=norm_eps)
        self.post_attention_norm = RMSNorm(hidden_dim,eps=norm_eps)
        if use_moe:
            self.mlp = MOEFeedForward(
                hidden_size=hidden_dim,
                num_experts=num_experts,
                activated_experts=activated_experts,
                intermediate_size=intermediate_dim,
                router_aux_loss_coef=router_aux_loss_coef
            )
        else:
            self.mlp = FeedForward(hidden_size=hidden_dim,intermediate_size=intermediate_dim)


    def forward(
            self, 
            hidden_states, 
            pos_embedding, 
            past_key_value=None, 
            use_cache=False, 
            attention_mask=None
        ):
        residual = hidden_states
        hidden_states, present_kv = self.attention(
            self.pre_norm(hidden_states),
            pos_embedding,
            past_key_value,
            use_cache,
            attention_mask
        )
        hidden_states += residual
        hidden_states = hidden_states + self.mlp(
            self.post_attention_norm(hidden_states)
        )
        return hidden_states, present_kv

class Model(nn.Module):
    def __init__(
            self, 
            layers:int ,
            vocab_size:int, 
            kv_heads: int,
            attn_heads: int,
            hidden_dim: int,
            intermediate_dim:int,
            max_position_embeddings: int,
            rope_base: int,
            rope_scaling = None,
            norm_eps: float = 1e-6,
            dropout: float = 0,
            use_moe: bool = False,
            num_experts: int = 4,
            activated_experts: int = 1,
            router_aux_loss_coef: float = 5e-4
        ):
        super().__init__()
        self.gradient_checkpointing = False
        self.embedding = nn.Embedding(vocab_size,hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            DecoderBlock(
                l,
                kv_heads=kv_heads,
                attn_heads=attn_heads,
                hidden_dim=hidden_dim,
                intermediate_dim=intermediate_dim,
                norm_eps=norm_eps,
                dropout=dropout,
                use_moe=use_moe,
                num_experts=num_experts,
                activated_experts=activated_experts,
                router_aux_loss_coef=router_aux_loss_coef
            )
            for l in range(layers)
        )
        self.norm = RMSNorm(hidden_dim,norm_eps)
        self.rope_dim = hidden_dim // attn_heads
        self.rope_end = max_position_embeddings
        self.rope_base = rope_base
        self.rope_scaling = rope_scaling
        self.register_buffer("freqs_cos", None, persistent=False)
        self.register_buffer("freqs_sin", None, persistent=False)
        self.rope_ready = False
        self.init_rope_buffers()

    def init_rope_buffers(self, device=None, dtype=None):
        if device is None:
            device = self.embedding.weight.device
        if dtype is None:
            dtype = self.embedding.weight.dtype
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=self.rope_dim,
            end=self.rope_end,
            rope_base=self.rope_base,
            rope_scaling=self.rope_scaling,
        )
        self.freqs_cos = freqs_cos.to(device=device, dtype=dtype)
        self.freqs_sin = freqs_sin.to(device=device, dtype=dtype)
        self.rope_ready = True

    def forward(
            self,
            input_ids, 
            attention_mask=None, 
            past_key_values=None, 
            use_cache=False, 
            inputs_embeds=None,
            **kwargs
        ):
        # 方便vision model透传
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("input_ids 和 inputs_embeds 必须且只能传一个")
        if inputs_embeds is not None:
            hidden_states = self.dropout(inputs_embeds)
            seq_len = hidden_states.shape[1]
        else:
            hidden_states = self.dropout(self.embedding(input_ids))
            seq_len = input_ids.shape[1]

        # 处理past_kv
        if past_key_values is not None and not isinstance(past_key_values, (list, tuple)):
            raise TypeError(
                f"past_key_values 需要 list[(k, v)]，收到 {type(past_key_values).__name__}；"
                "HF 的 DynamicCache 请先用 to_legacy_cache() 转换")
        if past_key_values is None:
            past_key_values = (None,) * len(self.layers)   # 元组，不额外占用/可共享
        elif len(past_key_values) != len(self.layers):
            raise ValueError(
                f"past_key_values 长度({len(past_key_values)})和层数({len(self.layers)})不一致，"
                "请确认传回来的是同一个模型")
        start_pos = 0
        for past in past_key_values:
            if past is not None:
                start_pos = past[0].shape[1]
                break
        # RoPE 表按需重建（正常训练/推理只在第一次 forward 触发一次）
        if (not self.rope_ready or self.freqs_cos is None
                or self.freqs_cos.is_meta
                or self.freqs_cos.device != hidden_states.device):
            self.init_rope_buffers(hidden_states.device, self.embedding.weight.dtype)
        if start_pos + seq_len > self.freqs_cos.shape[0]:
            raise ValueError(
                f"位置超出 RoPE 预计算范围：需要 [{start_pos}, {start_pos + seq_len})，"
                f"但只预计算了 {self.freqs_cos.shape[0]} 个位置（max_position_embeddings）。"
                "请增大 max_position_embeddings 或缩短输入/生成长度")
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_len], self.freqs_sin[start_pos:start_pos + seq_len])
        presents = []
        for layer, past_key_value in zip(self.layers, past_key_values):
            if self.gradient_checkpointing and self.training and not use_cache:
                # 前向不保存中间激活，反向传播时重算
                def _ckpt_fn(h, cos_t, sin_t, _layer=layer):
                    out, _ = _layer(h, (cos_t, sin_t), attention_mask=attention_mask)
                    return out
                hidden_states = checkpoint(
                    _ckpt_fn,
                    hidden_states,
                    position_embeddings[0],
                    position_embeddings[1],
                    use_reentrant=False,
                )
                present = None
            else:
                hidden_states, present = layer(
                    hidden_states,
                    position_embeddings,
                    past_key_value=past_key_value,
                    use_cache=use_cache,
                    attention_mask=attention_mask
                )
            presents.append(present) # 收集每层的kv cache
        hidden_states = self.norm(hidden_states)
        # 累加 MoE 的 aux loss；用 getattr 兜底，子类忘了定义 aux_loss 也不会崩
        aux_loss = hidden_states.new_zeros((), dtype=torch.float32)
        for layer in self.layers:
            if isinstance(layer.mlp, MOEFeedForward):
                aux_loss = aux_loss + getattr(layer.mlp, "aux_loss", 0.0)
        return hidden_states, presents, aux_loss

class CausalLMOutput:
    def __init__(self, logits=None, past_key_values=None, loss=None, aux_loss=None):
        self.logits = logits
        self.past_key_values = past_key_values
        self.loss = loss
        self.aux_loss = aux_loss

    def __getitem__(self, item):
        return (self.logits, self.past_key_values, self.loss)[item]


class TextModel(nn.Module):
    def __init__(
            self,
            layers:int ,
            vocab_size:int, 
            kv_heads: int,
            attn_heads: int,
            hidden_dim: int,
            intermediate_dim:int,
            max_position_embeddings: int,
            rope_base: int,
            rope_scaling = None,
            norm_eps: float = 1e-6,
            dropout: float = 0,
            use_moe: bool = False,
            num_experts: int = 4,
            activated_experts: int = 1,
            router_aux_loss_coef: float = 5e-4
        ):
        super().__init__()
        self.model = Model(
            layers=layers,
            vocab_size=vocab_size,
            kv_heads=kv_heads,
            attn_heads=attn_heads,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            max_position_embeddings=max_position_embeddings,
            rope_base=rope_base,
            rope_scaling=rope_scaling,
            norm_eps=norm_eps,
            dropout=dropout,
            use_moe=use_moe,
            num_experts=num_experts,
            activated_experts=activated_experts,
            router_aux_loss_coef=router_aux_loss_coef
        )
        self.model_head = nn.Linear(hidden_dim,vocab_size,bias=False)

    def forward(
            self, 
            input_ids, 
            attention_mask=None, 
            past_key_values=None, 
            use_cache=False, 
            logits_to_keep=0, 
            labels=None, 
            inputs_embeds=None,
            **kwargs
        ):
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, inputs_embeds=inputs_embeds, **kwargs)
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.model_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            if logits.size(1) != labels.size(1):
                raise ValueError(
                    f"labels 长度({labels.size(1)})和 logits 长度({logits.size(1)})不一致："
                    "训练时 logits_to_keep 必须为 0，不能只保留最后几个 token"
                )
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return CausalLMOutput(
            logits=logits, past_key_values=past_key_values, loss=loss, aux_loss=aux_loss)

    @torch.inference_mode()
    def generate(
            self, 
            inputs=None, 
            attention_mask=None, 
            max_new_tokens=8192, 
            temperature=0.85, 
            top_p=0.85, 
            top_k=50, 
            eos_token_id=None, 
            streamer=None, 
            use_cache=True, 
            do_sample=True, 
            repetition_penalty=1.0, 
            **kwargs
        ):

        input_ids = kwargs.pop("input_ids", inputs)
        if input_ids is None:
            raise ValueError("generate 需要传入 inputs（或 input_ids）")
        if not torch.is_tensor(input_ids):
            # 兼容 HF 的用法：list / tuple 也接受
            input_ids = torch.as_tensor(input_ids, dtype=torch.long)
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if attention_mask is not None and not torch.is_tensor(attention_mask):
            attention_mask = torch.as_tensor(attention_mask)
        if attention_mask is not None and attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)

        device = next(self.parameters()).device
        input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        past_key_values = kwargs.pop("past_key_values", None)
        if temperature <= 0:
            raise ValueError("temperature 必须 > 0；要贪心解码请用 do_sample=False")
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        if streamer: streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            # past_key_values 可能是 [None]*layers（例如 use_cache=False 时 forward 的
            # 返回值原样传回来），这时 [0] 是 None，不能直接取 [0][0]
            past_len = 0
            if past_key_values:
                first_past = past_key_values[0]
                if first_past is not None:
                    past_len = first_past[0].shape[1]
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            logits = outputs.logits[:, -1, :] / temperature
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            if top_k > 0:
                # top_k 不能超过词表大小，否则 torch.topk 直接报 index out of range
                k = min(top_k, logits.size(-1))
                logits[logits < torch.topk(logits, k)[0][..., -1, None]] = -float('inf')
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
                mask[..., 1:], mask[..., 0] = mask[..., :-1].clone(), 0
                logits[mask.scatter(1, sorted_indices, mask)] = -float('inf')
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        if streamer: streamer.end()
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids


class VisionProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim,out_dim),
            nn.GELU(),
            nn.Linear(out_dim,out_dim)
        )

    def forward(self, x):
        return self.mlp(x)

try:  # 既支持 `import model.model`，也支持直接运行本文件
    from .vision import load_siglip_vision_tower
except ImportError:  # pragma: no cover
    from vision import load_siglip_vision_tower


class VisionModel(TextModel):
    def __init__(
            self,
            vision_model_path: str,# google/siglip2-base-patch32-256
            image_token_id: int,
            layers:int ,
            vocab_size:int, 
            kv_heads: int,
            attn_heads: int,
            hidden_dim: int,
            intermediate_dim:int,
            max_position_embeddings: int,
            rope_base: int,
            rope_scaling = None,
            norm_eps: float = 1e-6,
            dropout: float = 0,
            use_moe: bool = False,
            num_experts: int = 4,
            activated_experts: int = 1,
            router_aux_loss_coef: float = 5e-4
        ):
        super().__init__(
            layers=layers, vocab_size=vocab_size, kv_heads=kv_heads, attn_heads=attn_heads,
            hidden_dim=hidden_dim, intermediate_dim=intermediate_dim,
            max_position_embeddings=max_position_embeddings, rope_base=rope_base,
            rope_scaling=rope_scaling, norm_eps=norm_eps, dropout=dropout,
            use_moe=use_moe, num_experts=num_experts, activated_experts=activated_experts,
            router_aux_loss_coef=router_aux_loss_coef
        )
        self.image_token_id = image_token_id
        # 纯 PyTorch 的视觉塔，权重直接从 safetensors 读，不经过 transformers
        self.vision_encoder, self.image_config = load_siglip_vision_tower(vision_model_path)
        self.vision_hidden_size = self.vision_encoder.hidden_size
        self.num_image_tokens = self.vision_encoder.num_patches
        self.vision_proj = VisionProjector(
            in_dim=self.vision_hidden_size, out_dim=hidden_dim)

    def train(self, mode: bool = True):
        super().train(mode)
        self.vision_encoder.eval()   # 冻结塔永远 eval，否则父类 .train() 会把它一起打开
        return self

    @torch.no_grad()
    def encode_frozen(self, pixel_values):
        """只跑冻结的视觉塔，返回 [N * P, C] 的特征（不带梯度）。"""
        vp = self.vision_encoder
        param = next(vp.parameters())
        feats = vp(pixel_values.to(device=param.device, dtype=param.dtype))  # [N, P, C]
        n, p, c = feats.shape
        if p != self.num_image_tokens:
            raise ValueError(
                f"视觉塔输出 {p} 个 token，但模板里每张图是 {self.num_image_tokens} 个 "
                "IMAGE_TOKEN_LEN：两者必须一致")
        return feats.reshape(n * p, c)

    def encode_images(self, pixel_values, dtype):
        """pixel_values: [N, 3, 256, 256] -> [N * P, out_dim]

        投影层必须留在 no_grad 外面，否则 vision_proj 永远拿不到梯度，
        训练时 loss 照降（文本塔在学），但视觉对齐完全没生效。
        """
        if pixel_values is None:
            return None
        feats = self.encode_frozen(pixel_values)
        return self.vision_proj(feats.to(dtype))

    def replace_vision_marker_embedding(self, input_ids, vision_embeds,
                                        inputs_embeds=None, image_token_id=None):
        token_id = self.image_token_id if image_token_id is None else image_token_id
        if inputs_embeds is None:
            inputs_embeds = self.model.embedding(input_ids)
        if vision_embeds is None:
            return inputs_embeds
        marker = input_ids.eq(token_id)
        if int(marker.sum()) != vision_embeds.shape[0]:
            raise ValueError(
                f"图像特征数({vision_embeds.shape[0]})和 <|image_pad|> 数({int(marker.sum())})不一致")
        inputs_embeds = inputs_embeds.clone()
        inputs_embeds[marker] = vision_embeds.to(inputs_embeds.dtype)
        return inputs_embeds

    def forward(
            self,
            input_ids: torch.Tensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
            use_cache: bool = False,
            logits_to_keep: Union[int, torch.Tensor] = 0,
            labels: Optional[torch.Tensor] = None,
            pixel_values: Optional[torch.FloatTensor] = None,
            vision_embeds: Optional[torch.Tensor] = None,
            image_token_id: Optional[int] = None,
            **kwargs
        ):
        if input_ids is None:
            raise ValueError("VisionModel.forward 需要 input_ids：要用它定位 <|image_pad|>")
        token_id = self.image_token_id if image_token_id is None else image_token_id

        inputs_embeds = self.model.embedding(input_ids)
        marker = input_ids.eq(token_id)

        # 只有 prefill 才可能有 image_pad。用 past 是否为空来判断，而不是
        # marker.any()：后者会每步触发一次 GPU->CPU 同步，而且在 use_cache=False
        # 的生成里会让每个 token 都重跑一遍视觉塔。
        has_past = past_key_values is not None and any(p is not None for p in past_key_values)
        if not has_past and bool(marker.any()):
            if vision_embeds is None:
                if pixel_values is None:
                    raise ValueError("序列里有 <|image_pad|> 但没传 pixel_values")
                vision_embeds = self.encode_images(pixel_values, dtype=inputs_embeds.dtype)
            inputs_embeds = self.replace_vision_marker_embedding(
                input_ids, vision_embeds, inputs_embeds, token_id)

        if labels is not None:
            labels = labels.clone()
            labels[marker] = -100   # 图像 token 不参与 loss

        return super().forward(
            input_ids=None,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            labels=labels,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )

    @torch.inference_mode()
    def generate(
            self,
            inputs=None,
            attention_mask=None,
            *,
            pixel_values: Optional[torch.FloatTensor] = None,
            **kwargs
        ):
        """带图生成。

        父类的 generate 每一步都会调 self.forward(...) 并原样透传 kwargs，
        所以这里先把图片编码一次，再把 vision_embeds 透传下去。

        pixel_values 是 keyword-only：父类签名里第 2 个位置参数是 attention_mask，
        写成 model.generate(prompt, pv) 会把图片当成 mask 传进去，报错完全看不出原因。
        """
        # 视觉塔只跑一次，把特征直接透传给每一步的 forward。
        # 否则 use_cache=False 时每个 token 都要重跑一遍 12 层视觉塔。
        vision_embeds = None
        if pixel_values is not None:
            dtype = next(self.parameters()).dtype
            vision_embeds = self.encode_images(pixel_values, dtype=dtype)

        return super().generate(
            inputs=inputs,
            attention_mask=attention_mask,
            vision_embeds=vision_embeds,
            **kwargs,
        )

