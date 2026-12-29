import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. 基础组件：RMSNorm、位置编码、adaLN 调制工具
# ============================================================================

class RMSNorm(nn.Module):
    """SD 3.5 用于 QK-Norm 的均方根归一化，提升大模型高分辨率训练稳定性"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def get_2d_sincos_pos_embed(embed_dim: int, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
    """生成 2D 正弦余弦位置编码，输出形状 (1, grid_h * grid_w, embed_dim)"""
    assert embed_dim % 4 == 0, "embed_dim 必须能被 4 整除"
    half_dim = embed_dim // 2

    def get_1d_embed(dim: int, pos: torch.Tensor) -> torch.Tensor:
        omega = torch.arange(dim // 2, device=device, dtype=torch.float32) / (dim / 2.0)
        omega = 1.0 / (10000.0 ** omega)
        out = torch.einsum("m,d->md", pos.float(), omega)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    grid_y = torch.arange(grid_h, device=device)
    grid_x = torch.arange(grid_w, device=device)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    emb_y = get_1d_embed(half_dim, yy.reshape(-1))
    emb_x = get_1d_embed(half_dim, xx.reshape(-1))
    return torch.cat([emb_y, emb_x], dim=1).unsqueeze(0)


class TimestepEmbedder(nn.Module):
    """连续时间步正弦编码 + MLP"""
    def __init__(self, hidden_size: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.freq_dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return self.mlp(emb)


# ============================================================================
# 2. 16 通道 VAE（8x 空间下采样）
# ============================================================================

class VAEResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch, eps=1e-6)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_ch, eps=1e-6)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class VAESelfAttention(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.norm = nn.GroupNorm(32, ch, eps=1e-6)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=1)
        q = q.view(B, 1, C, H * W).transpose(-1, -2)
        k = k.view(B, 1, C, H * W).transpose(-1, -2)
        v = v.view(B, 1, C, H * W).transpose(-1, -2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).contiguous().view(B, C, H, W)
        return x + self.proj(out)


class SD35VAE(nn.Module):
    """
    SD 3.5 16 通道变分自编码器
    官方缩放常数: scale_factor = 1.5305, shift_factor = 0.0609
    """
    def __init__(self, in_channels: int = 3, latent_channels: int = 16, base_ch: int = 64):
        super().__init__()
        self.scale_factor = 1.5305
        self.shift_factor = 0.0609
        ch_mult = (1, 2, 4, 4)

        # Encoder: 3 次下采样 -> 8x 压缩
        enc_layers = [nn.Conv2d(in_channels, base_ch, 3, padding=1)]
        curr_ch = base_ch
        for i, m in enumerate(ch_mult):
            out_ch = base_ch * m
            enc_layers.append(VAEResBlock(curr_ch, out_ch))
            curr_ch = out_ch
            if i < len(ch_mult) - 1:
                enc_layers.append(nn.Conv2d(curr_ch, curr_ch, 3, stride=2, padding=1))
        enc_layers.extend([
            VAEResBlock(curr_ch, curr_ch),
            VAESelfAttention(curr_ch),
            VAEResBlock(curr_ch, curr_ch),
            nn.GroupNorm(32, curr_ch, eps=1e-6),
            nn.SiLU(),
            nn.Conv2d(curr_ch, latent_channels * 2, 3, padding=1),
        ])
        self.encoder = nn.Sequential(*enc_layers)

        # Decoder: 3 次上采样 -> 还原像素空间
        dec_layers = [
            nn.Conv2d(latent_channels, curr_ch, 3, padding=1),
            VAEResBlock(curr_ch, curr_ch),
            VAESelfAttention(curr_ch),
            VAEResBlock(curr_ch, curr_ch),
        ]
        for i, m in reversed(list(enumerate(ch_mult))):
            out_ch = base_ch * m
            dec_layers.append(VAEResBlock(curr_ch, out_ch))
            curr_ch = out_ch
            if i > 0:
                dec_layers.extend([
                    nn.Upsample(scale_factor=2.0, mode="nearest"),
                    nn.Conv2d(curr_ch, curr_ch, 3, padding=1),
                ])
        dec_layers.extend([
            nn.GroupNorm(32, curr_ch, eps=1e-6),
            nn.SiLU(),
            nn.Conv2d(curr_ch, in_channels, 3, padding=1),
        ])
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        mean, logvar = self.encoder(x).chunk(2, dim=1)
        std = torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
        z = mean + std * torch.randn_like(std)
        return (z - self.shift_factor) * self.scale_factor

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = z / self.scale_factor + self.shift_factor
        return self.decoder(z)


# ============================================================================
# 3. MMDiT 核心：联合注意力块 (含 QK-Norm 与可选双注意力分支)
# ============================================================================

class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        hidden = dim * mult
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MMDiTJointBlock(nn.Module):
    """
    SD 3.5 多模态联合 Transformer 块：
    - 文本流与图像流各自独立的 adaLN-Zero、QKV 投影、QK-Norm、FFN
    - 拼接后执行联合注意力 (Joint Attention)
    - 可选 use_dual_attn：实现 SD 3.5 Medium 在早期层中的额外图像自注意力分支
    """
    def __init__(self, dim: int, num_heads: int, use_dual_attn: bool = False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_dual_attn = use_dual_attn

        # 图像流 adaLN-Zero 参数 (双注意力时需 9 组调制参数，否则 6 组)
        num_x_mods = 9 if use_dual_attn else 6
        self.adaLN_x = nn.Sequential(nn.SiLU(), nn.Linear(dim, num_x_mods * dim))
        self.norm1_x = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2_x = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

        # 文本流 adaLN-Zero 参数 (6 组)
        self.adaLN_c = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.norm1_c = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2_c = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

        # 联合注意力的独立 QKV 投影与 QK-Norm
        self.to_qkv_x = nn.Linear(dim, dim * 3)
        self.to_qkv_c = nn.Linear(dim, dim * 3)
        self.norm_q_x = RMSNorm(self.head_dim)
        self.norm_k_x = RMSNorm(self.head_dim)
        self.norm_q_c = RMSNorm(self.head_dim)
        self.norm_k_c = RMSNorm(self.head_dim)

        self.to_out_x = nn.Linear(dim, dim)
        self.to_out_c = nn.Linear(dim, dim)

        # 可选：SD 3.5 Medium 图像流额外自注意力分支
        if use_dual_attn:
            self.norm_dual_x = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.to_qkv_dual_x = nn.Linear(dim, dim * 3)
            self.norm_q_dual_x = RMSNorm(self.head_dim)
            self.norm_k_dual_x = RMSNorm(self.head_dim)
            self.to_out_dual_x = nn.Linear(dim, dim)

        self.mlp_x = FeedForward(dim)
        self.mlp_c = FeedForward(dim)

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        B, N, _ = t.shape
        return t.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self, x: torch.Tensor, c: torch.Tensor, vec: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N_x, D = x.shape
        N_c = c.shape[1]

        # 1. 计算调制参数
        mods_x = self.adaLN_x(vec).chunk(9 if self.use_dual_attn else 6, dim=-1)
        shift_msa_x, scale_msa_x, gate_msa_x = mods_x[0], mods_x[1], mods_x[2]
        shift_mlp_x, scale_mlp_x, gate_mlp_x = mods_x[3], mods_x[4], mods_x[5]

        shift_msa_c, scale_msa_c, gate_msa_c, shift_mlp_c, scale_mlp_c, gate_mlp_c = (
            self.adaLN_c(vec).chunk(6, dim=-1)
        )

        # 2. 准备联合注意力 QKV + QK-Norm
        x_mod = modulate(self.norm1_x(x), shift_msa_x, scale_msa_x)
        c_mod = modulate(self.norm1_c(c), shift_msa_c, scale_msa_c)

        qx, kx, vx = [self._split_heads(t) for t in self.to_qkv_x(x_mod).chunk(3, dim=-1)]
        qc, kc, vc = [self._split_heads(t) for t in self.to_qkv_c(c_mod).chunk(3, dim=-1)]

        qx, kx = self.norm_q_x(qx), self.norm_k_x(kx)
        qc, kc = self.norm_q_c(qc), self.norm_k_c(kc)

        # 沿序列维度拼接：[Text, Image]
        q = torch.cat([qc, qx], dim=2)
        k = torch.cat([kc, kx], dim=2)
        v = torch.cat([vc, vx], dim=2)

        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(B, N_c + N_x, D)
        attn_c, attn_x = attn[:, :N_c], attn[:, N_c:]

        # 3. 残差更新
        x = x + gate_msa_x.unsqueeze(1) * self.to_out_x(attn_x)
        c = c + gate_msa_c.unsqueeze(1) * self.to_out_c(attn_c)

        # 可选：SD 3.5 图像流额外自注意力
        if self.use_dual_attn:
            shift_d, scale_d, gate_d = mods_x[6], mods_x[7], mods_x[8]
            x_d = modulate(self.norm_dual_x(x), shift_d, scale_d)
            qd, kd, vd = [self._split_heads(t) for t in self.to_qkv_dual_x(x_d).chunk(3, dim=-1)]
            qd, kd = self.norm_q_dual_x(qd), self.norm_k_dual_x(kd)
            attn_d = F.scaled_dot_product_attention(qd, kd, vd)
            attn_d = attn_d.transpose(1, 2).contiguous().view(B, N_x, D)
            x = x + gate_d.unsqueeze(1) * self.to_out_dual_x(attn_d)

        # 4. MLP 前馈层
        x = x + gate_mlp_x.unsqueeze(1) * self.mlp_x(modulate(self.norm2_x(x), shift_mlp_x, scale_mlp_x))
        c = c + gate_mlp_c.unsqueeze(1) * self.mlp_c(modulate(self.norm2_c(c), shift_mlp_c, scale_mlp_c))

        return x, c


class MMDiT(nn.Module):
    """Stable Diffusion 3.5 主干网络"""
    def __init__(
        self,
        in_channels: int = 16,
        patch_size: int = 2,
        hidden_size: int = 768,
        depth: int = 8,
        num_heads: int = 12,
        context_in_dim: int = 4096,
        pooled_in_dim: int = 2048,
        dual_attn_layers: int = 2,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size

        # 图像 Patch 嵌入
        self.x_embedder = nn.Conv2d(in_channels, hidden_size, kernel_size=patch_size, stride=patch_size)
        # 时间步 + 池化文本嵌入
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = nn.Sequential(
            nn.Linear(pooled_in_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        # 文本序列上下文投影
        self.context_embedder = nn.Linear(context_in_dim, hidden_size)

        # 堆叠 MMDiT 块（前 dual_attn_layers 层启用双注意力）
        self.blocks = nn.ModuleList([
            MMDiTJointBlock(hidden_size, num_heads, use_dual_attn=(i < dual_attn_layers))
            for i in range(depth)
        ])

        # 输出层：adaLN + 线性反投影
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.final_linear = nn.Linear(hidden_size, patch_size * patch_size * in_channels)

        self._init_weights()

    def _init_weights(self):
        # adaLN-Zero 零初始化，保证初始状态接近恒等映射
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_x[-1].weight)
            nn.init.zeros_(block.adaLN_x[-1].bias)
            nn.init.zeros_(block.adaLN_c[-1].weight)
            nn.init.zeros_(block.adaLN_c[-1].bias)
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.final_linear.weight)
        nn.init.zeros_(self.final_linear.bias)

    def unpatchify(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        p = self.patch_size
        c = self.in_channels
        x = x.view(x.shape[0], h, w, p, p, c)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.view(x.shape[0], c, h * p, w * p)

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        y_pooled: torch.Tensor,
    ) -> torch.Tensor:
        # 1. Patchify 与 2D 位置编码
        x = self.x_embedder(x)  # (B, D, H//p, W//p)
        h, w = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)  # (B, h*w, D)
        pos_emb = get_2d_sincos_pos_embed(self.hidden_size, h, w, x.device)
        x = x + pos_emb

        # 2. 条件向量与文本序列投影
        vec = self.t_embedder(timestep) + self.y_embedder(y_pooled)
        c = self.context_embedder(context)

        # 3. 多模态 Transformer 主干
        for block in self.blocks:
            x, c = block(x, c, vec)

        # 4. 最终层调制与 Unpatchify
        shift, scale = self.final_adaLN(vec).chunk(2, dim=-1)
        x = modulate(self.final_norm(x), shift, scale)
        x = self.final_linear(x)
        return self.unpatchify(x, h, w)


# ============================================================================
# 4. 极简纯 PyTorch 三文本编码器接口 (CLIP-L + CLIP-G + T5-XXL 结构模拟)
# ============================================================================

class SimpleTransformerTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, max_len: int, dim: int, num_layers: int = 2, num_heads: int = 4):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=num_heads, dim_feedforward=dim * 4, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        h = self.token_emb(input_ids) + self.pos_emb[:, :seq_len]
        return self.encoder(h)


class SD35TextConditioner(nn.Module):
    """
    对齐 SD 3.5 的三文本编码器输出维度：
    - CLIP-L (768d) + CLIP-G (1280d) -> 拼接池化向量 y_pooled (2048d)
    - 序列特征: [CLIP拼接补零至4096d, T5-XXL (4096d)] -> context (B, L_clip + L_t5, 4096)
    注：为便于单机演示，此处内部维度可按需缩放，但对外严格保持 2048 / 4096 接口。
    """
    def __init__(self, vocab_size: int = 1000, max_len: int = 32):
        super().__init__()
        self.clip_l = SimpleTransformerTextEncoder(vocab_size, max_len, dim=256)
        self.clip_g = SimpleTransformerTextEncoder(vocab_size, max_len, dim=256)
        self.t5_xxl = SimpleTransformerTextEncoder(vocab_size, max_len, dim=256)

        self.proj_l = nn.Linear(256, 768)
        self.proj_g = nn.Linear(256, 1280)
        self.proj_t5 = nn.Linear(256, 4096)

    def forward(self, clip_ids: torch.Tensor, t5_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat_l = self.proj_l(self.clip_l(clip_ids))      # (B, L_c, 768)
        feat_g = self.proj_g(self.clip_g(clip_ids))      # (B, L_c, 1280)
        feat_t5 = self.proj_t5(self.t5_xxl(t5_ids))      # (B, L_t, 4096)

        # 池化向量（取序列均值/EOS 位置模拟）
        y_pooled = torch.cat([feat_l[:, -1], feat_g[:, -1]], dim=-1)  # (B, 2048)

        # 序列特征拼接：CLIP 特征拼成 2048 维后补零至 4096 维
        clip_cat = torch.cat([feat_l, feat_g], dim=-1)                # (B, L_c, 2048)
        clip_padded = F.pad(clip_cat, (0, 4096 - 2048))               # (B, L_c, 4096)
        context = torch.cat([clip_padded, feat_t5], dim=1)            # (B, L_c + L_t, 4096)
        return context, y_pooled


# ============================================================================
# 5. Rectified Flow (Flow Matching) 训练与 Euler 采样器
# ============================================================================

class RectifiedFlowScheduler:
    """SD 3.5 流匹配调度器，支持 Logit-Normal 采样与分辨率时间步偏移 (Shift)"""
    def __init__(self, shift: float = 3.0):
        self.shift = shift

    def _apply_shift(self, t: torch.Tensor) -> torch.Tensor:
        return (self.shift * t) / (1.0 + (self.shift - 1.0) * t)

    def training_loss(
        self,
        model: MMDiT,
        x0: torch.Tensor,
        context: torch.Tensor,
        y_pooled: torch.Tensor,
    ) -> torch.Tensor:
        B = x0.shape[0]
        # Logit-Normal 采样集中于中间信噪比区域
        u = torch.sigmoid(torch.randn(B, device=x0.device))
        t = self._apply_shift(u)

        t_view = t.view(B, 1, 1, 1)
        noise = torch.randn_like(x0)
        z_t = (1.0 - t_view) * x0 + t_view * noise
        target_v = noise - x0

        pred_v = model(z_t, t * 1000.0, context, y_pooled)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample(
        self,
        model: MMDiT,
        shape: tuple[int, int, int, int],
        context: torch.Tensor,
        y_pooled: torch.Tensor,
        uncond_context: torch.Tensor,
        uncond_y_pooled: torch.Tensor,
        num_steps: int = 20,
        guidance_scale: float = 4.5,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        # 从 t=1.0 纯高斯噪声出发，逐步积分至 t=0.0
        z = torch.randn(shape, device=device)
        sigmas = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
        sigmas = self._apply_shift(sigmas)

        B = shape[0]
        for i in range(num_steps):
            t_curr = sigmas[i]
            dt = sigmas[i] - sigmas[i + 1]
            t_batch = torch.full((B,), t_curr * 1000.0, device=device)

            # Classifier-Free Guidance (CFG)
            v_uncond = model(z, t_batch, uncond_context, uncond_y_pooled)
            v_cond = model(z, t_batch, context, y_pooled)
            v = v_uncond + guidance_scale * (v_cond - v_uncond)

            # Euler 一步更新: z_{t - dt} = z_t - dt * v
            z = z - dt * v

        return z


# ============================================================================
# 6. 端到端测试：训练单步 + 采样生成验证
# ============================================================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 实例化各模块 (以轻量超参验证完整数据流)
    vae = SD35VAE(in_channels=3, latent_channels=16, base_ch=32).to(device)
    text_encoder = SD35TextConditioner(vocab_size=1000, max_len=16).to(device)
    mmdit = MMDiT(
        in_channels=16,
        patch_size=2,
        hidden_size=384,
        depth=4,
        num_heads=6,
        dual_attn_layers=2,
    ).to(device)
    scheduler = RectifiedFlowScheduler(shift=3.0)

    # 模拟训练数据 (B=2, 3x64x64 图像 -> 16x8x8 潜变量)
    images = torch.randn(2, 3, 64, 64, device=device)
    clip_ids = torch.randint(0, 1000, (2, 16), device=device)
    t5_ids = torch.randint(0, 1000, (2, 16), device=device)

    # 1) 训练前向与反向传播
    with torch.no_grad():
        latents = vae.encode(images)
    context, y_pooled = text_encoder(clip_ids, t5_ids)

    loss = scheduler.training_loss(mmdit, latents, context, y_pooled)
    loss.backward()
    print(f"Training Loss (Flow Matching): {loss.item():.4f} | Latent shape: {latents.shape}")

    # 2) 推理采样（含 CFG）与 VAE 解码
    mmdit.eval()
    uncond_context = torch.zeros_like(context[:1])
    uncond_y = torch.zeros_like(y_pooled[:1])

    sampled_latents = scheduler.sample(
        model=mmdit,
        shape=(1, 16, 8, 8),
        context=context[:1],
        y_pooled=y_pooled[:1],
        uncond_context=uncond_context,
        uncond_y_pooled=uncond_y,
        num_steps=10,
        guidance_scale=4.5,
        device=device,
    )
    decoded_images = vae.decode(sampled_latents)
    print(f"Sampled Image shape: {decoded_images.shape}")