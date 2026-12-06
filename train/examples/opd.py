import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


class PromptDataset(Dataset):
    def __init__(self, prompts: list[str]):
        self.prompts = prompts

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return self.prompts[idx]


@dataclass
class RolloutBatch:
    full_ids: torch.Tensor             # [B, prompt_len + gen_len]
    full_attention_mask: torch.Tensor  # [B, prompt_len + gen_len]
    response_mask: torch.Tensor        # [B, gen_len]
    prompt_len: int


class RolloutEngine(ABC):
    @abstractmethod
    def sync_weights(self, student_model: torch.nn.Module) -> None:
        """将最新的学生模型（或 LoRA）权重同步到推理引擎。"""
        pass

    @abstractmethod
    def generate(self, prompts: list[str]) -> RolloutBatch:
        """批量生成 rollout 结果。"""
        pass

    def close(self) -> None:
        pass


class TransformersRolloutEngine(RolloutEngine):
    """基于 HuggingFace transformers 的批量推理引擎（直接支持 LoRA / PeftModel）。"""

    def __init__(
        self,
        student_model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        device: torch.device,
        max_prompt_len: int = 512,
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        top_p: float = 0.95,
    ):
        self.model = student_model
        self.tokenizer = tokenizer
        self.device = device
        self.max_prompt_len = max_prompt_len
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

    def sync_weights(self, student_model: torch.nn.Module) -> None:
        # 推理与训练共享同一份 PyTorch 模型引用，无需额外同步
        pass

    @torch.no_grad()
    def generate(self, messages: list[list[dict]]) -> RolloutBatch:
        """
        Args:
            messages: 一个 batch 的对话列表，每个对话为 messages 格式，
                例如: [[{"role": "user", "content": "..."}, ...], ...]

        Returns:
            RolloutBatch
        """
        self.model.eval()
        prev_use_cache = self.model.config.use_cache
        self.model.config.use_cache = True

        # 1) 用 chat template 把每条 messages 渲染成 prompt 文本（带生成提示符）
        prompts: list[str] = [
            self.tokenizer.apply_chat_template(
                conv,
                tokenize=False,
                add_generation_prompt=True,
            )
            for conv in messages
        ]

        # 2) 左 padding，批量 tokenize
        self.tokenizer.padding_side = "left"
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_prompt_len,
        ).to(self.device)

        prompt_len = inputs["input_ids"].size(1)

        # 3) 批量生成
        sequences = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            temperature=self.temperature,
            top_p=self.top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        self.model.config.use_cache = prev_use_cache

        # 4) 构造 response mask（截到第一个 EOS，含 EOS）
        response_ids = sequences[:, prompt_len:]
        bsz, gen_len = response_ids.shape

        is_eos = response_ids == self.tokenizer.eos_token_id
        eos_idx = torch.full((bsz,), gen_len, dtype=torch.long, device=self.device)
        has_eos = is_eos.any(dim=1)
        eos_idx[has_eos] = is_eos[has_eos].int().argmax(dim=1)

        seq_indices = torch.arange(gen_len, device=self.device).unsqueeze(0)
        response_mask = (seq_indices <= eos_idx.unsqueeze(1)).float()

        full_attention_mask = torch.cat(
            [inputs["attention_mask"], response_mask.long()], dim=1
        )

        return RolloutBatch(
            full_ids=sequences,
            full_attention_mask=full_attention_mask,
            response_mask=response_mask,
            prompt_len=prompt_len,
        )


class VLLMRolloutEngine(RolloutEngine):
    """基于 vLLM 的批量推理引擎，通过动态加载 LoRA adapter 实现每步权重同步。"""

    def __init__(
        self,
        base_model_name: str,
        tokenizer: AutoTokenizer,
        device: torch.device,
        use_lora: bool = True,
        lora_rank: int = 16,
        max_prompt_len: int = 512,
        max_new_tokens: int = 256,
        temperature: float = 1.0,
        top_p: float = 0.95,
        gpu_memory_utilization: float = 0.45,
        dtype: str = "bfloat16",
    ):
        from vllm import LLM, SamplingParams

        self.tokenizer = tokenizer
        self.device = device
        self.use_lora = use_lora
        self.max_prompt_len = max_prompt_len

        self._tmp_dir = tempfile.mkdtemp(prefix="opd_vllm_lora_")
        self._lora_step = 0
        self._current_lora_path: Optional[str] = None

        self.llm = LLM(
            model=base_model_name,
            dtype=dtype,
            enable_lora=use_lora,
            max_lora_rank=lora_rank if use_lora else 16,
            max_loras=2,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self.sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
            stop_token_ids=[tokenizer.eos_token_id],
        )

    def sync_weights(self, student_model: torch.nn.Module) -> None:
        if not self.use_lora:
            raise NotImplementedError(
                "全量微调建议使用 TransformersRolloutEngine 或通过 vLLM 权重热加载接口同步。"
            )
        assert isinstance(student_model, PeftModel), "VLLMRolloutEngine(use_lora=True) 需要 PeftModel"

        # 清理上一步的临时目录，仅保留当前步，递增 lora_int_id 避免命中旧缓存
        if self._current_lora_path and os.path.exists(self._current_lora_path):
            shutil.rmtree(self._current_lora_path, ignore_errors=True)

        self._lora_step += 1
        self._current_lora_path = os.path.join(self._tmp_dir, f"lora_step_{self._lora_step}")
        student_model.save_pretrained(self._current_lora_path)

    def generate(self, messages: list[dict]) -> RolloutBatch:
        from vllm.lora.request import LoRARequest
        prompts: list[str] = [
                self.tokenizer.apply_chat_template(
                    conv,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for conv in messages
            ]
        # 先独立编码为无 padding 的 token_ids，避免 vLLM 为左填充浪费 KV Cache
        encoded = self.tokenizer(
            prompts,
            truncation=True,
            max_length=self.max_prompt_len,
            padding=False,
        )
        prompt_id_lists: list[list[int]] = encoded["input_ids"]
        vllm_inputs = [{"prompt_token_ids": ids} for ids in prompt_id_lists]

        lora_request = None
        if self.use_lora and self._current_lora_path is not None:
            lora_request = LoRARequest(
                lora_name=f"student_lora_{self._lora_step}",
                lora_int_id=self._lora_step,
                lora_path=self._current_lora_path,
            )

        outputs = self.llm.generate(
            vllm_inputs,
            sampling_params=self.sampling_params,
            lora_request=lora_request,
            use_tqdm=False,
        )
        resp_id_lists = [list(out.outputs[0].token_ids) for out in outputs]

        # 组装成与 TransformersRolloutEngine 一致的张量格式：prompt 左填充 + response 右填充
        pad_id = self.tokenizer.pad_token_id
        bsz = len(prompt_id_lists)
        prompt_len = max(len(p) for p in prompt_id_lists)
        gen_len = max(max(len(r) for r in resp_id_lists), 1)

        prompt_ids = torch.full((bsz, prompt_len), pad_id, dtype=torch.long, device=self.device)
        prompt_attn = torch.zeros((bsz, prompt_len), dtype=torch.long, device=self.device)
        response_ids = torch.full((bsz, gen_len), pad_id, dtype=torch.long, device=self.device)
        response_mask = torch.zeros((bsz, gen_len), dtype=torch.float, device=self.device)

        for i, (p_ids, r_ids) in enumerate(zip(prompt_id_lists, resp_id_lists)):
            p_len = len(p_ids)
            prompt_ids[i, prompt_len - p_len :] = torch.tensor(p_ids, dtype=torch.long, device=self.device)
            prompt_attn[i, prompt_len - p_len :] = 1

            r_len = len(r_ids)
            if r_len > 0:
                response_ids[i, :r_len] = torch.tensor(r_ids, dtype=torch.long, device=self.device)
                response_mask[i, :r_len] = 1.0

        full_ids = torch.cat([prompt_ids, response_ids], dim=1)
        full_attention_mask = torch.cat([prompt_attn, response_mask.long()], dim=1)

        return RolloutBatch(
            full_ids=full_ids,
            full_attention_mask=full_attention_mask,
            response_mask=response_mask,
            prompt_len=prompt_len,
        )

    def close(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

'''
Sampled Token
# 教师 & 学生各返回 [B, gen_len]
token_nll = F.cross_entropy(logits.reshape(-1, V), target_ids.reshape(-1), reduction="none")
# loss（蒙特卡洛策略梯度）
advantage = (teacher_logps - student_logps).detach()
loss = -(advantage * student_logps * mask).sum() / total_tokens

Full Vocab（全词表精确 KL）
# 教师 & 学生各返回 [B, gen_len, V]
teacher_logprobs = F.log_softmax(teacher_logits, dim=-1)
student_logprobs = F.log_softmax(student_logits, dim=-1)

# 直接算全词表逆向 KL: sum(P_student * (log P_student - log P_teacher))
student_probs = student_logprobs.exp()
token_kl = (student_probs * (student_logprobs - teacher_logprobs)).sum(dim=-1)  # [B, gen_len]
loss = (token_kl * mask).sum() / total_tokens

Top-K（局部近似全词表）
# 教师侧：从 teacher_logprobs [B, gen_len, V] 提取 Top-K
topk_t_logps, topk_ids = torch.topk(teacher_logprobs, k=64, dim=-1)  # [B, gen_len, 64]

# 学生侧：只取这 64 个词的概率
student_logprobs = F.log_softmax(student_logits, dim=-1)
topk_s_logps = student_logprobs.gather(dim=-1, index=topk_ids)       # [B, gen_len, 64]

# 在 Top-K 维度上算逆向 KL（简化版，严谨实现会补上 1 - sum(topk) 的 tail 桶）
token_kl = (topk_s_logps.exp() * (topk_s_logps - topk_t_logps)).sum(dim=-1)
loss = (token_kl * mask).sum() / total_tokens
'''
def get_response_logprobs(
    model: AutoModelForCausalLM,
    full_ids: torch.Tensor,
    full_attention_mask: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """教师侧与学生侧共用的 logprob 计算函数，保持不变。"""
    position_ids = full_attention_mask.long().cumsum(dim=-1) - 1
    position_ids.masked_fill_(full_attention_mask == 0, 0)

    outputs = model(
        input_ids=full_ids,
        attention_mask=full_attention_mask,
        position_ids=position_ids,
        use_cache=False,
    )

    logits = outputs.logits[:, prompt_len - 1 : -1, :].float()
    target_ids = full_ids[:, prompt_len:]

    token_nll = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        target_ids.reshape(-1),
        reduction="none",
    )
    return -token_nll.view(target_ids.shape)


def build_student_model(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    use_lora: bool = True,
    lora_rank: int = 16,
    lora_alpha: int = 32,
):
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    if use_lora:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(model, lora_config)
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    return model


def train_opd(
    student_model_name: str,
    teacher_model_name: str,
    prompts: list[str],
    engine_type: str = "transformers",  # "transformers" 或 "vllm"
    use_lora: bool = True,
    lora_rank: int = 16,
    rollout_batch_size: int = 8,
    train_micro_batch_size: int = 4,
    epochs: int = 1,
    lr: float = 1e-4,
    kl_coef: float = 1.0,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(student_model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. 初始化学生模型（支持 LoRA）与冻结的教师模型（transformers）
    student_model = build_student_model(
        student_model_name, device, dtype, use_lora=use_lora, lora_rank=lora_rank
    )

    teacher_model = AutoModelForCausalLM.from_pretrained(
        teacher_model_name, torch_dtype=dtype
    ).to(device)
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)

    # 2. 初始化推理引擎
    if engine_type == "transformers":
        rollout_engine: RolloutEngine = TransformersRolloutEngine(
            student_model=student_model,
            tokenizer=tokenizer,
            device=device,
        )
    elif engine_type == "vllm":
        rollout_engine = VLLMRolloutEngine(
            base_model_name=student_model_name,
            tokenizer=tokenizer,
            device=device,
            use_lora=use_lora,
            lora_rank=lora_rank,
        )
    else:
        raise ValueError(f"Unsupported engine_type: {engine_type}")

    trainable_params = [p for p in student_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr)
    dataloader = DataLoader(
        PromptDataset(prompts), batch_size=rollout_batch_size, shuffle=True
    )

    try:
        for epoch in range(epochs):
            for step, batch_prompts in enumerate(dataloader):
                # 同步最新 LoRA 权重并执行批量 rollout
                rollout_engine.sync_weights(student_model)
                batch = rollout_engine.generate(list(batch_prompts))

                # 教师侧保持不变：用 transformers 计算逐 token logprob
                teacher_logps_list = []
                with torch.no_grad():
                    for i in range(0, batch.full_ids.size(0), train_micro_batch_size):
                        t_logps = get_response_logprobs(
                            teacher_model,
                            batch.full_ids[i : i + train_micro_batch_size],
                            batch.full_attention_mask[i : i + train_micro_batch_size],
                            batch.prompt_len,
                        )
                        teacher_logps_list.append(t_logps)
                teacher_logps = torch.cat(teacher_logps_list, dim=0)

                # 学生侧反向传播更新（仅更新 LoRA 或全量可训练参数）
                student_model.train()
                optimizer.zero_grad()

                total_tokens = batch.response_mask.sum().clamp(min=1.0)
                total_loss_val = 0.0
                total_kl_val = 0.0

                for i in range(0, batch.full_ids.size(0), train_micro_batch_size):
                    mb_ids = batch.full_ids[i : i + train_micro_batch_size]
                    mb_attn = batch.full_attention_mask[i : i + train_micro_batch_size]
                    mb_resp_mask = batch.response_mask[i : i + train_micro_batch_size]
                    mb_teacher_logps = teacher_logps[i : i + train_micro_batch_size]

                    mb_student_logps = get_response_logprobs(
                        student_model, mb_ids, mb_attn, batch.prompt_len
                    )

                    advantage = (mb_teacher_logps - mb_student_logps).detach()
                    loss = (
                        -(kl_coef * advantage * mb_student_logps * mb_resp_mask).sum()
                        / total_tokens
                    )
                    loss.backward()

                    with torch.no_grad():
                        total_loss_val += loss.item()
                        approx_kl = (
                            (mb_student_logps - mb_teacher_logps) * mb_resp_mask
                        ).sum().item() / total_tokens.item()
                        total_kl_val += approx_kl

                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

                print(
                    f"[{engine_type}] Epoch {epoch} | Step {step} | "
                    f"Loss: {total_loss_val:.4f} | Reverse KL: {total_kl_val:.4f}"
                )
    finally:
        rollout_engine.close()


if __name__ == "__main__":
    s_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B").to("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    sample_prompts = [
        [{"role": "user", "content": "Explain on-policy distillation in one paragraph."}],
        [{"role": "user", "content": "Write a Python function to compute Fibonacci numbers."}],
        [{"role": "user", "content": "What is the difference between forward KL and reverse KL?"}],
        [{"role": "user", "content": "Summarize the benefits of KV caching during LLM decoding."}],
    ]
    rollout = TransformersRolloutEngine(
        student_model=s_model,
        tokenizer=tokenizer,
        device="cuda:0",
        max_new_tokens=512
    )
    res= rollout.generate(sample_prompts)
    res = tokenizer.decode(res.full_ids)
    for r in res:
        print(r)
    # train_opd(
    #     student_model_name="Qwen/Qwen3.5-0.8B",
    #     teacher_model_name="Qwen/Qwen3.5-2B",
    #     prompts=sample_prompts,
    #     engine_type="transformers",  # 切换 "transformers" 或 "vllm"
    #     use_lora=True,
    #     rollout_batch_size=8,
    #     train_micro_batch_size=4,
    # )