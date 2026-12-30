import torch
from torch.utils.data import Dataset, DistributedSampler

from data.mmap_jsonl import MMapJsonl
from model.template import apply_chat_template, IMAGE_PAD_TOKEN, IMAGE_TOKEN_LEN, chat_markers
from model.vision import preprocess_images


class ResumeSampler(DistributedSampler):
    """保持 DistributedSampler 的打乱和补齐顺序，跳过已训练的样本。"""
    start_index = 0

    def __iter__(self):
        size = len(self.dataset)
        start = self.rank + self.start_index * self.num_replicas
        if start >= self.total_size:
            return
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            dtype = torch.int32 if size < 2**31 else torch.int64
            # NumPy 视图与 CPU 张量共享内存，避免 tolist() 为每个索引创建 Python 对象。
            indices = torch.randperm(size, generator=generator, dtype=dtype, device="cpu").numpy()
        else:
            indices = range(size)
        for i in range(start, self.total_size, self.num_replicas):
            yield int(indices[i % size])


class ChatDatasetBase(Dataset):
    """Pretrain / SFT 的公共部分：读 jsonl -> 渲染 -> tokenize -> 图片预处理。

    image_config 传 model.vision.SiglipImageConfig；没有图片时可以是 None。
    样本里有图却没传 image_config 会直接报错，避免静默丢掉视觉信息。
    """

    def __init__(self, data_path: str, tokenizer, max_len: int, image_config=None):
        self.data = MMapJsonl(data_path)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.image_config = image_config
        self.pad_token_id = tokenizer.pad_token_id
        self.image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_PAD_TOKEN)

    # ---------------- 内部工具 ----------------
    def truncate_keep_images(self, ids: list) -> list:
        if len(ids) <= self.max_len:
            return ids
        ids = ids[: self.max_len]
        # 截断可能正好切在一张图的 IMAGE_TOKEN_LEN 个 <|image_pad|> 中间。
        # 留着缺口会让视觉特征数和 pad 数对不上，forward 里必然报错；
        # 这里把这截不完整的尾巴整段丢掉，样本仍是一条合法的短样本。
        tail = len(ids)
        while tail > 0 and ids[tail - 1] == self.image_token_id:
            tail -= 1
        if (len(ids) - tail) % IMAGE_TOKEN_LEN:
            ids = ids[:tail]
        return ids

    def encode_text(self, text: str) -> list:
        ids = self.tokenizer(text, add_special_tokens=False).input_ids
        return self.truncate_keep_images(ids)

    def to_pixel_values(self, images):
        if not images:
            return None
        if self.image_config is None:
            raise ValueError(
                "样本里包含图片，但构造 Dataset 时没有传 image_config，"
                "无法做 resize/normalize")
        cfg = self.image_config
        return preprocess_images(
            images, image_size=cfg.image_size, mean=cfg.mean, std=cfg.std,
            resample=cfg.resample)

    def build_sample(self, ids: list, labels: list, pixel_values):
        if not ids:
            # 整行都是空的（例如 content 为空）：attention_mask 会全 0，
            # softmax 全是 -inf -> NaN，直接把整个 loss 污染掉。用单个 eos 兜底。
            ids = [self.tokenizer.eos_token_id]
            labels = list(ids)
        if len(ids) > self.max_len:
            raise ValueError(
                f"样本长度({len(ids)})超过 max_len({self.max_len})：encode_text 应该已经截断过")
        # 这里不 padding，交给 collate_fn 按 batch 内最长样本动态补齐，省掉大量无用的 pad 计算。
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),  # model 内部会自己往后 shift 一个 token
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
            "pixel_values": pixel_values,
            "pad_token_id": self.pad_token_id,
        }

    def __getitem__(self, index):
        return self.process_one_sample(self.data[index])

    def __len__(self):
        return len(self.data)


class PretrainDataset(ChatDatasetBase):
    """预训练数据集。

    jsonl 每行两种形式：
        {"messages": [{"role": "", "content": ""}], "tools": []}   视觉信息以 part 形式嵌在 messages 里
        {"text": "..."}                                            纯文本
    """

    def process_one_sample(self, sample: dict):
        if "messages" in sample:
            bos, _ = chat_markers(self.tokenizer)
            res = apply_chat_template(sample["messages"], sample.get("tools"),
                                      tokenizer=self.tokenizer)
            text, images = res["inputs"], res["pixel_vals"]
            text = text[len(f"{bos}assistant\n"):]
        elif "text" in sample:
            text, images = sample["text"], []
        else:
            raise KeyError(f"样本既没有 messages 也没有 text: {list(sample)[:5]}")

        ids = self.encode_text(text)
        # 只把补齐出来的位置设成 -100；真实文本里的 <|endoftext|> 不该被误屏蔽
        return self.build_sample(ids, ids, self.to_pixel_values(images))


class SFTDataset(ChatDatasetBase):
    """SFT：只在 assistant 回复段（<|im_start|>assistant\\n ... <|im_end|>）上算 loss。"""

    def __init__(self, data_path: str, tokenizer, max_len: int, image_config=None):
        super().__init__(data_path, tokenizer, max_len, image_config)
        bos, eos = chat_markers(tokenizer=tokenizer)
        self.bos_id = tokenizer(f"{bos}assistant\n", add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f"{eos}\n", add_special_tokens=False).input_ids
        if not self.bos_id or not self.eos_id:
            raise ValueError("assistant 的起始/结束标记分词为空，检查 tokenizer")

    def generate_labels(self, ids: list) -> list:
        labels = [-100] * len(ids)
        n_bos, n_eos = len(self.bos_id), len(self.eos_id)
        i = 0
        while i <= len(ids) - n_bos:
            if ids[i:i + n_bos] != self.bos_id:
                i += 1
                continue
            start = i + n_bos
            end = start
            while end <= len(ids) - n_eos and ids[end:end + n_eos] != self.eos_id:
                end += 1
            stop = min(end + n_eos, len(ids))   # 把 <|im_end|> 也算进 loss
            for j in range(start, stop):
                labels[j] = ids[j]
            i = stop
        return labels

    def process_one_sample(self, sample: dict):
        res = apply_chat_template(sample["messages"], sample.get("tools"),
                                  tokenizer=self.tokenizer)
        
        ids = self.encode_text(res["inputs"])
        labels = self.generate_labels(ids)
        return self.build_sample(ids, labels, self.to_pixel_values(res["pixel_vals"]))


def collate_fn(batch: list) -> dict:
    """动态 padding 到 batch 内最长样本，并把图片拼成 [sum_images, 3, H, W]。

    拼图的顺序 == 样本顺序，和 input_ids 里 <|image_pad|> 的展平顺序一致，
    所以模型侧一次索引赋值就能全部填上，不用逐样本循环。
    """
    pad_token_id = batch[0]["pad_token_id"]
    max_len = max(b["input_ids"].size(0) for b in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        n = b["input_ids"].size(0)
        input_ids[i, :n] = b["input_ids"]
        labels[i, :n] = b["labels"]
        attention_mask[i, :n] = b["attention_mask"]
    pixel_values = [b["pixel_values"] for b in batch if b["pixel_values"] is not None]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "pixel_values": torch.cat(pixel_values, dim=0) if pixel_values else None,
    }
