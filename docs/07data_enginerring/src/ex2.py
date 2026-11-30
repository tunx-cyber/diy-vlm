import torch
import numpy as np
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from typing import List

class AutoPerplexityFilter:
    def __init__(self, model_name='distilgpt2'):
        """
        初始化：distilgpt2是GPT-2的蒸馏版，体积更小，运行更快。
        """
        print(f"正在加载语言模型: {model_name}...")
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        # 语言模型：计算文本概率分布
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        # 开启显式Loss计算模式
        self.model.config.loss_type = "ForCausalLMLoss"
        # 设为评估模式
        self.model.eval()

        # 用于存储不同语种的校准阈值(字典结构)
        self.thresholds = {}

    def calculate_score(self, text: str) -> float:
        """
        核心数学计算：自动计算一段文本的困惑度(PPL)。
        公式：PPL = exp(Cross-Entropy-Loss)
        """
        # 将文本编码并转换为PyTorch张量
        inputs = self.tokenizer(text, return_tensors="pt")

        # 如果文本太短（Token数量少于或等于1），模型无法计算预测概率，返回最大困惑度
        if inputs['input_ids'].size(1) <= 1:
            return 999.9

        # 禁用梯度计算，节省显存并加快速度
        with torch.no_grad():
            # labels=inputs["input_ids"] 告诉模型我们要根据当前词预测下一个词
            outputs = self.model(**inputs, labels=inputs["input_ids"])
            # loss是交叉熵损失
            loss = outputs.loss
            # 困惑度是Loss的指数形式，反映了模型对这段话的“疑惑程度”
            ppl = torch.exp(loss).item()
        return ppl

    def calibrate(self, lang: str, sample_texts: List[str]):
        """
        CCNet核心校准：设定该语种的动态阈值。
        即便模型对某种语言天然不熟悉（导致PPL普遍偏高），
        通过分位数方法（Quantiles），我们依然能挑出该语种中“相对较好”的部分。
        """
        print(f"正在进行 [{lang}] 语种校准...")
        # 计算该语种样本集中每一条文本的 PPL
        scores = [self.calculate_score(t) for t in sample_texts]

        # 将样本按PPL从小到大排序，并取出33%和66%处的值
        # t1 (33.33%): 优质界限，低于此值的属于该语种中最像自然语言的部分
        t1 = np.percentile(scores, 33.33)
        # t2 (66.66%): 噪声界限，高于此值的通常被认为是格式混乱或乱码
        t2 = np.percentile(scores, 66.66)

        self.thresholds[lang] = (t1, t2)
        print(f"[{lang}] 校准完成 -> 优质界限: {t1:.2f}, 噪声界限: {t2:.2f}")

    def filter_text(self, lang: str, text: str) -> str:
        """
        执行分类：根据计算出的PPL与校准阈值进行比对。
        """
        score = self.calculate_score(text)

        # 容错：如果该语种没经过calibrate校准，则无法分类
        if lang not in self.thresholds:
            return f"PPL={score:.1f} (该语种尚未建立阈值标准)"

        t1, t2 = self.thresholds[lang]

        # 分类逻辑
        if score <= t1:
            return f"PPL={score:.1f} -> [优质] (符合模型分布的精华语料)"
        elif score <= t2:
            return f"PPL={score:.1f} -> [中等] (一般的自然语言)"
        else:
            return f"PPL={score:.1f} -> [噪声] (乱码、广告或非典型文本)"


# 模拟CCNet运行流水线
# 提供“黄金参考数据”（通常采样自维基百科），这些数据用于告诉模型：在这个语言里，什么样的文本是“正常”的。
zh_reference = [
    "人工智能是计算机科学的一个分支，旨在模拟人类智能。",
    "今天北京的天气非常晴朗，适合户外运动。",
    "深度学习模型需要大量的高质量标注数据进行训练。",
    "故宫是中国古代宫廷建筑的精华，每年吸引大量游客。",
    "Python 是一种广泛应用于数据分析和机器学习的编程语言。"
]

en_reference = [
    "Machine learning is the study of computer algorithms that improve automatically.",
    "The capital of France is Paris, known for its iconic Eiffel Tower.",
    "Quantum computing is a type of computation that harnesses collective properties.",
    "Healthy eating and regular exercise are key to a long life.",
    "Open-source software allows anyone to inspect, modify, and enhance the code."
]

# 初始化自动过滤器，此时会下载\加载模型，可能需要几分钟（视网速而定）
cleaner = AutoPerplexityFilter()

# 校准阈值CCNet的精华所在：“因地制宜”
cleaner.calibrate("zh", zh_reference)
cleaner.calibrate("en", en_reference)

# 测试实际抓取的网页数据
print("\n" + "=" * 60)
print(f"{'语种':<4} | {'文本片段':<25} | {'检测结果'}")
print("-" * 60)

test_data = [
    ("zh", "机器学习是研究计算机如何模拟人类学习行为的科学。"),
    ("zh", "123 !! #￥%…… 乱码测试456"),
    ("en", "Machine learning is the cornerstone of artificial intelligence."),
    ("en", "asdfghjkl qwert yuiop zxcvbnm"),
]

for lang, text in test_data:
    result = cleaner.filter_text(lang, text)
    # 截取前20个字符显示，方便观察表格
    short_text = text[:20] + "..." if len(text) > 20 else text
    print(f"{lang:<6} | {short_text:<28} | {result}")