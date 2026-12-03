## omni
在 AI 业界，大家有一个"北极星"目标，即所谓的 Omni Model（全能模型）：

输入：任意模态的组合，可以是图、可以是视频、可以是语音，也可以是它们的混合，再加上一段文本指令；
输出：任意模态的组合，既能生成文字回答，也能生成图像、音频甚至视频。

要实现 Omni Model，面临两个核心问题：

问题一：如何输入非文本数据？

这是本讲的重点。文本天然有 BPE（Byte Pair Encoding，字节对编码）tokenizer（见第 2 章）把它切成 token，但像素、波形这些连续信号怎么变成 LLM 能"读"的向量？我们将看到两种主流路径：

- 连续表示：用 Vision Encoder 把图像直接编码成连续向量，再注入 LLM（LLaVA、Qwen-VL）；
- 离散表示：先把图像切成离散 token，再把 token 序列丢给 LLM（Chameleon）。

问题二：如何输出非文本数据？

本讲只做简要提及。当前主流方案是扩散模型（Diffusion Model），它能从纯噪声出发逐步去噪，最终生成图像、音频或视频。Transformer 在这里扮演"理解"和"控制信号生成"的角色，真正的"画笔"是扩散模型。这也是为什么本讲题目里强调 "Alignment"（对齐），即把语言模型的理解能力与扩散模型的生成能力对齐起来。

| 模态 | 最小单位   | token 化表示                           |
| :--- | :--------- | :------------------------------------- |
| 文本 | 字符       | 词片段（BPE）                          |
| 图像 | 像素       | 图像 patch（ViT）/ 离散 code（VQ-VAE） |
| 音频 | 波形采样点 | 短时频谱帧、离散 code                  |
| 视频 | 单帧像素   | 时空 patch                             |

多模态建模的核心哲学就是：**把一切模态都"翻译"成 token，然后交给 Transformer 这个"统一接口"进行处理**。这也是为什么 Transformer 在所有模态上都能 work，它不关心 token 来自哪里，只关心 token 之间的统计模式。

## clip

在 CLIP 出现之前，视觉领域的主流范式是这样的：研究人员人工标注一个超大规模分类数据集（如 ImageNet 有 120 万张图、1000 个类别），然后训练一个 ResNet（Residual Network，残差网络）去拟合这些标签。这是一个**监督学习**范式，标签是人工精心标注的、固定的。

然而 2020 年前后，语言模型领域发生了范式转变：GPT-2、GPT-3 证明了只要**从互联网上爬取海量文本，让模型自己预测下一个 token**，就能学到惊人的语言能力。这种"基础模型"（Foundation Model）范式不再依赖精心标注的数据集。

问题来了：**对图像来说，"爬取互联网"的对应物是什么？**

OpenAI 的研究者们给出了一个巧妙的答案：互联网上天然存在大量"图像-文本配对"（image-text pairs）。网页上每张图几乎都配有一段说明文字、相邻的标题、alt 属性等。CLIP 正是利用了这种"自然标注"。



### 目标函数

CLIP 的训练目标出奇地简洁。给定一批 $n$ 对 (image, text) 配对数据：

对每张图像 $I_i$，希望它与自己对应文本 $T_i$ 的相似度**远高于**与其他  $n-1$ 个文本 $T_j$ 的相似度；反过来对每个文本也类似。这相当于：

- 一个  $n$ **路分类问题**：对图像 $I_i$，从  $n$ 个候选文本中选出正确的 $T_i$；
- 另一个 $n$  **路分类问题**：对文本 $T_i$ ，从  $n$ 个候选图像中选出正确的 $I_i$。

两路损失加起来就是 CLIP 的总损失。本质上这就是把图文匹配**建模为矩阵分类**问题。

```python
import torch
import torch.nn.functional as F

def clip_loss(image_embeds, text_embeds, temperature):
    """
    image_embeds: [n, d]  图像特征（已归一化）
    text_embeds:  [n, d]  文本特征（已归一化）
    temperature:  标量    温度参数（可学习）
    """
    # 相似度矩阵：[n, n]
    logits = image_embeds @ text_embeds.T * temperature.exp()

    # 标签：对角线为正例
    labels = torch.arange(logits.size(0), device=logits.device)

    # 两个方向的交叉熵
    loss_i2t = F.cross_entropy(logits, labels)        # 图像→文本
    loss_t2i = F.cross_entropy(logits.T, labels)      # 文本→图像
    return (loss_i2t + loss_t2i) / 2
```



注意一个关键细节：**温度参数（temperature）是可学习的**。它控制了相似度分布的"尖锐程度"。小温度让分布更尖锐、强调最相似的对；大温度让分布更平滑、强调相对差异。CLIP 把温度放到 `exp()` 里，使其恒为正，避免手工调参。

>**为什么 batch size 必须大？**

> CLIP 的损失是在整个 batch 内做 softmax。如果 batch size 是 1，那就只有一个候选，分类问题退化为平凡情况；batch size 越大，"负样本"越多，模型学到的对比信号就越强。CLIP 训练时常用的 batch size 是 **32,768**。这个数字在 2021 年是相当惊人的规模。



### 数据规模与处理

OpenAI 当时爬取了约 **4 亿对 (图像, 文本)** 数据。注意，这个数据集**从未公开**，引发了社区对"用私有数据训练闭源模型"的广泛讨论。作为回应，**OpenCLIP** 复现并扩展了 CLIP：

- 数据源：[LAION-5B](https://arxiv.org/abs/2210.08402)（公开的 50 亿图文对）；
- 训练规模：在 5B 数据上训练，模型规模覆盖多个量级；
- 工程上甚至用 CLIP 自己来**过滤数据**。具体来说，先用一个小 CLIP 给所有数据打分，只保留置信度高的部分训练大 CLIP。这种"自举"（bootstrapping）虽然有效，但也可能放大原始数据的偏差。

**图像预处理**：

神经网络不喜欢"动态"的东西，而图像的原始分辨率五花八门。CLIP 的处理方式很直接：

1. 双三次插值（Bicubic）把短边缩放到 336px；
2. 中心裁剪成 336×336 的正方形；
3. 归一化后送入视觉编码器。

这个流程对 ImageNet 风格的"主体居中"图像很有效，但对文档截图、卫星图等多内容图像会丢失细节。这一问题在 15.4 节的 LLaVA OneVision 中得到了解决。



### 视觉编码器：Vision Transformer（ViT)

ViT 的核心思想是"把图像当成一串 token"：

1. 把图像切成固定大小的 patch（CLIP 默认是 14×14 像素）；
2. 每个 patch 线性投影成一个向量，这就是一个"视觉 token"；
3. 给所有 token 加上 **1D 位置编码**（实验证明 2D 位置编码相对 1D 并没有显著优势）；
4. 送入标准 Transformer encoder；
5. 最后用一个 **attention pooling** 层把所有 token 聚合成一个向量。

> **什么是 Attention Pooling？**
>
> 简单的做法是对所有 token 取平均（mean pooling），但 CLIP 团队发现用一个**可学习的 query 向量**对所有 token 做 attention 效果更好。换句话说，模型可以学会"重点关注哪些 patch"。这相当于给视觉编码器加了一个"软注意力"的输出层。

**CLIP 的最佳配置**：

- 视觉端：**ViT-L/14@336px**（Large 规模、14×14 patch、336×336 输入）；
- 文本端：GPT-2 风格的 Transformer（约 6300 万参数），输入是 `[BOS] + 文本 + [EOS]`，取 `[EOS]` 位置的最后一层激活作为整个文本的表示。

尽管 CLIP 影响深远，但它有几个明显短板：

- **设计目标是图像分类**，所以学到的特征偏"高层语义"，对细粒度信息（如 OCR、计数、空间关系）不敏感；
- **依赖超大 batch size**（32K 级别），小 batch 下性能急剧下降；
- **softmax 跨整个 batch 计算**，无法在数据子集上独立分解，并行化困难；
- 对图像中的**细粒度文本信息**（如文档、表格、字幕）几乎无能为力。

这些局限直接催生了下一节要介绍的 SigLIP，以及后续处理高分辨率的 AnyRes 等技术。



## SigLIP：让 CLIP 更高效的工程改进

CLIP 的损失本质是一个n路 softmax 分类问题。SigLIP 把它换成了**逐对的二分类问题**：

具体做法：

- 对角线元素（正样本对）→ 标签 = +1
- 非对角线元素（负样本对）→ 标签 = -1
- 用 **sigmoid 函数 + 二分类交叉熵**逐对计算损失



```python
def siglip_loss(image_embeds, text_embeds, temperature, bias):
    """
    与 CLIP 的关键区别：每对独立判定，无需 batch 内 softmax
    """
    logits = image_embeds @ text_embeds.T * temperature + bias
    targets = torch.diag(torch.full((logits.size(0),), -1.0))  # 反对角线
    targets.fill_diagonal_(1.0)  # 对角线为 +1
    loss = -F.logsigmoid(targets * logits)  # 每个元素独立算
    return loss.mean()
```



这个改动的"代码量"很小，但带来三个深远影响：

| 维度            | CLIP                                    | SigLIP                |
| :-------------- | :-------------------------------------- | :-------------------- |
| 损失类型        | 跨 batch 的 softmax CE（Cross-Entropy） | 每对独立的 sigmoid CE |
| batch size 影响 | 强耦合（改 batch = 改损失）             | 完全解耦              |
| 计算分解性      | 不可分解                                | 可按 pair 独立计算    |



### Loss 与 batch size 解耦

CLIP 的"必须用大 batch"是它工程上的最大痛点。为什么会这样？因为 CLIP 的负样本来自同一个 batch，batch 越大负样本越多，损失函数本身就在变。

SigLIP 的损失**对 batch size 不敏感**。原因是每对的损失是独立计算的，batch 只是把多个独立的 pair 堆在一起。实验发现：

- **小 batch（<16K）**：SigLIP 远优于 CLIP；
- **32K batch**：两者性能相当；
- **更大 batch**：SigLIP 略优但提升放缓。

这意味着对小团队、有限算力的研究者来说，SigLIP 是个"友好得多"的选择。



### 并行策略与训练效率

CLIP 的损失需要把整个 batch 的相似度矩阵算出来才能做 softmax，这在大规模分布式训练中是个瓶颈，因为所有 GPU 之间的 embedding 都要互相"看到"。

SigLIP 的天然分解性让**类似 DDP（Distributed Data Parallel）的并行策略**成为可能：

具体做法：

1. 每个 GPU 只算自己那部分 (image, text) pair 的 embedding；
2. 通过 **all-gather** 或 **轮转（shuffle）** 通信，让每个 GPU 拿到所有 pair 的 embedding；
3. 每个 GPU 独立计算自己那部分 pair 的 sigmoid 损失。

**训练效率的对比**：

| 模型   | 硬件        | 训练时间 |
| :----- | :---------- | :------- |
| CLIP   | 256 × TPUv3 | 10 天    |
| SigLIP | 32 × TPUv4  | **5 天** |

TPUv4 单卡算力其实不如 TPUv3，但 SigLIP 训练时间反而减半。原因是 SigLIP 用 32 卡就能跑出 CLIP 256 卡的效果（因为不需要那么大的 batch），整体通信开销和能耗都大幅下降。

**数据集（WebLI）**：

Google 训练 SigLIP 用的是 **WebLI（Web Language Image dataset）** 数据集：

- 规模：O(billion)（数十亿）对图文；
- 预处理：自动 OCR 提取图像中的文字；用模型打分保留 top 10% 高质量数据；
- 多语言：覆盖 **100 种语言**，这是 SigLIP 相对 CLIP 的另一个优势。

> **为什么 SigLIP 重要？**
>
> 它证明了**对比学习的目标函数还有优化空间**。CLIP 的 softmax 不是"唯一正确"的选择，sigmoid 这种更简单的损失在工程上反而更友好。这种"小改动带来大收益"是值得借鉴的工程哲学。



## VLM 架构：将图像注入语言模型

CLIP 学到了"图像-文本"的联合空间，但它的能力仅限于匹配和分类。换句话说，**它不会"读图说话"**。

**VLM（Vision-Language Model）** 才是当下多模态对话系统的标准形态。它的核心思想是：

> **把图像编码成向量，然后"塞进"语言模型，让语言模型基于图像内容生成自然语言回答。**

这一节我们以 LLaVA 系列为例，拆解 VLM 的标准范式。



### 标准范式：Encoder + Adapter + LM

几乎所有主流 VLM 都遵循一个三段式架构：



```
┌──────────────┐    ┌────────────┐    ┌──────────────────┐
│  Vision      │    │            │    │  Language        │
│  Encoder     │ ─► │  Adapter   │ ─► │  Model (LLM)     │
│  (CLIP/SigLIP)│   │  (W)       │    │  (Vicuna/Qwen)   │
└──────────────┘    └────────────┘    └──────────────────┘
   图像 → 视觉向量   维度对齐/特征转换   基于视觉条件生成文本
```

每个组件的角色：

1. **Vision Encoder**：把图像编码成一系列向量（通常是几百个 patch token）。一般直接用现成的 CLIP 或 SigLIP 权重，**冻结**不训练；
2. **Adapter/Projector**：一个小型的"桥梁"模块（线性层、MLP 或 cross-attention），把视觉向量"翻译"成 LLM 能理解的"伪文本 token"；
3. **Language Model**：预训练好的 LLM，接收"文本 token + 视觉 token"的混合序列，自回归生成回答。

这其实是一种**"mid-training"或"post-training"**。具体做法是：我们不动两个已经预训练好的大模块，只在中间"接一根线"，训练成本远低于从零训练一个多模态模型。



## 总结

**1. Transformer 是当之无愧的"统一接口"**

无论文本、图像、音频还是视频，Transformer 都是大规模下的"最优解"。多模态建模的核心挑战不是"用什么架构"，而是"如何把非文本模态塞进 Transformer"。

**2. CLIP 的方法论影响深远**

5 年前提出的对比学习 + 海量弱监督数据 + 零样本能力这套范式，至今仍是 VLM 的基石。SigLIP 的工程改进、Qwen-VL 的视觉编码器选择，都延续了这条路线。

**3. VLM = Encoder + Adapter + LM**

这个三段式范式统治了当前的开源 VLM 生态。LLaVA、Qwen-VL、InternVL 等模型虽然具体细节不同，但骨架高度相似。差异化竞争主要在**数据工程**、**训练流程**、**loss 设计**这些"软"层面。

**4. 理解与生成存在张力**

CLIP/SigLIP 只需要"高层语义"，所以 336×336 的低分辨率就够；但 OCR、文档分析需要"细粒度信息"，必须用 AnyRes 这样的高分辨率方案。同样，生成端不能简单用 VQ 离散化，必须用扩散模型保持连续信息。**没有一种万能方案**能同时满足所有需求。

**5. 离散化路线虽优雅但不实用**

Chameleon 的尝试让我们看清"全统一"的代价。文本和图像的统计差异太大，强行离散化会引入训练不稳定和信息损失。**连续表示 + 扩散生成**的组合在当下是更务实的选择。

**6. 数据是真正的护城河**

无论是 OpenAI 的 CLIP（4 亿未公开数据）、LLaVA 的 158K 合成对话、还是 Qwen 的多阶段训练数据，**数据规模和数据质量**始终是 VLM 性能的决定性因素。架构可以开源，训练细节可以复现，但**高质量数据**往往是各家的核心机密。

**7. 跨模态迁移是涌现现象**

LLaVA OneVision 展示的"单图训练 → 多图任务"、"单图 OCR → GUI Agent"等迁移能力，是基础模型范式最迷人的地方。**只要任务足够多、足够广，模型能自发学到跨任务的通用能力**。这与传统监督学习"一个模型一个任务"的范式形成鲜明对比。

**8. 工业级 VLM 越来越复杂**

Qwen3-VL 的 7 阶段训练、DeepStack 跨层注入、Interleaved M-RoPE……这些工程细节堆叠起来，已经让一个完整 VLM 的训练 pipeline 比早期 LLM 还要复杂。**未来多模态领域的突破，很可能来自这些系统性的工程优化**，而非单一架构创新。

