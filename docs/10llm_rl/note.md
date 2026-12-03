## PPO 的演化过程
[参考](/docs/rl.md)

## dpo
DPO 的成功原因在于它消除了 PPO 的诸多复杂性且表现良好：移除了 PPO 中的奖励模型（原本用于提供奖励信号），摒弃了所有策略优化相关机制（比如重要性比率）。回归基础本质，对优质结果计算对数损失执行正向梯度更新，对劣质结果计算对数损失执行负向梯度更新。

DPO 把“强化学习”变成了“带权重的监督学习”，而且只需要一对“好/差”答案，就能让模型学会“像好的，别像差的”。DPO 的数据收集通常以 SFT 后的模型作为推理模型：用户输入 prompt，模型对同一问题多次采样，再由人工或强模型标注出好的答案和不好的答案。

在 RLHF 中，PPO 通过奖励模型来优化模型生成的输出，但需要训练价值网络（Value Network）、进行多轮策略更新，还要处理 PPO 的梯度剪切与 KL 正则；这些步骤对大模型来说计算成本高、训练复杂。DPO 提出直接使用偏好对进行优化，不需要 RL 循环，也不需要复杂的价值网络训练。

---
Step 1：先写一条“偏好概率”
假设模型的输出背后有一个看不见的“奖励” $r(x,y)$ 。人类说“我喜欢 $y_w$ 胜过 $y_l$ “，在 Bradley–Terry 模型里，这一偏好出现的概率为：

$$
P(win) = \sigma(r(x,y_w)-r(x,y_l))
$$

$\sigma$ 是s型函数，把差值压到 0~1。

---
Step 2：DPO 的优化目标
给定同一个 prompt x 的两段生成结果 $y_1$ 和 $y_2$，并有人工或模型标注的偏好，DPO 的目标是让模型生成偏好文本的概率更高，直接优化概率比：

$$
r(x,y) = \beta \ln \frac{\pi_\theta(y|x)}{\pi_{ref}(y|x)} + C(x)
$$

其中 $C(x) = \beta \log Z(x)$ 只与 prompt 有关。得到

$$
P(win) = \sigma(\beta \ln \frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} -\beta \ln \frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)})
$$

---

Step 3：最大似然 -> 最小化负对数

我们想让“人类偏好”被模型猜中的概率最大，于是：

$$
\mathcal L_{dpo} = -\ln \sigma(\beta \ln \frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} -\beta \ln \frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)})
$$

---

Step 4：训练流程
- 数据准备：收集 prompt 和对应的生成输出对，然后标注好和坏。
- 概率计算：将每个输出输入大模型，计算生成概率 $\pi_\theta (y|x)$，可以把各 token 的对数概率累加得到序列概率。
- 计算损失：使用 DPO 损失函数，通过反向传播直接优化大模型参数。
- 迭代训练：批量计算偏好对损失，梯度更新模型参数；不需要价值网络，也不需要 RL 环节。

#### 变种
SimPO: 直接去掉参考模型省显存。核心思想是不再和“旧模型”比，而是让“好答案的平均对数概率”直接大于“差答案的平均对数概率”，并且要求好答案领先一个 margin。它做了两处简单修改：一是对对数概率按回复长度归一化（这个思路后续还会出现），二是移除了参考策略。虽然这跳出了 DPO 基于策略比值的推导框架，但更纯粹地体现了加权优质、降权劣质的思想。

长度归一化 DPO，防止模型靠“写长文”作弊。核心思想是把概率换成平均每 token 的概率，再比大小；长文不再天然占优。

## grpo

GRPO 的目标函数
$$
\mathcal J(\theta) = \mathbb E [q \sim P(Q), \{o_i\}_{i=1}^{G} \sim \pi_{\theta_{old}}(O|q)] \frac{1}{G}\sum_{i=1}^G(\min(\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)}A_i,clip(\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)},1-\epsilon,1+\epsilon)A_i)- \beta \mathbb D_{KL}(\pi_\theta || \pi_{ref})
$$

min(...)部分：是 PPO 的经典裁剪目标函数，用于更新策略 $\pi_\theta$
- $\frac{\pi_\theta(o_i|q)}{\pi_{\theta_{old}}(o_i|q)}$ 是新旧策略的概率比。
- $A_i$ 是第i个输出的 $o_i$ 的“优势”，这是 GRPO 最大的创新点。
- clip(...) 是 PPO 的裁剪机制，防止策略更新过大。

β 是控制 KL 惩罚强度的超参数。

GRPO 与 PPO 两者的目标函数结构非常相似，都包含概率比和裁剪。核心区别在于 A 的来源：

- PPO: A 是通过价值网络 V(s) 和 GAE 计算出来的，这是一个复杂且资源密集的过程。
- GRPO: A 是通过组内 z-score 计算出来的，这是一个简单、快速、无需额外模型的过程。

KL的计算
$$
\mathbb D_{KL} (\pi_\theta || \pi_{ref}) = \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - \log \frac{\pi_{ref}(o_i|q)}{\pi_\theta(o_i|q)} - 1
$$

这是一个近似的 KL 散度公式。

组内 z-score 优势
$$
A_i = \frac{r_i-\text{mean}(\{r_1, r_2,...r_G\})}{\text{std}(\{r_1, r_2,...r_G\})}
$$

这是 GRPO 的灵魂所在！它完全抛弃了 PPO 中复杂的 GAE 计算。

如何计算？
- 对于每一个问题 q，从旧策略获得一组G个回复
- 用奖励模型或可验证规则，为这 G 个回复分别打分，得到一组奖励
- 计算这组奖励的均值（mean）和标准差（std）。
- 然后获得优势 $A_i$



参考代码
```python
def compute_pg_loss(
    policy_model: Union[DeepSpeedEngine, PreTrainedModel], # 当前要训练的语言模型
    batch: Dict[str, torch.Tensor], # 一个包含训练数据的字典
    total_response_len: torch.Tensor, # 一个包含训练数据的字典
    TEMPERATURE: float, # 生成时的温度参数（影响 log-prob 计算）
    KL_COEFFICIENT: float, # 控制 KL 惩罚强度的超参数
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute the policy gradient loss with KL penalty between policy and reference models.

    This function:
    1. Calculates KL divergence penalty between the models
    2. Computes policy gradient loss using advantages
    3. Combines the losses with KL coefficient

    Args:
        policy_model: The model being trained
        batch: Dictionary containing:
            - input_ids: Tensor of shape [batch_size, seq_len]
            - attention_mask: Tensor of shape [batch_size, seq_len]
            - labels: Tensor of shape [batch_size, seq_len] with -100 for ignored positions
            - advantages: Tensor of shape [batch_size, seq_len]
            - ref_log_probs: Tensor of shape [batch_size, seq_len-1]
        total_response_len: Total number of valid tokens in the batch. This is a scalar tensor.

    Returns:
        Tuple containing:
            - loss: Combined policy gradient and KL penalty loss (scalar tensor)
            - metrics: Dictionary with detailed loss components:
                - policy_loss: Pure policy gradient loss
                - kl_penalty: KL divergence penalty
                - entropy: Policy entropy
    """

    # 1. 从 batch 中提取关键张量
    input_ids = batch["input_ids"]  # [batch_size, seq_len]，完整序列（prompt + response）
    attention_mask = batch["attention_mask"]  # [batch_size, seq_len]，指示有效 token
    labels = batch["labels"]  # [batch_size, seq_len]，通常与 input_ids 相同或右移一位
    labels_mask = batch["labels_mask"]  # [batch_size, seq_len]，1 表示该位置是 response token，0 表示 prompt 或 padding
    advantages = batch["advantages"]  # [batch_size, seq_len]，每个 token 的“优势”值（来自组内归一化）
    ref_logps = batch["ref_log_probs"]  # [batch_size, seq_len-1]，参考模型在 response token 上的 log-prob（长度比 input_ids 少 1）

    # 2. 构建模型输入
    model_inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "labels_mask": labels_mask,
    }

    # 3. 计算当前策略的 token log-probabilities
    logps = compute_token_log_probs(policy_model, model_inputs, TEMPERATURE)  # 让 policy_model 对 input_ids 做前向传播，得到每个 token 的 log-probability，输出形状是 [batch_size, seq_len-1]，因为模型预测的是 input_ids[1:]

    # 4. 对齐 mask 并计算 KL 惩罚项
    labels_mask = labels_mask[..., 1:].to(logps.dtype)  # 将 labels_mask 也右移一位，与 logps 对齐，只保留 response token 的 mask，输出形状是 [batch_size, seq_len-1]，
    
    # 直接计算 KL 需要对整个词汇表求和（sum(p * log(p/q))），计算量极大。使用了 Bregman divergence 的一种近似，而这个近似只依赖于 logps 和 ref_logps（即 token-level 的 log-prob），非常高效。
    ref_logratio = ref_logps - logps
    kl_penalty = torch.exp(ref_logratio) - 1 - ref_logratio  # [batch_size, seq_len-1]
    kl_penalty = kl_penalty * labels_mask  # [batch_size, seq_len-1]，只对 response token 计算 KL 惩罚，忽略 prompt

    # 5. 计算辅助统计量（不参与梯度）
    with torch.no_grad():
        entropy = -logps.sum() / labels_mask.sum()  # scalar
        zero_advantages = close_to_zero(advantages[..., 1:], labels_mask)  # scalar

    # 6. 计算策略梯度损失
    policy_loss = -logps * advantages[..., 1:]  # [batch_size, seq_len-1]，advantages[..., 1:]取 advantage 从第 2 个 token 开始，与 logps 对齐
    policy_loss = policy_loss * labels_mask  # [batch_size, seq_len-1]

    # 7. 组合总损失并归一化
    loss = (policy_loss + KL_COEFFICIENT * kl_penalty).sum() / total_response_len  # 将策略损失和 KL 惩罚加权求和，除以 total_response_len，将总损失归一化为每个有效 token 的平均损失，使 loss 值在不同 batch size 下可比。

    # 8. 构建返回的指标字典
    metrics = {
        "policy_loss": policy_loss.sum().item() / total_response_len.item(),
        "kl_penalty": kl_penalty.sum().item() / total_response_len.item(),
        "entropy": entropy.item() / total_response_len.item(),
        "zero_advantages_ratio": zero_advantages.item() / total_response_len.item(),
    }

    return loss, metrics
```

在 GRPO 中，优势（Advantage）的计算过程极其简单，其核心就是“组内 z-score 归一化”，并且为了数值稳定，添加了一个微小的常数 1e-4。下面使其实现代码：

```python
# 1. 数据校验与分组

assert len(all_generations) == len(all_finish_reasons) # all_generations 是模型生成的所有回复，all_finish_reasons 是每个回复的结束原因（如 "stop" 或 "length"），samples 是原始输入样本
assert len(all_generations) == len(samples) * GENERATIONS_PER_SAMPLE # GENERATIONS_PER_SAMPLE 是一个超参数，表示对每个输入样本 sample，要生成多少个不同的回复（例如 3 个）。所以总回复数 = 样本数 × 每样本生成数。

# 将所有生成的回复按样本分组。例如，如果 GENERATIONS_PER_SAMPLE=3，那么 groups = [[0,1,2], [3,4,5], ...]，其中 [0,1,2] 对应第一个样本生成的三个回复
groups = [
    list(range(i, i + GENERATIONS_PER_SAMPLE)) for i in range(0, len(all_generations), GENERATIONS_PER_SAMPLE)
]

# 2. 初始化存储变量

all_query_token_ids, all_responses_token_ids, all_samples, all_rewards = [], [], [], []
stats = { "response_lengths": [], "rewards": [], "non_stop_rate": [], }

# 3. 核心循环：对每个样本及其生成的回复组进行处理
# 对于当前样本 sample，获取它对应的 group_indices（如 [0,1,2]），然后提取出该组的结束原因、token ID 和解码后的文本
for sample, group_indices in zip(samples, groups):
    finish_reasons = [all_finish_reasons[i] for i in group_indices]
    response_token_ids = [all_generations[i] for i in group_indices]
    responses = tokenizer.batch_decode(response_token_ids, skip_special_tokens=False)

    # 对组内的每一个回复 resp，调用 compute_reward 函数计算其奖励分数。compute_reward 是你自定义的函数，比如判断数学题是否答对、代码是否能运行等
    rewards_and_metrics = [compute_reward(resp, sample, EOS_TOKEN) for resp in responses]
    rewards, reward_metrics = zip(*rewards_and_metrics) # zip(*rewards_and_metrics) 将 (reward, metrics) 元组解包成两个列表：rewards 和 reward_metrics

    # 4. 关键步骤：计算组内归一化的“优势” (Advantages)
    rewards = np.array(rewards)
    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4) # rewards - rewards.mean()：计算每个回复的奖励相对于组内平均值的偏差; 除以组内标准差，得到 z-score; 当组内所有奖励都相同时（标准差为 0），直接除以 0 会导致 NaN 错误。加上一个极小的常数 1e-4 可以避免这种情况，保证计算稳定

    # 将每个回复的标量优势值 resp_adv 扩展为一个序列，使其长度与回复的 token 数相同,目的是为了让优势信号可以与每个 token 的 log-probability 对齐，从而计算策略梯度损失
    per_token_advantages = [[adv] * len(resp) for adv, resp in zip(advantages, response_token_ids)]

    # 5. 收集最终数据并返回
    # 将当前组的数据（奖励、样本、token ID）追加到全局列表中，以便后续统一处理
    all_query_token_ids.extend([sample["input_ids"]] * GENERATIONS_PER_SAMPLE)
    all_responses_token_ids.extend(response_token_ids)
    all_advantages.extend(per_token_advantages)

    # 记录一些有用的统计信息，如平均奖励、未正常结束的比例、回复长度等
    stats["rewards"].extend(rewards)
    stats["non_stop_rate"].extend([fr != "stop" for fr in finish_reasons])
    stats["response_lengths"].extend([len(ids) for ids in response_token_ids])

    for rm in reward_metrics:
        for k, v in rm.items():
            stats.setdefault(f"reward_metrics/{k}", []).append(v)

# 将所有数据打包成一个字典 episodes 返回，供后续的 compute_pg_loss 函数使用
episodes = {
        "all_query_token_ids": all_query_token_ids,
        "all_response_token_ids": all_responses_token_ids,
        "all_advantages": all_advantages,
    }

    return episodes, stats
```

