# 词袋n-gram获取函数
def get_ngrams(tokens, n):
    """
    生成n-gram词组，这是FastText捕捉词序的关键。
    """
    ngrams = []
    for i in range(len(tokens)):
        for j in range(1, n + 1): # 循环生成 1-gram到n-gram
            if i + j <= len(tokens):
                # 将词组拼接成字符串，作为特征
                ngrams.append(" ".join(tokens[i:i + j]))
    return ngrams

def hash_ngrams(tokens, num_buckets, ngram):
    """
    哈希映射
    """
    ngrams = get_ngrams(tokens, ngram)
    # 对每一个生成的特征求hash并取模，得到对应的Embedding索引
    return torch.tensor([hash(g) % num_buckets for g in ngrams], dtype=torch.long)

def hash_ngrams(tokens, num_buckets, ngram):
    ngrams = get_ngrams(tokens, ngram)
    # 使用内置hash并取模，转化为Tensor格式
    return torch.tensor([hash(g) % num_buckets for g in ngrams], dtype=torch.long)

class TextDataset(Dataset):
    """
    数据封装：将原始文本转化为哈希索引序列。
    """
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = torch.tensor(labels)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # 预处理：统一转小写并按空格分词
        tokens = self.texts[idx].lower().split()
        # 将词和n-gram映射为哈希桶索引
        hashed_ids = hash_ngrams(tokens, num_buckets, ngram)
        label = self.labels[idx]
        return hashed_ids, label

def collate_fn(batch):
    """
    整理函数：因为每句话包含的n-gram数量不同，需要对齐长度才能放入Batch训练。
    """
    # 找到当前Batch中最长的序列长度
    max_len = max(len(x[0]) for x in batch)
    padded = []
    labels = []

    for hashed_ids, label in batch:
        # 计算需要填充的长度
        pad_len = max_len - len(hashed_ids)
        # 在序列末尾填充0
        padded_ids = F.pad(hashed_ids, (0, pad_len), value=0)
        padded.append(padded_ids)
        labels.append(label)
    # 堆叠[Batch_Size, Max_Len]形状的张量
    return torch.stack(padded), torch.tensor(labels)

class FastTextClassifier(nn.Module):
    def __init__(self, num_buckets, embed_dim, num_classes):
        super().__init__()
        # 嵌入层：包含所有哈希桶的词向量矩阵，随机初始化并在训练中学习
        self.embedding = nn.Embedding(num_buckets, embed_dim)
        
        # 全连接层：直接将平均后的嵌入向量映射到类别概率（线性分类）
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # 查表：[Batch_Size, Seq_Len] -> [Batch_Size, Seq_Len, Embed_Dim]
        # 将每个哈希索引变成一个特征向量
        embedded = self.embedding(x)          
        
        # 平均池化将句子中所有词和n-gram的向量求平均，得到句子的全局表示
        # 这种做法忽略了远距离词序，但在文本分类任务中极其高效
        avg_embedded = embedded.mean(dim=1)   # [Batch_Size, Embed_Dim]
        
        # 输出层：计算每个类别的得分 (Logits)
        logits = self.fc(avg_embedded)        
        return logits