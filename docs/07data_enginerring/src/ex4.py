import mmh3
from typing import List, Set

# 文本 → k-Shingling
def text_to_set(text: str, k=2) :
    """
    k-shingling，将文本转为集合
    """
    return {text[i:i+k] for i in range(len(text) - k + 1)}

def jaccard(A: Set[str], B: Set[str]):
    return len(A & B) / len(A | B)

# 示例文本
text1 = "今天天气真好，我很想出去散步"
text2 = "今天天气很好，我想去散步"
A = text_to_set(text1)
B = text_to_set(text2)
print("真实Jaccard相似度:", jaccard(A, B))

# MinHash
def minhash_signature(S: Set[str], n_hash: int):
    """
    为集合生成MinHash签名
    """
    sig = []
    for seed in range(n_hash):
        sig.append(min(mmh3.hash(x, seed) for x in S))
    return sig

# 参数
b = 30
r = 2
n_hash = b * r
sigA = minhash_signature(A, n_hash)
sigB = minhash_signature(B, n_hash)

# LSH Band切分+exact match
def lsh_candidate(sigA, sigB, b, r) -> bool:
    """
    判断两个签名是否在LSH中成为候选对
    """
    for i in range(b):
        start = i * r
        end = start + r
        bandA = sigA[start:end]
        bandB = sigB[start:end]

        # band级别exact match
        if bandA == bandB:
            print(f"命中band:{i}")
            return True
    return False

is_candidate = lsh_candidate(sigA, sigB, b, r)
print("是否成为LSH候选相似对:", is_candidate)
# “是否成为LSH候选相似对”就是两个文档通过LSH过滤器后，是否需要进入精确相似度计算阶段。