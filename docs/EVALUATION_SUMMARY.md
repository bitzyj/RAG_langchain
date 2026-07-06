# 检索评测说明

评测集位于 `eval/retrieval_eval.jsonl`，每条样本包含问题、来源文档和原文证据锚点。脚本会先按当前切片策略生成 chunks，再根据证据锚点定位相关 chunk，最后统计检索结果是否命中相关 chunk。

## 指标含义

- `Hit@K`：Top-K 结果里是否至少命中一个相关 chunk。
- `Precision@K`：Top-K 结果中相关 chunk 的比例。
- `Recall@K`：相关 chunk 被 Top-K 找回的比例。
- `MRR@K`：第一个相关 chunk 越靠前，分数越高。

## 如何解读结果

如果 BM25 高于 vector，通常说明问题和原文关键词重合度高，或者向量模型对当前中文专业文本的语义区分能力不足。

如果 hybrid 高于单路检索，说明 BM25 和 vector 的召回结果互补，RRF 融合有价值。

如果 `Hit@10` 高但 `Hit@1/3` 低，说明召回到了正确资料，但排序不够好，下一步应重点做 rerank 或调权重。

如果简单关键词问题都召回差，优先检查 embedding 接口、向量维度、相似度排序方向、chunk 和向量是否一一对应。
