# 实验记录模板

每次调整文档、切片、embedding 模型、检索模式或 RRF 权重后，建议按下面格式记录，方便面试时说明“我如何迭代优化 RAG 系统”。

## 基本信息

- 日期：
- 实验目标：
- 文档版本：
- 评测集版本：
- Embedding 模型：
- 检索模式：`vector` / `bm25` / `hybrid`

## 参数

```env
RAG_CHUNK_SIZE=
RAG_CHUNK_OVERLAP=
RAG_TOP_K=
RAG_RETRIEVAL_CANDIDATE_K=
RAG_RRF_K=
RAG_RRF_VECTOR_WEIGHT=
RAG_RRF_BM25_WEIGHT=
```

## 指标

| K | Hit | Precision | Recall | MRR |
| ---: | ---: | ---: | ---: | ---: |
| 1 |  |  |  |  |
| 3 |  |  |  |  |
| 5 |  |  |  |  |
| 10 |  |  |  |  |

## 错误样本分析

- Top-10 完全未命中的问题：
- 召回到了但排序靠后的问题：
- 可能原因：
- 下一步改进：

## 结论

本轮实验是否优于上一个版本：

是否值得保留：
