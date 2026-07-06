# 架构说明

本项目是一个基于 LangChain 的企业知识库 RAG 问答系统，用来练习从文档入库、混合检索、Prompt 组装到大模型回答的完整链路。

## 核心流程

```mermaid
flowchart LR
    A["data/documents 中文长文档"] --> B["Document Loader"]
    B --> C["RecursiveCharacterTextSplitter"]
    C --> D["DashScope Embeddings"]
    D --> E["FAISS Vector Store"]
    C --> F["BM25Retriever"]
    E --> G["Vector Retriever"]
    F --> H["EnsembleRetriever / Weighted RRF"]
    G --> H
    H --> I["PromptTemplate"]
    I --> J["ChatClient"]
    J --> K["Answer + Citations"]
```

## 模块职责

- `app/document_loader.py`：读取 `txt/md` 文档，并转成 LangChain `Document`。
- `app/text_splitter.py`：用 `RecursiveCharacterTextSplitter` 切分长文本，并生成稳定的 `chunk_id`。
- `app/embeddings.py`：实现 LangChain `Embeddings` 接口，支持教学版 hash embedding 和 DashScope embedding。
- `app/rag_chain.py`：封装建库、加载索引、BM25、向量检索、Hybrid 检索和 LCEL 问答链。
- `app/llm.py`：用 OpenAI-compatible Chat Completions 调用聊天模型。
- `app/api.py`：提供 `/index`、`/ask`、`/health`、`/index/status`。
- `scripts/03_evaluate_retrieval.py`：按评测集计算 Hit、Precision、Recall、MRR。

## 检索模式

- `vector`：使用 FAISS 向量检索，适合语义相近但关键词不完全一致的问题。
- `bm25`：使用 BM25 关键词检索，适合问题中包含原文关键词的场景。
- `hybrid`：使用 LangChain `EnsembleRetriever` 对向量检索和 BM25 做加权 RRF 融合。

默认 hybrid 权重更偏向 BM25：

```env
RAG_RRF_VECTOR_WEIGHT=0.3
RAG_RRF_BM25_WEIGHT=0.7
```

这个选择来自当前评测结果：中文政策/报告类长文档中，明确术语和标题关键词较多，BM25 对直接命中片段非常有效；向量检索负责补充同义表达、问题改写和跨句语义召回。

## 索引清单

建库时会在 `data/vector_store/faiss_index/index_manifest.json` 写入：

- embedding 模型
- embedding 维度
- chunk_size / chunk_overlap
- 文档数量和 chunk 数量
- 文档文件名

加载索引时会检查当前配置是否和索引清单一致。如果切换 embedding 模型或修改切片参数，需要重新运行：

```powershell
python scripts\01_index_documents.py
```
