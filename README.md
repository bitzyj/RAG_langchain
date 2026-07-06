# LangChain 企业知识库 RAG 问答系统

项目使用 LangChain 实现 RAG 流程，覆盖中文长文档入库、DashScope embedding、FAISS 向量检索、BM25 关键词检索、Hybrid RRF 融合、问答 API 和检索评测。

## 项目亮点

- 用 LangChain `Document`、`RecursiveCharacterTextSplitter`、`FAISS`、`BM25Retriever`、`EnsembleRetriever` 和 LCEL 组织完整 RAG 链路。
- 支持 `vector`、`bm25`、`hybrid` 三种检索模式，hybrid 通过加权 RRF 融合向量召回和 BM25 召回。
- 支持阿里云 DashScope `text-embedding-v1/v4`，并保留 `demo-hash-embedding` 用于离线学习和 smoke test。
- 建库时生成 `index_manifest.json`，记录 embedding 模型、维度和切片参数，避免模型切换后误用旧索引。
- 内置 60 条中文检索评测集，输出 Hit、Precision、Recall、MRR，便于说明迭代过程和量化效果。

## 快速开始

```powershell
cd D:\agent\project\RSCDAgent\project1_rag_langchain
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

复制 `.env.example` 为 `.env`，填写自己的 API Key。真实 embedding 推荐：

```env
DASHSCOPE_API_KEY=你的_阿里云百炼_API_Key
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_BATCH_SIZE=10
```

`text-embedding-v4` 单批最多 10 条文本；如果使用 `text-embedding-v1`，可以把 `EMBEDDING_BATCH_SIZE` 改为 25。

## 离线自检

不想消耗 embedding 额度时，先运行 smoke test：

```powershell
python scripts\04_smoke_test.py
```

它会临时使用 `demo-hash-embedding` 建库并执行一次 hybrid 检索。后续如果切回真实 DashScope embedding，需要重新建库。

## 建库与问答

```powershell
python scripts\01_index_documents.py
python scripts\02_ask_question.py "RAG 系统由哪些核心组件构成？"
```

启动 API：

```powershell
uvicorn app.api:app --reload --port 8002
```

常用接口：

```text
GET  http://127.0.0.1:8002/health
GET  http://127.0.0.1:8002/index/status
POST http://127.0.0.1:8002/index
POST http://127.0.0.1:8002/ask
```

`/ask` 请求体：

```json
{
  "question": "RAG 系统为什么需要切片？"
}
```

## 检索评测

```powershell
python scripts\03_evaluate_retrieval.py --retrieval-mode vector
python scripts\03_evaluate_retrieval.py --retrieval-mode bm25
python scripts\03_evaluate_retrieval.py --retrieval-mode hybrid
```

如果修改了文档、切片参数、embedding 模型或 embedding 维度，先重新建库：

```powershell
python scripts\03_evaluate_retrieval.py --retrieval-mode hybrid --rebuild-index
```

当前项目的评测说明见 [docs/EVALUATION_SUMMARY.md](docs/EVALUATION_SUMMARY.md)。

## 测试

```powershell
python -m unittest discover tests
```

测试覆盖配置校验、DashScope 响应解析、教学版 embedding、BM25 分词、上下文格式化和评测指标计算。

## 目录结构

```text
app/                  RAG 主代码
data/documents/       中文知识库文档
eval/                 检索评测集
prompts/              问答 Prompt
scripts/              建库、问答、评测、smoke test
tests/                单元测试
docs/                 架构、评测、常见错误、实验模板
```

