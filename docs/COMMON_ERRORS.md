# 常见问题

## DashScope 403 FreeTierOnly

错误示例：

```text
AllocationQuota.FreeTierOnly
The free quota has been exhausted
```

含义：免费额度已耗尽，或者控制台开启了“仅使用免费额度”。

处理方式：

- 在阿里云百炼控制台确认模型服务是否可用。
- 关闭“仅使用免费额度”或补充付费信息。
- 先用 `EMBEDDING_MODEL=demo-hash-embedding` 跑通离线流程。

## text-embedding-v4 batch size 不能超过 10

错误示例：

```text
batch size is invalid, it should not be larger than 10
```

处理方式：

```env
EMBEDDING_MODEL=text-embedding-v4
EMBEDDING_BATCH_SIZE=10
```

如果使用 `text-embedding-v1`，可以尝试：

```env
EMBEDDING_MODEL=text-embedding-v1
EMBEDDING_BATCH_SIZE=25
```

## 切换 embedding 后检索结果异常

FAISS 索引中的向量和当前 embedding 模型必须一致。切换 `EMBEDDING_MODEL`、`EMBEDDING_DIMENSIONS`、`RAG_CHUNK_SIZE` 或 `RAG_CHUNK_OVERLAP` 后，需要重新建库：

```powershell
python scripts\01_index_documents.py
```

可以用下面接口查看索引状态：

```text
GET http://127.0.0.1:8002/index/status
```

## 缺少 rank_bm25 或 jieba

如果 BM25 或 hybrid 模式导入失败，请重新安装依赖：

```powershell
pip install -r requirements.txt
```

## FAISS load_local 的反序列化提示

LangChain 加载本地 FAISS 索引时需要 `allow_dangerous_deserialization=True`。本项目只加载自己本地生成的索引文件，不要加载不可信来源的 FAISS 索引。
