# Data

## documents

`data/documents` 存放知识库原始文本，目前是 4 份中文 AI 应用、大模型生态和 RAG 技术相关长文档。

支持格式：

- `.txt`
- `.md`

## vector_store

`data/vector_store` 存放运行脚本生成的 FAISS 索引。该目录可以通过下面命令重新生成：

```powershell
python scripts\01_index_documents.py
```

切换 embedding 模型、embedding 维度、chunk_size 或 chunk_overlap 后，需要重新建库。
