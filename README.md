# RAG 系统完整教程

从零构建生产级的 RAG（检索增强生成）系统，手把手教你理解 RAG 的底层代码逻辑。

## 项目结构

```
rag/
├── ingestion_module.py          # 模块一：文档加载与切片
├── vector_db_module.py          # 模块二：向量化与向量数据库
├── retriever_module.py          # 模块三：检索器实现
├── llm_integration_module.py    # 模块四：Prompt 模板与 LLM 调用
├── complete_rag_module.py       # 模块五：完整 RAG 流程
├── RAG_Tutorial.ipynb          # Jupyter Notebook 教程
├── requirements.txt            # 依赖包
├── ingestion.py                # 简化版导入模块
└── README.md                   # 本文件
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行各个模块

```bash
# 模块一：文档加载与切片
python ingestion_module.py

# 模块二：向量化与向量数据库
python vector_db_module.py

# 模块三：检索器实现
python retriever_module.py

# 模块四：Prompt 模板与 LLM 调用
python llm_integration_module.py

# 模块五：完整 RAG 流程
python complete_rag_module.py
```

### 3. 使用 Jupyter Notebook

```bash
jupyter notebook RAG_Tutorial.ipynb
```

## 模块说明

### 模块一：文档加载与切片

**核心功能**：
- 加载 PDF、TXT 文档
- 递归切片文档，保持语义完整性

**关键函数**：
- `load_txt()` - 加载 TXT 文件
- `load_pdf()` - 加载 PDF 文件
- `split_documents_recursive()` - 递归切片

**代码示例**：
```python
from ingestion_module import load_txt, split_documents_recursive

# 加载文档
documents = load_txt("docs/example.txt")

# 切片文档
chunks = split_documents_recursive(documents, chunk_size=1000, chunk_overlap=200)
```

---

### 模块二：向量化与向量数据库

**核心功能**：
- 初始化 HuggingFace Embedding 模型
- 创建 FAISS 向量数据库
- 相似度检索

**关键函数**：
- `init_embedding_model()` - 初始化 Embedding 模型
- `create_vector_store()` - 创建向量数据库
- `similarity_search()` - 相似度检索
- `similarity_search_with_score()` - 带分数的检索

**代码示例**：
```python
from vector_db_module import init_embedding_model, create_vector_store

# 初始化 Embedding
embeddings = init_embedding_model()

# 创建向量数据库
vector_store = create_vector_store(chunks, embeddings, "index_path")
```

---

### 模块三：检索器实现

**核心功能**：
- 创建统一检索接口
- 实现自定义检索逻辑
- MMR 多样性检索

**关键类/函数**：
- `create_vector_store_retriever()` - 创建基础检索器
- `CustomRetriever` - 自定义检索器示例
- `ScoreThresholdRetriever` - 阈值过滤检索器

**代码示例**：
```python
from retriever_module import create_vector_store_retriever

# 创建检索器
retriever = create_vector_store_retriever(vector_store, k=3)

# 使用检索器
docs = retriever.invoke("什么是深度学习？")
```

---

### 模块四：Prompt 模板与 LLM 调用

**核心功能**：
- 创建 RAG Prompt 模板
- 格式化检索结果
- 调用 LLM 生成答案

**关键函数**：
- `create_rag_prompt_template()` - 创建 RAG Prompt 模板
- `format_context()` - 格式化上下文
- `init_openai_llm()` - 初始化 OpenAI LLM
- `init_ollama_llm()` - 初始化 Ollama LLM

**代码示例**：
```python
from llm_integration_module import create_rag_prompt_template, init_ollama_llm

# 创建 Prompt 模板
prompt = create_rag_prompt_template()

# 初始化 LLM
llm = init_ollama_llm("qwen2.5")
```

---

### 模块五：完整 RAG 流程

**核心功能**：
- 整合所有模块
- 构建知识库
- 问答系统

**关键类**：
- `RAGSystem` - RAG 系统类

**代码示例**：
```python
from complete_rag_module import create_rag_system

# 创建系统
rag = create_rag_system()

# 构建知识库
rag.build_knowledge_base(["docs/report.pdf"])

# 配置 LLM
rag.init_ollama_llm("qwen2.5")

# 问答
answer = rag.ask("文档中提到了什么？")
```

---

## 技术栈

| 组件 | 技术 |
|------|------|
| 框架 | LangChain |
| 向量数据库 | FAISS |
| Embedding | sentence-transformers/all-MiniLM-L6-v2 |
| LLM | OpenAI / Ollama |

## RAG 流程图

```
文档加载
    ↓
文档切片
    ↓
向量化
    ↓
存储到向量数据库
    ↓
用户提问
    ↓
检索相关文档
    ↓
构建 Prompt
    ↓
LLM 生成答案
    ↓
返回答案
```

## 常见问题

### Q: 如何使用自己的文档？

A: 直接调用 `build_knowledge_base()`，传入你的文档路径：

```python
rag = create_rag_system()
rag.build_knowledge_base(["path/to/your/file.pdf"])
```

### Q: 如何选择 chunk_size？

A: 通常 500-1000 字符，根据：
- 文档内容长度
- LLM 上下文窗口
- 检索精度要求

### Q: 检索结果不准确怎么办？

A: 尝试：
- 调整切片大小和重叠
- 使用更好的 Embedding 模型
- 增加 k 值
- 使用 MMR 检索

### Q: 如何配置 LLM？

A:
- **OpenAI**: 调用 `init_openai_llm(api_key)`
- **Ollama**: 先安装 Ollama，然后调用 `init_ollama_llm()`

## 依赖包

```txt
langchain>=0.1.0
langchain-community>=0.0.10
langchain-chroma>=0.1.0
pypdf>=3.17.0
faiss-cpu
sentence-transformers>=2.2.0
tiktoken>=0.5.0
```

## 学习建议

1. **按顺序学习**：从模块一到模块五，逐步理解每个组件
2. **动手实践**：运行每个模块的代码，观察输出
3. **使用真实数据**：用自己的文档替换示例
4. **实验参数**：尝试不同的 chunk_size、k 值等
5. **阅读注释**：代码中有详细的中文注释

## 进阶方向

- 混合检索（向量 + 关键词）
- 重排序（Reranking）
- 对话历史支持
- 多模态 RAG（图片、表格）
- 分布式向量数据库（Milvus、Pinecone）

## 参考资料

- [LangChain 官方文档](https://python.langchain.com/)
- [FAISS 文档](https://github.com/facebookresearch/faiss)
- [Sentence Transformers](https://www.sbert.net/)
- [Ollama](https://ollama.ai)

## 许可证

MIT License
