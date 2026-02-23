"""
模块五：完整 RAG 流程整合 (Complete RAG Pipeline)
================================================

功能：整合前面四个模块，构建端到端的 RAG 系统

完整流程：
1. 文档加载与切片 (Ingestion & Chunking)
2. 向量化与存储 (Embedding & Vector Store)
3. 检索相关文档 (Retrieval)
4. 构建 Prompt 并调用 LLM (Prompt & LLM)
5. 返回答案 (Output)

使用方式：
- 新建知识库：build_knowledge_base()
- 问答：ask_question()
"""

import sys
import os
sys.path.append('.')

from pathlib import Path
from typing import List, Optional
from langchain.schema import Document, HumanMessage
from langchain.prompts import PromptTemplate
from ingestion_module import load_txt, load_pdf, load_directory, split_documents_recursive
from vector_db_module import init_embedding_model, create_vector_store, load_vector_store, similarity_search


# ============================================================================
# 1. RAG 系统类
# ============================================================================

class RAGSystem:
    """
    RAG 系统类 - 整合所有功能

    属性:
        embeddings: Embedding 模型
        vector_store: 向量数据库
        llm: LLM 实例（可选）
        prompt_template: Prompt 模板
    """

    def __init__(self,
                 embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 index_path: str = "rag_index"):
        """
        初始化 RAG 系统

        Args:
            embedding_model_name: Embedding 模型名称
            index_path: 向量索引保存路径
        """
        self.embedding_model_name = embedding_model_name
        self.index_path = index_path
        self.embeddings = None
        self.vector_store = None
        self.llm = None
        self.prompt_template = None

        # 初始化 Embedding 模型
        self._init_embeddings()

    # ========================================================================
    # 初始化方法
    # ========================================================================

    def _init_embeddings(self):
        """初始化 Embedding 模型"""
        print("初始化 Embedding 模型...")
        self.embeddings = init_embedding_model(self.embedding_model_name)

    def _init_prompt_template(self):
        """初始化 Prompt 模板"""
        if self.prompt_template is None:
            template = """
你是一个专业的 AI 助手，请根据以下上下文信息回答用户的问题。

【上下文信息】
{context}

【用户问题】
{question}

【回答要求】
1. 请基于上下文信息回答问题
2. 如果上下文信息不足以回答问题，请明确说明"上下文信息不足，无法回答"
3. 回答要准确、简洁、有条理
4. 可以适当引用上下文中的关键信息

【回答】
"""
            self.prompt_template = PromptTemplate(
                template=template,
                input_variables=["context", "question"]
            )

    def init_openai_llm(self, api_key: str, model_name: str = "gpt-3.5-turbo"):
        """初始化 OpenAI LLM"""
        print(f"初始化 OpenAI LLM: {model_name}")
        from langchain_openai import ChatOpenAI
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=0.0,
            openai_api_key=api_key
        )
        self._init_prompt_template()
        print("✅ OpenAI LLM 初始化完成")

    def init_ollama_llm(self, model_name: str = "qwen2.5", base_url: str = "http://localhost:11434"):
        """初始化 Ollama LLM"""
        print(f"初始化 Ollama LLM: {model_name}")
        try:
            from langchain_community.chat_models import ChatOllama
            self.llm = ChatOllama(
                model=model_name,
                temperature=0.0,
                base_url=base_url
            )
            self._init_prompt_template()
            print("✅ Ollama LLM 初始化完成")
        except Exception as e:
            print(f"❌ 连接 Ollama 失败: {e}")
            self.llm = None

    # ========================================================================
    # 知识库管理
    # ========================================================================

    def build_knowledge_base(self,
                             document_paths: List[str],
                             chunk_size: int = 1000,
                             chunk_overlap: int = 200):
        """
        构建知识库

        Args:
            document_paths: 文档路径列表（支持 txt, pdf）
            chunk_size: 切片大小
            chunk_overlap: 切片重叠

        流程:
            1. 加载所有文档
            2. 切片文档
            3. 向量化并存储
        """
        print(f"\n{'='*70}")
        print("开始构建知识库...")
        print(f"{'='*70}")

        all_documents = []

        # 步骤 1: 加载文档
        print(f"\n[步骤 1/3] 加载文档...")
        for path in document_paths:
            path_obj = Path(path)

            if path_obj.is_file():
                if path.endswith('.txt'):
                    documents = load_txt(path)
                elif path.endswith('.pdf'):
                    documents = load_pdf(path)
                else:
                    print(f"⚠️  跳过不支持的文件类型: {path}")
                    continue
                all_documents.extend(documents)
                print(f"  ✓ {path}: {len(documents)} 页/个文档")

            elif path_obj.is_dir():
                # 加载目录下的所有 PDF
                documents = load_directory(path, "**/*.pdf")
                all_documents.extend(documents)
                print(f"  ✓ {path} (目录): {len(documents)} 页/个文档")

        if not all_documents:
            print("❌ 错误：没有加载到任何文档")
            return False

        # 步骤 2: 切片文档
        print(f"\n[步骤 2/3] 切片文档...")
        chunks = split_documents_recursive(
            all_documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        # 步骤 3: 创建向量数据库
        print(f"\n[步骤 3/3] 创建向量数据库...")
        self.vector_store = create_vector_store(chunks, self.embeddings, self.index_path)

        print(f"\n{'='*70}")
        print("✅ 知识库构建完成！")
        print(f"  - 文档数: {len(all_documents)}")
        print(f"  - 切片数: {len(chunks)}")
        print(f"  - 索引路径: {self.index_path}")
        print(f"{'='*70}\n")

        return True

    def load_knowledge_base(self):
        """
        从磁盘加载已有知识库

        Returns:
            bool: 是否加载成功
        """
        print(f"正在从磁盘加载知识库: {self.index_path}")

        try:
            self.vector_store = load_vector_store(self.embeddings, self.index_path)
            print("✅ 知识库加载成功")
            return True
        except Exception as e:
            print(f"❌ 加载失败: {e}")
            return False

    # ========================================================================
    # 问答功能
    # ========================================================================

    def retrieve(self, query: str, k: int = 3) -> List[Document]:
        """
        检索相关文档

        Args:
            query: 查询文本
            k: 返回文档数量

        Returns:
            相关文档列表
        """
        if self.vector_store is None:
            raise RuntimeError("知识库未加载，请先构建或加载知识库")

        results = similarity_search(self.vector_store, query, k=k)
        return results

    def _format_context(self, docs: List[Document]) -> str:
        """格式化上下文"""
        context_parts = []

        for i, doc in enumerate(docs, 1):
            content = doc.page_content.strip()
            source = doc.metadata.get('source', '未知')
            context_parts.append(f"\n【文档 {i} - {source}】\n{content}")

        return "\n".join(context_parts)

    def ask(self, question: str, k: int = 3) -> dict:
        """
        回答问题

        Args:
            question: 用户问题
            k: 检索文档数量

        Returns:
            dict: {
                'question': 问题,
                'answer': 答案,
                'sources': 来源文档,
                'context': 上下文
            }
        """
        print(f"\n{'='*70}")
        print(f"🤖 问题: {question}")
        print(f"{'='*70}")

        # 检索
        docs = self.retrieve(question, k=k)

        if not docs:
            print("⚠️  没有检索到相关文档")
            return {
                'question': question,
                'answer': "未找到相关信息",
                'sources': [],
                'context': ""
            }

        # 格式化上下文
        context = self._format_context(docs)

        # 打印检索结果
        print(f"\n📚 检索到 {len(docs)} 个相关文档:")
        for i, doc in enumerate(docs, 1):
            print(f"\n  [{i}] 来源: {doc.metadata.get('source', '未知')}")
            print(f"      内容预览: {doc.page_content[:100]}...")

        # 生成答案
        if self.llm is None:
            print(f"\n⚠️  LLM 未配置，无法生成答案")
            print(f"   可以配置 OpenAI API 或 Ollama")
            return {
                'question': question,
                'answer': "LLM 未配置",
                'sources': docs,
                'context': context
            }

        print(f"\n🤖 正在生成答案...")
        answer = self._generate_answer(question, context)

        print(f"\n【答案】")
        print(answer)
        print(f"\n{'='*70}\n")

        return {
            'question': question,
            'answer': answer,
            'sources': docs,
            'context': context
        }

    def _generate_answer(self, question: str, context: str) -> str:
        """使用 LLM 生成答案"""
        if self.prompt_template is None:
            self._init_prompt_template()

        # 方法一：使用 PromptTemplate
        # prompt = self.prompt_template.format(context=context, question=question)
        # message = HumanMessage(content=prompt)
        # answer = self.llm.invoke([message]).content

        # 方法二：直接构建消息（更灵活）
        message = HumanMessage(content=f"""
你是一个专业的 AI 助手，请根据以下上下文信息回答用户的问题。

【上下文信息】
{context}

【用户问题】
{question}

【回答要求】
1. 请基于上下文信息回答问题
2. 如果上下文信息不足以回答问题，请明确说明"上下文信息不足，无法回答"
3. 回答要准确、简洁、有条理

请回答：
""")
        answer = self.llm.invoke([message]).content

        return answer

    # ========================================================================
    # 批量问答
    # ========================================================================

    def ask_batch(self, questions: List[str], k: int = 3) -> List[dict]:
        """
        批量回答问题

        Args:
            questions: 问题列表
            k: 检索文档数量

        Returns:
            答案列表
        """
        results = []

        for i, question in enumerate(questions, 1):
            print(f"\n{'#'*70}")
            print(f"问题 {i}/{len(questions)}")
            print(f"{'#'*70}")

            result = self.ask(question, k=k)
            results.append(result)

        return results


# ============================================================================
# 2. 便捷函数
# ============================================================================

def create_rag_system(index_path: str = "rag_index") -> RAGSystem:
    """
    创建 RAG 系统实例

    Args:
        index_path: 向量索引路径

    Returns:
        RAGSystem 实例
    """
    return RAGSystem(index_path=index_path)


# ============================================================================
# 3. 主流程演示
# ============================================================================

def main():
    """
    主函数：演示完整的 RAG 流程
    """
    print("🚀 RAG 系统完整流程演示\n")

    # ============================================
    # 步骤 1: 创建 RAG 系统
    # ============================================
    print("="*70)
    print("步骤 1: 创建 RAG 系统")
    print("="*70)

    rag = create_rag_system(index_path="demo_rag_index")

    # ============================================
    # 步骤 2: 构建知识库
    # ============================================
    print("\n" + "="*70)
    print("步骤 2: 构建知识库")
    print("="*70)

    # 检查是否已有示例文档
    demo_file = "demo_docs/demo.txt"
    if not Path(demo_file).exists():
        print("创建示例文档...")

        demo_text = """
人工智能（AI）是计算机科学的一个分支，致力于创造能够执行通常需要人类智能的任务的系统。

这些任务包括：学习（从数据中获取信息）、推理（使用规则解决问题）、感知（通过传感器理解环境）和语言理解。

机器学习是人工智能的一个子领域，它使计算机系统能够从数据中学习并改进，而无需明确编程。

深度学习是机器学习的一个分支，使用多层神经网络来学习数据的表示。它在图像识别、自然语言处理等领域取得了巨大成功。

大语言模型（LLM）是深度学习的一种应用，通过在海量文本数据上预训练，掌握了语言的统计规律，能够生成连贯的文本。

RAG（Retrieval-Augmented Generation，检索增强生成）是一种将检索与生成相结合的技术，通过从知识库中检索相关文档，结合大语言模型生成更准确的答案。
"""
        Path(demo_file).parent.mkdir(parents=True, exist_ok=True)
        with open(demo_file, 'w', encoding='utf-8') as f:
            f.write(demo_text.strip())
        print(f"✅ 示例文档已创建: {demo_file}")

    # 构建知识库
    success = rag.build_knowledge_base(
        document_paths=[demo_file],
        chunk_size=200,
        chunk_overlap=50
    )

    if not success:
        print("❌ 知识库构建失败")
        return

    # ============================================
    # 步骤 3: 配置 LLM（可选）
    # ============================================
    print("\n" + "="*70)
    print("步骤 3: 配置 LLM")
    print("="*70)

    print("\n是否要配置 LLM？")
    print("  - 配置后可以生成自然语言答案")
    print("  - 不配置只能进行文档检索")
    print("\n选项：")
    print("  1. OpenAI API（需要 API Key）")
    print("  2. Ollama（本地免费）")
    print("  3. 跳过（仅演示检索）")

    # 默认跳过
    choice = "3"

    if choice == "1":
        api_key = input("请输入 OpenAI API Key: ").strip()
        if api_key:
            rag.init_openai_llm(api_key)
    elif choice == "2":
        rag.init_ollama_llm("qwen2.5")
    else:
        print("\n⚠️  跳过 LLM 配置，将仅演示检索功能")

    # ============================================
    # 步骤 4: 问答测试
    # ============================================
    print("\n" + "="*70)
    print("步骤 4: 问答测试")
    print("="*70)

    # 测试问题列表
    test_questions = [
        "什么是人工智能？",
        "深度学习和机器学习有什么区别？",
        "什么是 RAG？",
        "如何使用 RAG 系统？"  # 这个问题应该回答"上下文不足"
    ]

    # 批量问答
    results = rag.ask_batch(test_questions, k=2)

    # ============================================
    # 步骤 5: 总结
    # ============================================
    print("\n" + "="*70)
    print("演示完成！")
    print("="*70)

    print("\n📊 统计信息:")
    print(f"  - 处理问题数: {len(results)}")
    print(f"  - 知识库路径: {rag.index_path}")

    print("\n💡 使用 RAG 系统的代码示例:")
    print("""
    from complete_rag import create_rag_system

    # 创建系统
    rag = create_rag_system()

    # 构建知识库
    rag.build_knowledge_base(["docs/report.pdf", "docs/notes.txt"])

    # 配置 LLM
    rag.init_ollama_llm("qwen2.5")

    # 问答
    answer = rag.ask("文档中提到了什么关键信息？")
    """)

    print("\n✅ 模块五完成！")
    print("💡 RAG 系统已完整构建，所有模块已整合！")


if __name__ == "__main__":
    main()
