"""
模块三：检索器实现 (Retriever Implementation)
==============================================

功能：封装向量检索逻辑，提供统一的检索接口

核心概念：
- Retriever: 检索器，抽象接口，负责根据查询返回相关文档
- VectorStoreRetriever: 从 VectorStore 派生的检索器实现
- 自定义检索器: 可以实现更复杂的检索逻辑（如混合检索、重排序等）
"""

import sys
sys.path.append('.')

from typing import List
from langchain.schema import Document, BaseRetriever
from langchain_community.vectorstores import FAISS


# ============================================================================
# 1. 基础检索器封装
# ============================================================================

def create_vector_store_retriever(vector_store,
                                  search_type: str = "similarity",
                                  search_kwargs: dict = None):
    """
    从向量数据库创建基础检索器

    Args:
        vector_store: FAISS 向量数据库对象
        search_type: 检索类型
            - "similarity": 相似度检索
            - "mmr": 最大边际相关性检索（多样性优化）
        search_kwargs: 检索参数，如 {"k": 3}

    Returns:
        VectorStoreRetriever 对象

    原理：
        VectorStoreRetriever 包装了 VectorStore 的检索逻辑
        提供统一的 .get_relevant_documents() 接口
        可以与其他 LangChain 组件无缝集成
    """
    if search_kwargs is None:
        search_kwargs = {"k": 3}  # 默认返回 3 个结果

    print(f"创建检索器: search_type={search_type}, search_kwargs={search_kwargs}")

    # 创建检索器
    retriever = vector_store.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs
    )

    print(f"✅ 检索器创建完成")
    return retriever


# ============================================================================
# 2. 自定义检索器（高级）
# ============================================================================

class CustomRetriever(BaseRetriever):
    """
    自定义检索器示例

    用途：
    - 实现混合检索（向量检索 + 关键词检索）
    - 添加检索后处理（重排序、过滤）
    - 实现检索缓存
    """

    vector_store: FAISS
    k: int = 3

    def _get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        """
        核心检索方法，需要子类实现

        Args:
            query: 用户查询
            **kwargs: 额外参数

        Returns:
            相关文档列表
        """
        print(f"\n[自定义检索器] 执行查询: {query}")

        # 1. 基础向量检索
        docs_with_scores = self.vector_store.similarity_search_with_score(query, k=self.k)

        # 2. 可以在这里添加后处理逻辑，例如：
        # - 根据元数据过滤
        # - 重新排序（reranking）
        # - 去重

        # 提取文档对象
        docs = [doc for doc, score in docs_with_scores]

        print(f"[自定义检索器] 返回 {len(docs)} 个结果")
        return docs


class ScoreThresholdRetriever(BaseRetriever):
    """
    带相似度阈值过滤的检索器

    只返回相似度分数高于阈值的文档
    """

    vector_store: FAISS
    threshold: float = 1.0  # 默认阈值（FAISS 使用 L2 距离，越小越相似）

    def _get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        """
        执行带阈值过滤的检索
        """
        print(f"\n[阈值检索器] 执行查询: {query}, 阈值: {self.threshold}")

        # 先检索更多候选
        docs_with_scores = self.vector_store.similarity_search_with_score(query, k=10)

        # 过滤掉低于阈值的文档
        filtered_docs = [
            doc for doc, score in docs_with_scores
            if score < self.threshold  # FAISS: 距离越小越相似
        ]

        print(f"[阈值检索器] 原始结果: {len(docs_with_scores)}, 过滤后: {len(filtered_docs)}")
        return filtered_docs


# ============================================================================
# 3. 检索器使用示例
# ============================================================================

def test_basic_retriever(retriever, query: str):
    """
    测试基础检索器
    """
    print("\n" + "="*70)
    print(f"测试基础检索器")
    print(f"查询: {query}")
    print("="*70)

    # 使用 .get_relevant_documents() 方法
    results = retriever.get_relevant_documents(query)

    print(f"\n检索结果数: {len(results)}")
    for i, doc in enumerate(results):
        print(f"\n【结果 {i+1}】")
        print(f"内容: {doc.page_content[:100]}...")

    return results


def test_custom_retriever(retriever, query: str):
    """
    测试自定义检索器
    """
    print("\n" + "="*70)
    print(f"测试自定义检索器")
    print(f"查询: {query}")
    print("="*70)

    results = retriever.get_relevant_documents(query)

    print(f"\n检索结果数: {len(results)}")
    for i, doc in enumerate(results):
        print(f"\n【结果 {i+1}】")
        print(f"内容: {doc.page_content[:100]}...")

    return results


# ============================================================================
# 4. 检索器与 LLM 集成预览
# ============================================================================

def format_retrieved_docs(docs: List[Document]) -> str:
    """
    将检索到的文档格式化为字符串，用于传入 LLM

    Args:
        docs: 检索到的文档列表

    Returns:
        格式化后的字符串

    格式示例：
        [文档 1]
        内容：...
        来源：...

        [文档 2]
        内容：...
        来源：...
    """
    formatted_parts = []

    for i, doc in enumerate(docs, 1):
        formatted_parts.append(f"""
[文档 {i}]
内容：{doc.page_content}
来源：{doc.metadata.get('source', '未知')}
""")

    return "\n".join(formatted_parts)


# ============================================================================
# 5. 主流程演示
# ============================================================================

def main():
    """
    主函数：演示检索器的创建和使用
    """
    print("🚀 开始检索器模块\n")

    # ============================================
    # 步骤 0: 加载向量数据库
    # ============================================
    from ingestion_module import load_txt, split_documents_recursive
    from vector_db_module import init_embedding_model, load_vector_store

    embeddings = init_embedding_model()
    vector_store = load_vector_store(embeddings, "demo_faiss_index")

    # ============================================
    # 步骤 1: 创建基础检索器
    # ============================================
    print("\n" + "="*70)
    print("1. 基础检索器")
    print("="*70)

    # 创建检索器
    basic_retriever = create_vector_store_retriever(
        vector_store,
        search_type="similarity",
        search_kwargs={"k": 2}  # 返回 2 个结果
    )

    # 测试检索
    test_basic_retriever(basic_retriever, "什么是深度学习？")

    # ============================================
    # 步骤 2: 创建 MMR 检索器
    # ============================================
    print("\n" + "="*70)
    print("2. MMR 检索器（多样性优化）")
    print("="*70)

    mmr_retriever = create_vector_store_retriever(
        vector_store,
        search_type="mmr",
        search_kwargs={"k": 2, "fetch_k": 4}
    )

    test_basic_retriever(mmr_retriever, "AI 相关技术")

    # ============================================
    # 步骤 3: 使用自定义检索器
    # ============================================
    print("\n" + "="*70)
    print("3. 自定义检索器")
    print("="*70)

    custom_retriever = CustomRetriever(
        vector_store=vector_store,
        k=2
    )

    test_custom_retriever(custom_retriever, "什么是机器学习？")

    # ============================================
    # 步骤 4: 使用阈值检索器
    # ============================================
    print("\n" + "="*70)
    print("4. 阈值检索器")
    print("="*70)

    threshold_retriever = ScoreThresholdRetriever(
        vector_store=vector_store,
        threshold=1.0  # 只返回距离 < 1.0 的文档
    )

    test_custom_retriever(threshold_retriever, "什么是人工智能？")

    # ============================================
    # 步骤 5: 演示文档格式化
    # ============================================
    print("\n" + "="*70)
    print("5. 文档格式化（用于传入 LLM）")
    print("="*70)

    docs = basic_retriever.get_relevant_documents("什么是深度学习？")
    formatted_text = format_retrieved_docs(docs)

    print("\n格式化后的文本：")
    print(formatted_text)

    print("\n✅ 模块三完成！")
    print("💡 提示：")
    print("   - Retriever 是 LangChain 的核心抽象，统一了检索接口")
    print("   - 可以通过继承 BaseRetriever 实现自定义逻辑")
    print("   - 检索器可以直接与 LLM Chain 集成，构建完整的 RAG 流程")


if __name__ == "__main__":
    main()
