"""
模块二：向量化与向量数据库 (Embedding & Vector Store)
======================================================

功能：将文本切片转换为向量表示，并存储到向量数据库中

向量数据库选择：
- FAISS: Facebook 开源，内存索引，速度快，适合学习
- ChromaDB: 持久化存储，API 简单，适合生产

本模块使用 FAISS 进行演示
"""

import os
from pathlib import Path
import pickle

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from typing import List


# ============================================================================
# 1. Embedding 模型初始化
# ============================================================================

def init_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                         device: str = "cpu"):
    """
    初始化 HuggingFace Embedding 模型

    Args:
        model_name: 模型名称，默认 all-MiniLM-L6-v2
                    - all-MiniLM-L6-v2: 轻量级、快速（推荐）
                    - all-mpnet-base-v2: 效果更好但稍慢
                    - moka-ai/m3e-base: 中文优化模型
        device: 运行设备，"cpu" 或 "cuda"

    Returns:
        HuggingFaceEmbeddings 对象

    原理：
        Embedding 模型将文本转换为高维向量（如 384 维）
        语义相似的文本在向量空间中距离更近（余弦相似度）
    """
    print(f"正在初始化 Embedding 模型: {model_name}")
    print(f"运行设备: {device}")

    # 首次运行会自动下载模型到 ~/.cache/huggingface/
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': device},
        encode_kwargs={'normalize_embeddings': True}  # 归一化，便于计算余弦相似度
    )

    print(f"✅ Embedding 模型初始化完成")
    return embeddings


# ============================================================================
# 2. 向量数据库操作 (使用 FAISS)
# ============================================================================

def create_vector_store(chunks: List[Document],
                        embeddings,
                        index_path: str = "faiss_index"):
    """
    创建 FAISS 向量数据库并存储切片向量

    Args:
        chunks: 切片后的 Document 对象列表
        embeddings: Embedding 模型对象
        index_path: 索引文件保存路径（不带扩展名）

    Returns:
        FAISS 向量数据库对象

    原理：
        1. 遍历每个 chunk，用 embedding 模型转换为向量
        2. FAISS 使用 IVF-Flat 索引算法加速相似度搜索
        3. 支持 save_local() 保存到磁盘，load_local() 加载
    """
    print(f"\n正在创建 FAISS 向量数据库...")
    print(f"切片数量: {len(chunks)}")
    print(f"索引路径: {index_path}")

    # 创建 FAISS 向量数据库
    # FAISS.from_documents 会自动完成：
    # - 向量化每个 chunk
    # - 建立索引（默认使用 IndexFlatL2，L2 距离）
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # 保存到磁盘（保存索引文件 + 元数据）
    vector_store.save_local(index_path)

    print(f"✅ 向量数据库创建并保存完成！")
    return vector_store


def load_vector_store(embeddings,
                      index_path: str = "faiss_index"):
    """
    从磁盘加载已有的 FAISS 向量数据库

    Args:
        embeddings: Embedding 模型对象
        index_path: 索引文件路径

    Returns:
        FAISS 向量数据库对象

    原理：
        直接加载磁盘上的索引文件，无需重新向量化
        注意：必须使用相同的 embedding 模型
    """
    print(f"正在从磁盘加载 FAISS 索引: {index_path}")

    vector_store = FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True  # 允许加载 pickle 数据
    )

    print(f"✅ 向量数据库加载完成！")
    return vector_store


# ============================================================================
# 3. 相似度检索
# ============================================================================

def similarity_search(vector_store,
                      query: str,
                      k: int = 3,
                      search_type: str = "similarity"):
    """
    相似度检索：查找与查询最相似的文档切片

    Args:
        vector_store: 向量数据库对象
        query: 用户查询文本
        k: 返回前 k 个最相似的结果
        search_type: 检索类型
            - "similarity": 简单相似度检索（默认）
            - "mmr": MMR 检索（多样性优化，避免结果重复）

    Returns:
        检索到的 Document 对象列表

    原理：
        1. 将 query 转换为向量
        2. 计算与所有 chunk 向量的 L2 距离（或余弦相似度）
        3. 返回距离最近的 k 个结果
    """
    print(f"\n正在执行相似度检索...")
    print(f"查询: {query}")
    print(f"返回数量: k={k}")
    print(f"检索类型: {search_type}")

    if search_type == "similarity":
        # 简单相似度检索
        results = vector_store.similarity_search(query, k=k)

    elif search_type == "mmr":
        # MMR（Maximal Marginal Relevance）检索
        # 优势：在相关性和多样性之间取得平衡，避免返回重复内容
        results = vector_store.max_marginal_relevance_search(
            query,
            k=k,
            fetch_k=3*k  # 先检索更多候选，再从中选择多样化的结果
        )

    else:
        raise ValueError(f"不支持的检索类型: {search_type}")

    print(f"✅ 检索完成，返回 {len(results)} 个结果")
    return results


def similarity_search_with_score(vector_store,
                                  query: str,
                                  k: int = 3):
    """
    带相似度得分的检索

    Args:
        vector_store: 向量数据库对象
        query: 用户查询文本
        k: 返回前 k 个最相似的结果

    Returns:
        (Document, score) 元组列表，score 为距离分数

    原理：
        - FAISS 默认使用 L2 距离（越小越相似）
        - 如果 embedding 已归一化，也可以理解为余弦距离
        - 通常距离 < 1 表示比较相似
    """
    print(f"\n正在执行带分数的相似度检索...")

    # 返回 (document, score) 元组列表
    results = vector_store.similarity_search_with_score(query, k=k)

    print(f"✅ 检索完成，返回 {len(results)} 个结果")
    return results


# ============================================================================
# 4. 调试辅助函数
# ============================================================================

def print_search_results(results, show_scores: bool = False):
    """
    打印检索结果，便于调试

    Args:
        results: 检索结果列表
        show_scores: 是否显示相似度分数
    """
    print("\n" + "="*70)
    print("🔍 检索结果：")
    print("="*70)

    for i, result in enumerate(results):
        print(f"\n【结果 {i+1}】")

        if show_scores:
            # 如果是 (document, score) 元组
            document, score = result
            print(f"距离分数: {score:.4f} (越小越相似)")
        else:
            document = result

        print(f"来源: {document.metadata}")
        print(f"内容（前 300 字符）: {document.page_content[:300]}...")
        print(f"完整长度: {len(document.page_content)} 字符")


def test_embedding_query(embeddings, text: str):
    """
    测试单个文本的向量化

    Args:
        embeddings: Embedding 模型对象
        text: 要向量化的文本

    原理：
        直观展示文本如何被转换为向量
    """
    print(f"\n测试文本向量化:")
    print(f"文本: {text}")

    # 嵌入查询文本
    query_embedding = embeddings.embed_query(text)

    print(f"向量维度: {len(query_embedding)}")
    print(f"向量前 10 个值: {query_embedding[:10]}")
    print(f"💡 所有向量维度相同 ({len(query_embedding)})，才能计算相似度")


# ============================================================================
# 5. 主流程演示
# ============================================================================

def main():
    """
    主函数：演示完整的向量化与检索流程
    """
    print("🚀 开始向量数据库模块\n")

    # ============================================
    # 步骤 0: 准备数据（复用模块一的切片）
    # ============================================
    from ingestion import load_txt, split_documents_recursive

    demo_file = "demo_docs/demo.txt"
    if not Path(demo_file).exists():
        print("错误：找不到示例文档，请先运行 01_ingestion.py")
        return

    documents = load_txt(demo_file)
    chunks = split_documents_recursive(documents, chunk_size=200, chunk_overlap=50)

    # ============================================
    # 步骤 1: 初始化 Embedding 模型
    # ============================================
    embeddings = init_embedding_model()

    # 测试向量化
    test_embedding_query(embeddings, "什么是人工智能？")

    # ============================================
    # 步骤 2: 创建向量数据库
    # ============================================
    vector_store = create_vector_store(chunks, embeddings, "demo_faiss_index")

    # ============================================
    # 步骤 3: 相似度检索
    # ============================================
    # 测试查询 1
    query1 = "什么是深度学习？"
    print("\n" + "="*70)
    print(f"查询 1: {query1}")
    print("="*70)

    results1 = similarity_search(vector_store, query1, k=2)
    print_search_results(results1)

    # 测试查询 2（带分数）
    print("\n" + "="*70)
    print(f"查询 2: 什么是机器学习？")
    print("="*70)

    results2_with_score = similarity_search_with_score(vector_store, "什么是机器学习？", k=2)
    print_search_results(results2_with_score, show_scores=True)

    # ============================================
    # 步骤 4: MMR 检索（多样性优化）
    # ============================================
    print("\n" + "="*70)
    print("测试 MMR 检索（多样性优化）")
    print("="*70)

    results_mmr = vector_store.max_marginal_relevance_search(
        "AI 相关技术",
        k=2,
        fetch_k=4  # 从更多候选中选择
    )
    print_search_results(results_mmr)

    # ============================================
    # 步骤 5: 演示从磁盘加载
    # ============================================
    print("\n" + "="*70)
    print("测试从磁盘加载向量数据库")
    print("="*70)

    loaded_store = load_vector_store(embeddings, "demo_faiss_index")
    test_results = similarity_search(loaded_store, "大语言模型是什么？", k=1)
    print_search_results(test_results)

    print("\n✅ 模块二完成！向量数据库已创建并可正常检索。")
    print("💡 提示：")
    print("   - FAISS 索引存储在 demo_faiss_index/ 目录")
    print("   - 包含 index.faiss (向量索引) 和 index.pkl (元数据)")
    print("   - 下次可以直接加载，无需重新创建")


if __name__ == "__main__":
    main()
