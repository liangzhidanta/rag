"""
模块一：文档加载与切片 (Ingestion & Chunking)
========================================

功能：读取文档并进行智能切片，为后续向量化做准备
"""

import os
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,      # PDF 文档加载器
    TextLoader,       # TXT 文档加载器
    DirectoryLoader   # 目录批量加载器
)
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,  # 递归字符分割器（推荐）
    CharacterTextSplitter            # 简单字符分割器
)


# ============================================================================
# 1. 文档加载
# ============================================================================

def load_pdf(file_path: str):
    """
    加载单个 PDF 文件

    Args:
        file_path: PDF 文件路径

    Returns:
        Document 对象列表

    原理：PyPDFLoader 使用 PyPDF2 库解析 PDF，将每一页作为一个 Document 对象
    """
    print(f"正在加载 PDF: {file_path}")
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    print(f"加载完成，共 {len(documents)} 页")
    return documents


def load_txt(file_path: str):
    """
    加载单个 TXT 文件

    Args:
        file_path: TXT 文件路径

    Returns:
        Document 对象列表（通常只有一个）

    原理：直接读取文件内容，整体作为一个 Document 对象
    """
    print(f"正在加载 TXT: {file_path}")
    loader = TextLoader(file_path, encoding='utf-8')
    documents = loader.load()
    print(f"加载完成，共 {len(documents)} 个文档")
    return documents


def load_directory(directory_path: str, glob_pattern: str = "**/*.pdf"):
    """
    批量加载目录下的文档

    Args:
        directory_path: 目录路径
        glob_pattern: 文件匹配模式，如 "*.pdf" 或 "**/*.txt"

    Returns:
        Document 对象列表

    原理：DirectoryLoader 递归扫描目录，用对应的 Loader 加载每个文件
    """
    print(f"正在扫描目录: {directory_path}")
    loader = DirectoryLoader(
        directory_path,
        glob=glob_pattern,
        show_progress=True  # 显示进度条
    )
    documents = loader.load()
    print(f"扫描完成，共加载 {len(documents)} 个文档")
    return documents


# ============================================================================
# 2. 文档切片
# ============================================================================

def split_documents_by_chars(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    """
    按字符数切分文档（简单方式）

    Args:
        documents: Document 对象列表
        chunk_size: 每个切片的字符数
        chunk_overlap: 切片之间的重叠字符数

    Returns:
        切片后的 Document 对象列表

    原理：按固定字符数切分，不考虑语义边界（可能导致句子被切断）
    """
    print(f"开始切片：chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")

    # 创建字符分割器
    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,        # 每个切片的字符数
        chunk_overlap=chunk_overlap,   # 重叠字符数（重要！）
        separator="\n",                # 分隔符（按换行符优先切分）
        length_function=len,           # 计算长度的函数
    )

    # 执行切分
    chunks = text_splitter.split_documents(documents)

    print(f"切片完成：从 {len(documents)} 个文档切分出 {len(chunks)} 个切片")
    return chunks


def split_documents_recursive(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    """
    递归切分文档（推荐方式）✨

    Args:
        documents: Document 对象列表
        chunk_size: 每个切片的字符数
        chunk_overlap: 切片之间的重叠字符数

    Returns:
        切片后的 Document 对象列表

    原理：
        1. 优先按段落换行符切分（保持语义完整性）
        2. 如果段落太长，按句子切分
        3. 如果句子太长，按单词切分
        4. 最后按字符强制切分

    递归顺序：\n\n → \n → " " → ""（按优先级尝试）
    """
    print(f"开始递归切片：chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")

    # 创建递归字符分割器
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,        # 每个切片的字符数
        chunk_overlap=chunk_overlap,   # 重叠字符数（重要！）
        length_function=len,           # 计算长度的函数
        separators=["\n\n", "\n", " ", ""]  # 分隔符优先级
    )

    # 执行切分
    chunks = text_splitter.split_documents(documents)

    print(f"切片完成：从 {len(documents)} 个文档切分出 {len(chunks)} 个切片")
    return chunks


def print_sample_chunks(chunks, num_samples: int = 3):
    """
    打印切片样本，便于检查切片质量

    Args:
        chunks: 切片后的 Document 对象列表
        num_samples: 要打印的样本数量
    """
    print("\n" + "="*60)
    print("📋 切片样本展示：")
    print("="*60)

    for i, chunk in enumerate(chunks[:num_samples]):
        print(f"\n【切片 {i+1}】")
        print(f"元数据: {chunk.metadata}")
        print(f"内容（前 200 字符）: {chunk.page_content[:200]}...")
        print(f"长度: {len(chunk.page_content)} 字符")


# ============================================================================
# 3. 保存切片结果（调试用）
# ============================================================================

def save_chunks_to_file(chunks, output_path: str = "chunks_output.txt"):
    """
    将切片保存到文本文件，便于人工检查

    Args:
        chunks: 切片后的 Document 对象列表
        output_path: 输出文件路径
    """
    print(f"\n正在保存切片到: {output_path}")

    with open(output_path, 'w', encoding='utf-8') as f:
        for i, chunk in enumerate(chunks):
            f.write(f"{'='*80}\n")
            f.write(f"切片 #{i+1}\n")
            f.write(f"来源: {chunk.metadata}\n")
            f.write(f"长度: {len(chunk.page_content)} 字符\n")
            f.write(f"{'='*80}\n")
            f.write(chunk.page_content)
            f.write("\n\n")

    print(f"保存完成！")


# ============================================================================
# 4. 主流程演示
# ============================================================================

def main():
    """
    主函数：演示完整的文档加载和切片流程
    """
    print("🚀 开始 RAG 系统文档处理流程\n")

    # ============================================
    # 创建示例文档（如果还没有的话）
    # ============================================
    demo_text = """
人工智能（AI）是计算机科学的一个分支，致力于创造能够执行通常需要人类智能的任务的系统。

这些任务包括：学习（从数据中获取信息）、推理（使用规则解决问题）、感知（通过传感器理解环境）和语言理解。

机器学习是人工智能的一个子领域，它使计算机系统能够从数据中学习并改进，而无需明确编程。

深度学习是机器学习的一个分支，使用多层神经网络来学习数据的表示。它在图像识别、自然语言处理等领域取得了巨大成功。

大语言模型（LLM）是深度学习的一种应用，通过在海量文本数据上预训练，掌握了语言的统计规律，能够生成连贯的文本。
    """

    demo_dir = Path("demo_docs")
    demo_dir.mkdir(exist_ok=True)

    demo_file = demo_dir / "demo.txt"
    if not demo_file.exists():
        with open(demo_file, 'w', encoding='utf-8') as f:
            f.write(demo_text.strip())
        print(f"已创建示例文档: {demo_file}\n")

    # ============================================
    # 步骤 1: 加载文档
    # ============================================
    documents = load_txt(str(demo_file))

    # 查看 Document 对象的结构
    print("\n📖 Document 对象结构:")
    print(f"- page_content: {documents[0].page_content[:50]}...")
    print(f"- metadata: {documents[0].metadata}")

    # ============================================
    # 步骤 2: 切片文档
    # ============================================
    # 使用递归切片（推荐）
    chunks = split_documents_recursive(
        documents,
        chunk_size=200,     # 每个切片 200 字符（方便演示）
        chunk_overlap=50    # 重叠 50 字符
    )

    # ============================================
    # 步骤 3: 查看切片结果
    # ============================================
    print_sample_chunks(chunks, num_samples=5)

    # ============================================
    # 步骤 4: 保存结果（调试用）
    # ============================================
    save_chunks_to_file(chunks, "demo_chunks.txt")

    print("\n✅ 模块一完成！文档已成功加载和切片。")
    print("💡 提示：可以检查 demo_chunks.txt 文件查看切片效果")


if __name__ == "__main__":
    main()
