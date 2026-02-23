"""
文档加载与切片模块 - 简化版本供其他模块导入
"""

from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pathlib import Path


def load_txt(file_path: str):
    """加载单个 TXT 文件"""
    loader = TextLoader(file_path, encoding='utf-8')
    return loader.load()


def load_pdf(file_path: str):
    """加载单个 PDF 文件"""
    loader = PyPDFLoader(file_path)
    return loader.load()


def load_directory(directory_path: str, glob_pattern: str = "**/*.pdf"):
    """批量加载目录下的文档"""
    loader = DirectoryLoader(directory_path, glob=glob_pattern)
    return loader.load()


def split_documents_recursive(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    """递归切分文档（推荐方式）"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)
