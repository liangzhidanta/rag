"""
模块四：Prompt 模板与 LLM 调用 (Prompt Templates & LLM Integration)
====================================================================

功能：构建 Prompt 模板，将检索到的文档与用户问题结合，调用 LLM 生成答案

核心概念：
- PromptTemplate: 提示词模板，支持变量替换
- ChatPromptTemplate: 对话风格的提示词模板
- MessagesPlaceholder: 支持消息列表占位符
- LLMChain: 将 Prompt + LLM + 输出解析器组合成 Chain

本模块支持两种 LLM：
1. OpenAI API（需要 API Key）
2. 本地 Ollama（免费，推荐用于学习）
"""

import sys
sys.path.append('.')

from typing import List, Optional
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.prompts.chat import MessagesPlaceholder
from langchain.schema import Document, HumanMessage, SystemMessage
from langchain.chains import LLMChain
from langchain.schema.runnable import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# ============================================================================
# 1. Prompt 模板设计
# ============================================================================

def create_rag_prompt_template():
    """
    创建 RAG 专用的 Prompt 模板

    原理：
        将检索到的上下文文档和用户问题填入模板
        指导 LLM 基于上下文回答，避免幻觉

    Returns:
        PromptTemplate 对象
    """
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

    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )

    return prompt


def create_chat_rag_prompt_template():
    """
    创建对话风格的 RAG Prompt 模板

    Returns:
        ChatPromptTemplate 对象
    """
    template = ChatPromptTemplate.from_messages([
        SystemMessage(content="""你是一个专业的 AI 助手。请根据提供的上下文信息回答用户的问题。

回答要求：
1. 基于上下文信息回答，不要编造内容
2. 如果上下文不足，明确说明无法回答
3. 回答要准确、有条理
4. 可以引用上下文中的关键信息"""),
        HumanMessage(content="""【上下文信息】
{context}

【问题】
{question}""")
    ])

    return template


def create_conversational_rag_template():
    """
    创建支持对话历史的多轮对话 RAG 模板

    Returns:
        ChatPromptTemplate 对象
    """
    template = ChatPromptTemplate.from_messages([
        SystemMessage(content="""你是一个专业的 AI 助手，请基于以下上下文信息和对话历史回答用户问题。

【回答要求】
1. 优先使用提供的上下文信息
2. 结合对话历史理解用户的真实意图
3. 如果上下文信息不足，请诚实说明"""),
        MessagesPlaceholder(variable_name="chat_history"),  # 对话历史
        HumanMessage(content="""【上下文信息】
{context}

【当前问题】
{question}""")
    ])

    return template


# ============================================================================
# 2. 上下文格式化
# ============================================================================

def format_context(docs: List[Document]) -> str:
    """
    将检索到的文档列表格式化为上下文字符串

    Args:
        docs: 检索到的文档列表

    Returns:
        格式化后的上下文字符串

    原理：
        将多个文档拼接成一个字符串
        每个文档用分隔符和编号标识，便于 LLM 区分来源
    """
    context_parts = []

    for i, doc in enumerate(docs, 1):
        content = doc.page_content.strip()
        source = doc.metadata.get('source', '未知来源')

        context_parts.append(f"""
【文档 {i}】
来源：{source}
内容：{content}
""")

    return "\n".join(context_parts).strip()


def format_context_with_source(docs: List[Document]) -> str:
    """
    带详细来源信息的上下文格式化

    Args:
        docs: 检索到的文档列表

    Returns:
        格式化后的上下文字符串（带来源）
    """
    context_parts = []

    for i, doc in enumerate(docs, 1):
        content = doc.page_content.strip()
        metadata = doc.metadata

        # 构建来源信息字符串
        source_info = []
        if 'source' in metadata:
            source_info.append(f"文件: {metadata['source']}")
        if 'page' in metadata:
            source_info.append(f"页码: {metadata['page']}")

        source_str = " | ".join(source_info) if source_info else "来源: 未知"

        context_parts.append(f"""
[文档 {i} - {source_str}]
{content}
""")

    return "\n\n".join(context_parts).strip()


# ============================================================================
# 3. LLM 初始化
# ============================================================================

def init_openai_llm(api_key: str,
                    model_name: str = "gpt-3.5-turbo",
                    temperature: float = 0.0):
    """
    初始化 OpenAI LLM

    Args:
        api_key: OpenAI API Key
        model_name: 模型名称，如 gpt-3.5-turbo, gpt-4
        temperature: 温度参数，0.0 表示确定性输出

    Returns:
        ChatOpenAI 对象
    """
    print(f"正在初始化 OpenAI LLM: {model_name}")

    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        openai_api_key=api_key
    )

    print(f"✅ OpenAI LLM 初始化完成")
    return llm


def init_ollama_llm(model_name: str = "qwen2.5",
                    temperature: float = 0.0,
                    base_url: str = "http://localhost:11434"):
    """
    初始化 Ollama LLM（本地免费）

    Args:
        model_name: 模型名称，如 llama3, qwen2.5, mistral
        temperature: 温度参数，0.0 表示确定性输出
        base_url: Ollama 服务地址

    Returns:
        ChatOllama 对象

    使用前准备：
        1. 安装 Ollama: https://ollama.ai
        2. 拉取模型: ollama pull qwen2.5
        3. 启动服务: ollama serve
    """
    print(f"正在初始化 Ollama LLM: {model_name}")
    print(f"服务地址: {base_url}")
    print("💡 提示：请确保 Ollama 服务已启动（ollama serve）")

    try:
        from langchain_community.chat_models import ChatOllama

        llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=base_url
        )

        print(f"✅ Ollama LLM 初始化完成")
        return llm
    except ImportError:
        print("❌ 错误：未安装 langchain-community")
        print("请运行: pip install langchain-community")
        return None
    except Exception as e:
        print(f"❌ 连接 Ollama 失败: {e}")
        print("请确保 Ollama 服务已启动")
        return None


# ============================================================================
# 4. Chain 构建
# ============================================================================

def create_rag_chain(llm, prompt_template):
    """
    创建 RAG Chain

    Args:
        llm: LLM 实例
        prompt_template: Prompt 模板

    Returns:
        LLMChain 对象

    原理：
        Chain = Prompt + LLM + OutputParser
        使用 LLMChain 将它们串联起来
    """
    print("正在创建 RAG Chain...")

    chain = LLMChain(
        llm=llm,
        prompt=prompt_template,
        output_parser=StrOutputParser()
    )

    print("✅ RAG Chain 创建完成")
    return chain


def create_rag_chain_with_retriever(retriever, llm, prompt_template):
    """
    创建包含检索器的完整 RAG Chain

    Args:
        retriever: 检索器
        llm: LLM 实例
        prompt_template: Prompt 模板

    Returns:
        完整的 Chain 对象

    原理：
        RunnablePassthrough 传递问题
        retriever.invoke(question) 执行检索
        format_context 格式化检索结果
        最后传入 LLM 生成答案
    """
    print("正在创建完整 RAG Chain（含检索器）...")

    # 定义 Chain 的步骤
    def retrieve_and_format(inputs):
        """执行检索并格式化上下文"""
        question = inputs["question"]
        docs = retriever.invoke(question)
        context = format_context(docs)
        return {"context": context, "question": question}

    chain = (
        {"question": RunnablePassthrough()}
        | retrieve_and_format
        | prompt_template
        | llm
        | StrOutputParser()
    )

    print("✅ 完整 RAG Chain 创建完成")
    return chain


# ============================================================================
# 5. 答案生成与解析
# ============================================================================

def generate_answer(chain, question: str, context: str = None):
    """
    使用 Chain 生成答案

    Args:
        chain: Chain 对象
        question: 用户问题
        context: 上下文（可选，如果不提供则 Chain 需要包含检索器）

    Returns:
        LLM 生成的答案
    """
    print(f"\n{'='*70}")
    print(f"🤖 正在生成答案...")
    print(f"问题: {question}")
    print(f"{'='*70}")

    if context is not None:
        # 需要提供上下文
        result = chain.invoke({"context": context, "question": question})
    else:
        # Chain 内部包含检索器，只需提供问题
        result = chain.invoke(question)

    print(f"\n【生成的答案】")
    print(result)
    print(f"\n{'='*70}")

    return result


def generate_answer_with_docs(llm, prompt_template, question: str, docs: List[Document]):
    """
    直接使用检索到的文档生成答案

    Args:
        llm: LLM 实例
        prompt_template: Prompt 模板
        question: 用户问题
        docs: 检索到的文档列表

    Returns:
        LLM 生成的答案
    """
    # 格式化上下文
    context = format_context_with_source(docs)

    print(f"\n{'='*70}")
    print(f"🤖 正在生成答案...")
    print(f"问题: {question}")
    print(f"使用的文档数: {len(docs)}")
    print(f"{'='*70}")

    # 直接调用 LLM
    from langchain.schema import HumanMessage

    messages = [
        HumanMessage(content=f"""
【上下文信息】
{context}

【问题】
{question}
""")
    ]

    answer = llm.invoke(messages).content

    print(f"\n【生成的答案】")
    print(answer)
    print(f"\n{'='*70}")

    return answer


# ============================================================================
# 6. 主流程演示
# ============================================================================

def main():
    """
    主函数：演示 Prompt 模板与 LLM 调用
    """
    print("🚀 开始 Prompt 模块与 LLM 集成\n")

    # ============================================
    # 步骤 1: 创建 Prompt 模板
    # ============================================
    print("="*70)
    print("1. 创建 Prompt 模板")
    print("="*70)

    rag_prompt = create_rag_prompt_template()
    chat_rag_prompt = create_chat_rag_prompt_template()

    # 打印模板内容
    print(f"\n基础 RAG 模板预览:")
    print(rag_prompt.template[:200] + "...")

    # ============================================
    # 步骤 2: 测试上下文格式化
    # ============================================
    print("\n" + "="*70)
    print("2. 测试上下文格式化")
    print("="*70)

    from ingestion_module import load_txt, split_documents_recursive
    from vector_db_module import init_embedding_model, load_vector_store

    # 加载数据
    embeddings = init_embedding_model()
    vector_store = load_vector_store(embeddings, "demo_faiss_index")
    docs = vector_store.similarity_search("什么是深度学习？", k=2)

    context = format_context(docs)
    print(f"\n格式化后的上下文:")
    print(context)

    # ============================================
    # 步骤 3: 初始化 LLM
    # ============================================
    print("\n" + "="*70)
    print("3. 初始化 LLM")
    print("="*70)

    print("\n请选择 LLM 类型：")
    print("1. OpenAI API（需要 API Key）")
    print("2. Ollama（本地免费，推荐用于学习）")
    print("3. 跳过 LLM 调用（仅演示模板）")

    # 默认选择跳过（因为用户可能没有配置）
    choice = "3"

    llm = None
    if choice == "1":
        api_key = input("请输入 OpenAI API Key: ").strip()
        if api_key:
            llm = init_openai_llm(api_key)
    elif choice == "2":
        llm = init_ollama_llm("qwen2.5")
    else:
        print("\n⚠️  跳过 LLM 初始化，仅演示模板和格式化")

    # ============================================
    # 步骤 4: 测试答案生成（如果有 LLM）
    # ============================================
    if llm:
        print("\n" + "="*70)
        print("4. 测试答案生成")
        print("="*70)

        # 方法一：直接使用文档生成
        generate_answer_with_docs(llm, rag_prompt, "什么是深度学习？", docs)

        # 方法二：使用 Chain
        chain = create_rag_chain(llm, rag_prompt)
        generate_answer(chain, "什么是机器学习？", context)
    else:
        print("\n" + "="*70)
        print("4. 模拟答案生成流程")
        print("="*70)

        print(f"\n问题: 什么是深度学习？")
        print(f"\n已准备好上下文（{len(docs)} 个文档）")
        print(f"Prompt 模板已创建")
        print(f"\n⚠️  如需实际生成答案，请:")
        print("   - 安装 Ollama 并启动服务")
        print("   - 或提供 OpenAI API Key")
        print("   - 然后重新运行此脚本")

    print("\n✅ 模块四完成！")
    print("💡 核心概念总结:")
    print("   - PromptTemplate: 支持变量替换的提示词模板")
    print("   - Chain: 将 Prompt + LLM + Parser 串联")
    print("   - Retriever + Chain: 构建完整的 RAG 流程")


if __name__ == "__main__":
    main()
