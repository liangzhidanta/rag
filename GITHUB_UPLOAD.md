# 如何将项目上传到 GitHub

## 方法一：使用 GitHub 网页创建仓库（推荐）

### 步骤 1：创建 GitHub 仓库

1. 访问 https://github.com/new
2. 填写信息：
   - **Repository name**: `rag-system-tutorial`
   - **Description**: `完整的 RAG（检索增强生成）系统教程，从零构建生产级 RAG 系统`
   - **Public** 或 **Private**：选择 Public
   - **重要**：**不要**勾选 "Add a README file"、"Add .gitignore"、"Choose a license"
3. 点击 **Create repository**

### 步骤 2：推送代码

在项目目录下执行以下命令：

```bash
# 设置远程仓库
git remote add origin https://github.com/你的用户名/rag-system-tutorial.git

# 推送代码到 main 分支
git push -u origin main
```

---

## 方法二：使用 GitHub CLI（如果已安装）

```bash
# 创建仓库并推送（需要配置 GitHub token）
gh repo create rag-system-tutorial --public --source=. --remote=origin --description="完整的 RAG（检索增强生成）系统教程" --push
```

---

## 当前状态

项目已准备好上传到 GitHub：

```bash
✅ 代码已提交到本地仓库
✅ 分支名称：main
✅ 提交信息：feat: 完成 RAG 系统 5 个模块开发
✅ 文件列表：
   - ingestion_module.py (文档加载与切片)
   - vector_db_module.py (向量化与向量数据库)
   - retriever_module.py (检索器实现)
   - llm_integration_module.py (Prompt 模板与 LLM)
   - complete_rag_module.py (完整 RAG 流程)
   - RAG_Tutorial.ipynb (Jupyter Notebook)
   - README.md (项目文档)
   - requirements.txt (依赖包)
   - .gitignore (忽略规则)
   - demo_docs/demo.txt (示例文档)
```

---

## 提示

如果你还没有在 GitHub 上创建仓库，请按照上面的步骤先创建仓库，然后执行：

```bash
cd /Users/apple/code/rag
git remote add origin https://github.com/你的用户名/rag-system-tutorial.git
git push -u origin main
```

替换 `你的用户名` 为你的 GitHub 用户名即可！
