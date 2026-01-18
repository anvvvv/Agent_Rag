# Baike RAG - 基于 DeepSeek 的智能问答系统

这是一个基于 RAG（Retrieval-Augmented Generation）技术的智能问答系统，使用 FAISS 向量数据库进行语义检索，结合 DeepSeek 大语言模型生成高质量回答。

## 功能特点

- 🚀 **高效检索**：基于 FAISS 的向量数据库，支持快速语义搜索
- 🤖 **智能对话**：集成 DeepSeek 大语言模型，提供准确的回答
- 💾 **缓存机制**：智能缓存向量数据库，避免重复计算
- 🔧 **灵活配置**：支持命令行参数和环境变量配置
- 💬 **交互式聊天**：支持持续对话和单次查询两种模式

## 项目结构

```
Baike_Rag/
├── rag.py                 # 向量数据库构建脚本
├── deepseek_agent.py      # DeepSeek RAG Agent 主程序
├── utils.py               # 工具函数和自定义工具类
├── data/
│   ├── rag/
│   │   ├── validation.parquet      # 原始数据
│   │   ├── split_docs.json         # 分割后的文档缓存
│   │   └── vectordb/               # FAISS 向量数据库
│   └── gte-small-zh/               # Embedding 模型
└── README.md              # 本文件
```

## 安装依赖

```bash
pip install datasets
pip install langchain
pip install langchain-community
pip install langchain-core
pip install langchain-text-splitters
pip install transformers
pip install faiss-cpu  # 或 faiss-gpu
pip install sentence-transformers
pip install smolagents
```

## 快速开始

### 步骤 1: 构建向量数据库

首次使用需要构建向量数据库：

```bash
# 构建向量数据库（首次运行）
python rag.py

# 如果向量库已存在，会自动加载（非常快）
python rag.py

# 强制重建向量库
python rag.py --force-rebuild
```

构建完成后，向量数据库将保存在 `./data/rag/vectordb/` 目录。

### 步骤 2: 配置 DeepSeek API Key

有两种方式配置 API key：

**方式 1: 设置环境变量（推荐）**

```bash
export DEEPSEEK_API_KEY=sk-your-api-key-here
```

**方式 2: 通过命令行参数**

```bash
python deepseek_agent.py --api-key sk-your-api-key-here
```

### 步骤 3: 启动 Agent

**交互式聊天模式（默认）：**

```bash
python deepseek_agent.py
```

启动后可以持续对话，输入 `exit` 或 `quit` 退出。

**单次查询模式：**

```bash
python deepseek_agent.py --query "什么是古文字学？"
```

## 使用示例

### 交互式对话

```bash
$ python deepseek_agent.py

正在初始化 DeepSeek RAG Agent...
加载 embedding 模型: ./data/gte-small-zh
加载向量数据库: ./data/rag/vectordb
向量数据库加载成功，包含 67785 个向量
创建语义检索工具 (top_k=5)
初始化 DeepSeek 模型: deepseek-chat
创建 ToolCallingAgent

============================================================
DeepSeek RAG Agent 初始化完成！
============================================================

欢迎使用 DeepSeek RAG Agent！
输入 'exit' 或 'quit' 退出
输入 'clear' 清空历史
============================================================

请输入问题: 什么是古文字学？
------------------------------------------------------------

Agent: 古文字学是一门研究古代文字的学科...
------------------------------------------------------------

请输入问题: exit

再见！
```

### 单次查询

```bash
python deepseek_agent.py --query "介绍一下李学勤"
```

## 命令行参数

### rag.py 参数

```bash
python rag.py --help

选项:
  --force-rebuild    强制重建向量数据库（即使已存在）
```

### deepseek_agent.py 参数

```bash
python deepseek_agent.py --help

选项:
  --vectordb-path PATH      向量数据库路径（默认: ./data/rag/vectordb）
  --model-name PATH         Embedding 模型路径（默认: ./data/gte-small-zh）
  --api-key KEY            DeepSeek API key
  --deepseek-model MODEL   DeepSeek 模型名称（默认: deepseek-chat）
  --top-k N                检索的文档数量（默认: 5）
  --device DEVICE          设备类型 cuda/cpu（默认: cuda）
  --query TEXT             单次查询模式
```

## 高级用法

### 自定义检索数量

```bash
# 检索更多相关文档（提高准确性但增加成本）
python deepseek_agent.py --top-k 10

# 检索更少文档（降低成本但可能影响准确性）
python deepseek_agent.py --top-k 3
```

### 使用 CPU

如果没有 GPU，可以使用 CPU 运行：

```bash
python deepseek_agent.py --device cpu
```

### 使用不同的向量数据库

```bash
python deepseek_agent.py --vectordb-path /path/to/your/vectordb
```

## 代码集成

你也可以在自己的代码中使用 DeepSeekRAGAgent：

```python
from deepseek_agent import DeepSeekRAGAgent

# 创建 agent
agent = DeepSeekRAGAgent(
    vectordb_path="./data/rag/vectordb",
    deepseek_api_key="sk-your-api-key",
    top_k=5
)

# 单次查询
response = agent.chat("什么是古文字学？")
print(response)

# 交互式聊天
agent.interactive_chat()
```

## 注意事项

1. **API Key 安全**：不要在代码中硬编码 API key，建议使用环境变量
2. **向量数据库**：首次运行需要构建向量数据库，这可能需要一些时间
3. **GPU 加速**：建议使用 GPU 加速 embedding 模型，显著提高速度
4. **成本控制**：增加 `top_k` 会检索更多文档，可能增加 API 调用成本

## 常见问题

### Q: 如何获取 DeepSeek API Key？

A: 访问 [DeepSeek 官网](https://platform.deepseek.com/) 注册并获取 API key。

### Q: 向量数据库在哪里？

A: 默认保存在 `./data/rag/vectordb/` 目录，包含 `index.faiss` 和 `index.pkl` 两个文件。

### Q: 如何更新知识库？

A: 更新数据后，运行 `python rag.py --force-rebuild` 重新构建向量数据库。

### Q: 可以使用其他 LLM 吗？

A: 可以，修改 `deepseek_agent.py` 中的模型初始化部分即可。

## 技术栈

- **向量数据库**: FAISS
- **Embedding 模型**: GTE-small-zh
- **LLM**: DeepSeek Chat
- **框架**: LangChain, Smolagents

## License

MIT

## 联系方式

如有问题或建议，欢迎提 Issue。
