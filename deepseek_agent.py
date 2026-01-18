"""
DeepSeek Chat Agent with RAG
基于 DeepSeek 模型和 RAG 的智能问答系统
"""

import argparse
import os
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from smolagents import OpenAIServerModel, ToolCallingAgent, WebSearchTool

from utils import SemanticRetriever, get_api_key


class DeepSeekRAGAgent:
    """
    DeepSeek RAG Agent 主类
    """

    def __init__(
        self,
        vectordb_path: str = "./data/rag/vectordb",
        model_name: str = "./data/gte-small-zh",
        deepseek_api_key: str = None,
        deepseek_model: str = "deepseek-chat",
        top_k: int = 5,
        device: str = "cuda",
        enable_web_search: bool = True
    ):
        """
        初始化 DeepSeek RAG Agent

        Args:
            vectordb_path: 向量数据库路径
            model_name: embedding 模型路径
            deepseek_api_key: DeepSeek API key
            deepseek_model: DeepSeek 模型名称
            top_k: 检索文档数量
            device: 设备类型 (cuda/cpu)
            enable_web_search: 是否启用网络搜索工具
        """
        self.vectordb_path = vectordb_path
        self.model_name = model_name
        self.deepseek_api_key = deepseek_api_key or get_api_key("DEEPSEEK_API_KEY")
        self.deepseek_model = deepseek_model
        self.top_k = top_k
        self.device = device
        self.enable_web_search = enable_web_search

        # 初始化组件
        self.vectordb = None
        self.agent = None

        self._setup()

    def _setup(self):
        """
        设置 agent 的所有组件
        """
        print("正在初始化 DeepSeek RAG Agent...")

        # 1. 加载 embedding 模型
        print(f"加载 embedding 模型: {self.model_name}")
        embedding_model = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={'device': self.device},
            encode_kwargs={'normalize_embeddings': True}
        )

        # 2. 加载向量数据库
        print(f"加载向量数据库: {self.vectordb_path}")
        if not Path(self.vectordb_path).exists():
            raise FileNotFoundError(
                f"向量数据库不存在: {self.vectordb_path}\n"
                "请先运行 'python rag.py' 构建向量数据库"
            )

        self.vectordb = FAISS.load_local(
            self.vectordb_path,
            embedding_model,
            allow_dangerous_deserialization=True
        )
        print(f"向量数据库加载成功，包含 {self.vectordb.index.ntotal} 个向量")

        # 3. 创建语义检索工具
        print(f"创建语义检索工具 (top_k={self.top_k})")
        retriever_tool = SemanticRetriever(self.vectordb, top_k=self.top_k)

        # 3.5 创建工具列表
        tools = [retriever_tool]

        # 添加 WebSearch 工具（如果启用）
        if self.enable_web_search:
            print("添加网络搜索工具 (WebSearchTool)")
            web_search_tool = WebSearchTool()
            tools.append(web_search_tool)

        # 4. 初始化 DeepSeek 模型
        if not self.deepseek_api_key:
            raise ValueError(
                "DeepSeek API key 未设置！\n"
                "请设置环境变量 DEEPSEEK_API_KEY 或通过参数传入"
            )

        print(f"初始化 DeepSeek 模型: {self.deepseek_model}")
        model = OpenAIServerModel(
            model_id=self.deepseek_model,
            api_base="https://api.deepseek.com/v1",
            api_key=self.deepseek_api_key,
            flatten_messages_as_text=True,
        )

        # 5. 创建 Agent
        print("创建 ToolCallingAgent")
        self.agent = ToolCallingAgent(
            tools=tools,  # 使用工具列表（包含 SemanticRetriever 和可选的 WebSearchTool）
            model=model,
            max_steps=10
        )

        print("\n" + "="*60)
        print("DeepSeek RAG Agent 初始化完成！")
        print(f"已加载工具: {[tool.name for tool in tools]}")
        print("="*60 + "\n")

    def chat(self, query: str, verbose: bool = True) -> str:
        """
        与 agent 对话

        Args:
            query: 用户查询
            verbose: 是否打印详细信息

        Returns:
            agent 的回复
        """
        if verbose:
            print(f"\n用户: {query}")
            print("-" * 60)

        try:
            response = self.agent.run(query)

            if verbose:
                print(f"\nAgent: {response}")
                print("-" * 60)

            return response

        except Exception as e:
            error_msg = f"Agent 运行出错: {str(e)}"
            if verbose:
                print(f"\n错误: {error_msg}")
            return error_msg

    def interactive_chat(self):
        """
        交互式聊天模式
        """
        print("\n欢迎使用 DeepSeek RAG Agent！")
        print("输入 'exit' 或 'quit' 退出")
        print("输入 'clear' 清空历史")
        print("="*60 + "\n")

        while True:
            try:
                query = input("\n请输入问题: ").strip()

                if not query:
                    continue

                if query.lower() in ['exit', 'quit', '退出']:
                    print("\n再见！")
                    break

                if query.lower() in ['clear', '清空']:
                    # 重新创建 agent 以清空历史
                    print("\n清空对话历史...")
                    self._setup()
                    continue

                self.chat(query, verbose=True)

            except KeyboardInterrupt:
                print("\n\n检测到中断，退出...")
                break
            except Exception as e:
                print(f"\n发生错误: {str(e)}")
                continue


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(
        description="DeepSeek RAG Agent - 基于 RAG 的智能问答系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 使用默认配置启动（启用 WebSearch）
  python deepseek_agent.py

  # 禁用网络搜索（仅使用本地 RAG）
  python deepseek_agent.py --disable-web-search

  # 指定 API key
  python deepseek_agent.py --api-key sk-xxxxx

  # 指定向量数据库路径
  python deepseek_agent.py --vectordb-path ./data/rag/vectordb

  # 使用 CPU
  python deepseek_agent.py --device cpu

  # 单次查询模式
  python deepseek_agent.py --query "什么是人工智能？"

  # 设置环境变量（推荐）
  export DEEPSEEK_API_KEY=sk-xxxxx
  python deepseek_agent.py
        """
    )

    parser.add_argument(
        '--vectordb-path',
        type=str,
        default='./data/rag/vectordb',
        help='向量数据库路径'
    )
    parser.add_argument(
        '--model-name',
        type=str,
        default='./data/gte-small-zh',
        help='Embedding 模型路径'
    )
    parser.add_argument(
        '--api-key',
        type=str,
        default='sk-529625ed04cb43faaf800d785caa2344',
        help='DeepSeek API key（也可通过环境变量 DEEPSEEK_API_KEY 设置）'
    )
    parser.add_argument(
        '--deepseek-model',
        type=str,
        default='deepseek-chat',
        help='DeepSeek 模型名称'
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='检索的文档数量'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='设备类型'
    )
    parser.add_argument(
        '--enable-web-search',
        action='store_true',
        default=True,
        help='启用网络搜索工具（默认启用）'
    )
    parser.add_argument(
        '--disable-web-search',
        action='store_true',
        help='禁用网络搜索工具'
    )
    parser.add_argument(
        '--query',
        type=str,
        default=None,
        help='单次查询模式（不启动交互式聊天）'
    )

    args = parser.parse_args()

    # 处理 web search 开关
    enable_web_search = not args.disable_web_search if hasattr(args, 'disable_web_search') else args.enable_web_search

    # 创建 agent
    agent = DeepSeekRAGAgent(
        vectordb_path=args.vectordb_path,
        model_name=args.model_name,
        deepseek_api_key=args.api_key,
        deepseek_model=args.deepseek_model,
        top_k=args.top_k,
        device=args.device,
        enable_web_search=enable_web_search
    )

    # 单次查询或交互式模式
    if args.query:
        agent.chat(args.query, verbose=True)
    else:
        agent.interactive_chat()


if __name__ == "__main__":
    main()
