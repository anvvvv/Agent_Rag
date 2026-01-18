"""
示例：如何使用 DeepSeek RAG Agent

这个脚本展示了如何在代码中集成和使用 DeepSeekRAGAgent
"""

from deepseek_agent import DeepSeekRAGAgent
import os


def example_single_query():
    """
    示例1: 单次查询
    """
    print("="*60)
    print("示例1: 单次查询")
    print("="*60)

    # 创建 agent（确保已设置 DEEPSEEK_API_KEY 环境变量）
    agent = DeepSeekRAGAgent(
        vectordb_path="./data/rag/vectordb",
        model_name="./data/gte-small-zh",
        top_k=5,
        device="cuda"  # 或 "cpu"
    )

    # 提问
    query = "什么是古文字学？"
    response = agent.chat(query, verbose=True)

    # 使用回复
    print(f"\n获得回复: {response[:100]}...")


def example_multiple_queries():
    """
    示例2: 多次查询
    """
    print("\n" + "="*60)
    print("示例2: 多次查询")
    print("="*60)

    agent = DeepSeekRAGAgent(
        vectordb_path="./data/rag/vectordb",
        top_k=3
    )

    queries = [
        "介绍一下李学勤",
        "古文字学有什么应用？",
        "宋向元是谁？"
    ]

    for query in queries:
        print(f"\n查询: {query}")
        response = agent.chat(query, verbose=False)
        print(f"回复: {response[:100]}...")


def example_interactive():
    """
    示例3: 交互式聊天
    """
    print("\n" + "="*60)
    print("示例3: 交互式聊天")
    print("="*60)

    agent = DeepSeekRAGAgent(
        vectordb_path="./data/rag/vectordb",
        top_k=5
    )

    # 启动交互式聊天
    agent.interactive_chat()


def example_custom_config():
    """
    示例4: 自定义配置
    """
    print("\n" + "="*60)
    print("示例4: 自定义配置")
    print("="*60)

    # 自定义所有参数
    agent = DeepSeekRAGAgent(
        vectordb_path="./data/rag/vectordb",
        model_name="./data/gte-small-zh",
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY"),  # 从环境变量读取
        deepseek_model="deepseek-chat",
        top_k=10,  # 检索更多文档
        device="cpu"  # 使用 CPU
    )

    response = agent.chat("中医门诊部是什么？")
    print(f"回复: {response}")


if __name__ == "__main__":
    print("""
DeepSeek RAG Agent 使用示例

注意：运行此脚本前，请确保：
1. 已构建向量数据库（运行 python rag.py）
2. 已设置 DeepSeek API key：
   export DEEPSEEK_API_KEY=sk-your-api-key-here

选择要运行的示例：
1. 单次查询
2. 多次查询
3. 交互式聊天（默认）
4. 自定义配置

或者直接运行:
    python deepseek_agent.py --query "你的问题"
    """)

    choice = input("\n请选择示例 (1/2/3/4) 或直接回车启动交互式聊天: ").strip()

    try:
        if choice == "1":
            example_single_query()
        elif choice == "2":
            example_multiple_queries()
        elif choice == "4":
            example_custom_config()
        else:
            # 默认启动交互式聊天
            example_interactive()
    except FileNotFoundError as e:
        print(f"\n错误: {e}")
        print("请先运行 'python rag.py' 构建向量数据库")
    except ValueError as e:
        print(f"\n错误: {e}")
        print("请设置 DEEPSEEK_API_KEY 环境变量")
    except Exception as e:
        print(f"\n发生错误: {e}")
