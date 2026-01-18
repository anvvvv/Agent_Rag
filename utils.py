"""
工具函数和自定义工具类
"""

import os
from pathlib import Path
from typing import Optional, List

from smolagents import Tool


class SemanticRetriever(Tool):
    """
    语义检索工具，用于从向量数据库中检索相关文档
    """
    name = "semantic_retriever"
    description = """
    这是一个语义检索工具，用于从知识库中检索与查询相关的文档。
    输入应该是一个查询字符串。
    输出是与查询最相关的文档内容列表。
    """
    inputs = {
        "query": {
            "type": "string",
            "description": "用于检索的查询字符串"
        }
    }
    output_type = "string"

    def __init__(self, vectordb, top_k: int = 5):
        """
        初始化语义检索工具

        Args:
            vectordb: FAISS 向量数据库实例
            top_k: 返回的最相关文档数量
        """
        super().__init__()
        self.vectordb = vectordb
        self.top_k = top_k

    def forward(self, query: str) -> str:
        """
        执行语义检索

        Args:
            query: 查询字符串

        Returns:
            检索到的相关文档内容
        """
        # 使用向量数据库进行相似度搜索
        docs = self.vectordb.similarity_search(query, k=self.top_k)

        # 格式化检索结果
        if not docs:
            return "没有找到相关文档。"

        result = f"找到 {len(docs)} 个相关文档：\n\n"
        for i, doc in enumerate(docs, 1):
            result += f"### 文档 {i}\n"
            result += f"内容: {doc.page_content}\n"
            if doc.metadata and "url" in doc.metadata:
                result += f"来源: {doc.metadata['url']}\n"
            result += "\n"

        return result


def find_files(directories: List[str], base_path: str, pattern: str = "*.parquet") -> dict:
    """
    在指定目录中查找匹配的文件

    Args:
        directories: 要搜索的目录列表
        base_path: 基础路径
        pattern: 文件匹配模式

    Returns:
        包含找到的文件路径的字典
    """
    from glob import glob

    files = {}
    for directory in directories:
        search_path = Path(base_path) / directory
        if search_path.exists():
            matched_files = list(search_path.glob(pattern))
            if matched_files:
                files[directory] = [str(f) for f in matched_files]

    return files


def get_api_key(env_var: str = "DEEPSEEK_API_KEY", default: Optional[str] = None) -> Optional[str]:
    """
    从环境变量获取 API key

    Args:
        env_var: 环境变量名称
        default: 默认值

    Returns:
        API key 字符串
    """
    api_key = os.getenv(env_var, default)
    if not api_key and not default:
        print(f"警告: 未找到环境变量 {env_var}，请设置 API key")
    return api_key
