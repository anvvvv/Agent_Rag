"""
RAG (Retrieval-Augmented Generation) 系统
用于构建基于 FAISS 的向量数据库，实现文档检索功能
"""

import argparse
import json
from pathlib import Path

import datasets
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer


def load_knowledge_base(data_files, cache_dir='/tmp/tmp_dataset'):
    """
    加载知识库数据

    Args:
        data_files: 数据文件路径
        cache_dir: 缓存目录

    Returns:
        source_docs: Document 对象列表
    """
    print("正在加载知识库...")
    knowledge_base = datasets.load_dataset(
        'parquet',
        data_files=data_files,
        split='train',
        cache_dir=cache_dir
    )

    source_docs = [
        Document(page_content=doc["content"], metadata={"url": doc["url"]})
        for doc in knowledge_base
    ]

    print(f"知识库加载完成，共 {len(source_docs)} 个文档")
    print(f"第一个文档预览: {source_docs[0].page_content[:100]}...")

    return source_docs


def split_documents(source_docs, model_name, chunk_size=200, chunk_overlap=20,
                    cache_file='./data/rag/split_docs.json'):
    """
    分割文档为小块

    Args:
        source_docs: 原始文档列表
        model_name: tokenizer 模型路径
        chunk_size: 每块的大小
        chunk_overlap: 块之间的重叠大小
        cache_file: 缓存文件路径

    Returns:
        split_docs: 分割后的文档列表
    """
    if Path(cache_file).exists():
        print(f"发现缓存文件 {cache_file}，从缓存加载...")
        with open(cache_file, 'r', encoding='utf-8') as f:
            loaded_docs = json.load(f)
            split_docs = [Document(**doc) for doc in loaded_docs]
        print(f"从缓存加载了 {len(split_docs)} 个分割后的文档")
    else:
        print("开始分割文档...")
        text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=AutoTokenizer.from_pretrained(model_name),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", "", "."],
        )

        split_docs = text_splitter.split_documents(source_docs)
        print(f"分割完成，共 {len(split_docs)} 个文档块")
        print(f"前2个分割后的文档: {split_docs[:2]}")

        # 保存到缓存
        print(f"保存分割结果到 {cache_file}...")
        Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump([doc.model_dump() for doc in split_docs], f, ensure_ascii=False, indent=4)
        print("缓存保存成功")

    return split_docs


def load_vector_database(embedding_model, load_path='./data/rag/vectordb'):
    """
    加载已存在的向量数据库

    Args:
        embedding_model: embedding 模型
        load_path: 向量数据库路径

    Returns:
        vectordb: FAISS 向量数据库对象，如果不存在返回 None
    """
    vectordb_index = Path(load_path) / "index.faiss"
    vectordb_pkl = Path(load_path) / "index.pkl"

    if vectordb_index.exists() and vectordb_pkl.exists():
        print(f"发现已存在的向量数据库: {load_path}")
        print("正在加载向量数据库...")
        vectordb = FAISS.load_local(
            load_path,
            embedding_model,
            allow_dangerous_deserialization=True
        )
        print("向量数据库加载成功！")
        return vectordb
    else:
        print(f"向量数据库不存在: {load_path}")
        return None


def create_vector_database(split_docs, embedding_model, save_path='./data/rag/vectordb'):
    """
    创建并保存向量数据库

    Args:
        split_docs: 分割后的文档列表
        embedding_model: embedding 模型
        save_path: 向量数据库保存路径

    Returns:
        vectordb: FAISS 向量数据库对象
    """
    print("开始创建 FAISS 向量数据库...")
    print(f"需要处理 {len(split_docs)} 个文档块，这可能需要一些时间...")

    vectordb = FAISS.from_documents(split_docs, embedding_model)
    print("向量数据库创建成功！")

    print(f"保存向量数据库到 {save_path}...")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    vectordb.save_local(save_path)
    print("向量数据库保存成功！")

    return vectordb


def main(force_rebuild=False):
    """
    主函数：构建或加载 RAG 向量数据库

    Args:
        force_rebuild: 是否强制重建向量数据库，默认 False
    """
    # 配置参数
    data_files = './data/rag/validation.parquet'
    model_name = './data/gte-small-zh'
    tmp_path = '/tmp/tmp_dataset'
    split_cache_file = './data/rag/split_docs.json'
    vectordb_path = './data/rag/vectordb'

    # 创建 embedding 模型
    print("初始化 Embedding 模型...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': 'cuda'},  # 如果没有 GPU，改为 'cpu'
        encode_kwargs={'normalize_embeddings': True}
    )
    print("Embedding 模型初始化成功")

    # 检查是否需要重建向量数据库
    if not force_rebuild:
        vectordb = load_vector_database(embedding_model, vectordb_path)
        if vectordb is not None:
            print("\n" + "="*50)
            print("RAG 向量数据库加载完成！")
            print(f"向量数据库位置: {vectordb_path}")
            print("="*50)
            return vectordb

    # 如果向量数据库不存在或需要强制重建
    if force_rebuild:
        print("\n强制重建模式：将重新创建向量数据库")

    # 步骤1: 加载知识库
    source_docs = load_knowledge_base(data_files, tmp_path)

    # 步骤2: 分割文档
    split_docs = split_documents(
        source_docs,
        model_name,
        chunk_size=200,
        chunk_overlap=20,
        cache_file=split_cache_file
    )

    # 步骤3: 创建向量数据库
    vectordb = create_vector_database(split_docs, embedding_model, vectordb_path)

    print("\n" + "="*50)
    print("RAG 向量数据库构建完成！")
    print(f"向量数据库位置: {vectordb_path}")
    print(f"文档总数: {len(split_docs)}")
    print("="*50)

    return vectordb


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RAG 向量数据库构建工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python rag.py                    # 默认模式，如果向量库存在则加载，否则创建
  python rag.py --force-rebuild    # 强制重建向量库
        """
    )
    parser.add_argument(
        '--force-rebuild',
        action='store_true',
        help='强制重建向量数据库（即使已存在）'
    )

    args = parser.parse_args()
    main(force_rebuild=args.force_rebuild)
