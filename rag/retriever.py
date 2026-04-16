"""
向量检索器
从 ChromaDB 中检索与问题最相关的文档片段
"""
from typing import List, Dict
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from rag.indexer import EMBEDDING_MODEL, COLLECTION_NAME


class Retriever:
    def __init__(self, db_dir: str = ".chromadb", top_k: int = 5):
        self.top_k = top_k
        self.client = chromadb.PersistentClient(path=db_dir)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL),
            metadata={"hnsw:space": "cosine"},
        )

    def query(self, question: str, top_k: int = None) -> List[Dict]:
        """
        返回 top_k 个最相关的文档块，每条包含：
        {
            "content": str,      # 文本内容
            "source":  str,      # 来源文件路径
            "score":   float,    # 相似度（越小越相似，cosine distance）
        }
        """
        k = top_k or self.top_k
        total = self.collection.count()
        if total == 0:
            return []

        results = self.collection.query(
            query_texts=[question],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "content": doc,
                "source": meta.get("source", ""),
                "score": round(dist, 4),
            })

        return output

    def format_context(self, chunks: List[Dict]) -> str:
        """将检索结果拼成供 LLM 使用的上下文字符串"""
        if not chunks:
            return "（未找到相关资料）"
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(f"【资料{i}】来源: {chunk['source']}\n{chunk['content']}")
        return "\n\n".join(parts)
