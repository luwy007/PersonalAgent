"""
本地文档索引器
- 支持 .pdf / .docx / .txt / .md
- 文本分块后写入 ChromaDB（持久化到本地）
- 启动时自动检测 docs/ 目录变化并增量更新
"""
import os
import hashlib
from pathlib import Path
from typing import List, Tuple

import pdfplumber
from docx import Document
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# 使用多语言中文友好的 embedding 模型（首次运行自动下载，约 400MB）
EMBEDDING_MODEL = "shibing624/text2vec-base-chinese"
CHUNK_SIZE = 500        # 每块字符数
CHUNK_OVERLAP = 50      # 块间重叠字符数
COLLECTION_NAME = "local_docs"


def _get_embedding_fn():
    return SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)


def _read_pdf(path: Path) -> str:
    texts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                texts.append(t)
    return "\n".join(texts)


def _read_docx(path: Path) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(path)
    elif suffix == ".docx":
        return _read_docx(path)
    elif suffix in (".txt", ".md"):
        return _read_txt(path)
    return ""


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """按字符滑动窗口分块"""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


def _file_hash(path: Path) -> str:
    """用文件内容 MD5 检测变化"""
    h = hashlib.md5(path.read_bytes()).hexdigest()
    return h


class Indexer:
    def __init__(self, docs_dir: str = "docs", db_dir: str = ".chromadb"):
        self.docs_dir = Path(docs_dir)
        self.client = chromadb.PersistentClient(path=db_dir)
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=_get_embedding_fn(),
            metadata={"hnsw:space": "cosine"},
        )

    def index_all(self) -> Tuple[int, int]:
        """
        扫描 docs/ 下所有支持文件，增量写入向量库。
        返回 (新增块数, 跳过文件数)
        """
        supported = {".pdf", ".docx", ".txt", ".md"}
        added, skipped = 0, 0

        for file_path in sorted(self.docs_dir.rglob("*")):
            if file_path.suffix.lower() not in supported:
                continue

            file_id = str(file_path.relative_to(self.docs_dir))
            file_hash = _file_hash(file_path)

            # 检查文件是否已索引且未变化
            existing = self.collection.get(
                where={"source": file_id},
                limit=1,
                include=["metadatas"],
            )
            if existing["ids"] and existing["metadatas"][0].get("hash") == file_hash:
                skipped += 1
                continue

            # 文件有变化：先删旧数据
            if existing["ids"]:
                old_ids = self.collection.get(where={"source": file_id})["ids"]
                if old_ids:
                    self.collection.delete(ids=old_ids)

            # 读取 + 分块 + 写入
            text = _read_file(file_path)
            if not text.strip():
                continue

            chunks = _chunk_text(text)
            ids = [f"{file_id}::{i}" for i in range(len(chunks))]
            metadatas = [{"source": file_id, "hash": file_hash, "chunk": i} for i in range(len(chunks))]

            # ChromaDB 批量写入（每批最多 500）
            batch = 500
            for i in range(0, len(chunks), batch):
                self.collection.add(
                    ids=ids[i: i + batch],
                    documents=chunks[i: i + batch],
                    metadatas=metadatas[i: i + batch],
                )

            added += len(chunks)
            print(f"[Indexer] 已索引: {file_id}  ({len(chunks)} 块)")

        return added, skipped
