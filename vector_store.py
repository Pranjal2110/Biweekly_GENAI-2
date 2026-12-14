"""ChromaDB vector store with SentenceTransformer embeddings and persistence."""

import hashlib
import json
import os
import chromadb
from sentence_transformers import SentenceTransformer

from ingestion import extract_pages
from chunking import chunk_pages

DEFAULT_PDF_PATH = os.path.join("data", "mirai_academic_and_hostel_handbook_50p.pdf")
DEFAULT_PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "mirai_policy_handbook"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def _file_sha256(path: str) -> str:
    """Compute SHA-256 hash of a file to detect changes."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


class PolicyVectorStore:
    """Manages persistent ChromaDB storage and semantic search for policy chunks."""

    def __init__(
        self,
        pdf_path: str = DEFAULT_PDF_PATH,
        persist_dir: str = DEFAULT_PERSIST_DIR,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.pdf_path = pdf_path
        self.persist_dir = persist_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.meta_path = os.path.join(persist_dir, "index_meta.json")

        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.collection = self._ensure_indexed()

    def _is_index_current(self, pdf_hash: str) -> bool:
        """Check whether the persisted ChromaDB index matches the current PDF and config."""
        if not os.path.isfile(self.meta_path):
            return False
        try:
            with open(self.meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            collection = self.client.get_or_create_collection(name=COLLECTION_NAME)
            return (
                meta.get("pdf_sha256") == pdf_hash
                and meta.get("chunk_size") == self.chunk_size
                and meta.get("chunk_overlap") == self.chunk_overlap
                and collection.count() == meta.get("chunk_count", -1)
                and collection.count() > 0
            )
        except Exception:
            return False

    def _ensure_indexed(self):
        """Load existing collection if valid, otherwise ingest, chunk, embed, and store."""
        if not os.path.isfile(self.pdf_path):
            raise FileNotFoundError(f"Assigned PDF not found at: {self.pdf_path}")

        pdf_hash = _file_sha256(self.pdf_path)
        if self._is_index_current(pdf_hash):
            return self.client.get_or_create_collection(name=COLLECTION_NAME)

        # Rebuild index cleanly to prevent duplicate or stale chunks
        try:
            self.client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass

        collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        pages = extract_pages(self.pdf_path)
        chunks = chunk_pages(
            pages,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()

        ids = [c["chunk_id"] for c in chunks]
        metadatas = [{"page": c["page"], "source": c["source"]} for c in chunks]

        # Upsert in batches to stay well within ChromaDB limits
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            collection.upsert(
                ids=ids[i : i + batch_size],
                embeddings=embeddings[i : i + batch_size],
                documents=texts[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "pdf_sha256": pdf_hash,
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                    "pages_processed": len(pages),
                    "chunk_count": len(chunks),
                },
                f,
                indent=2,
            )

        return collection

    def query(self, question: str, top_k: int = 6) -> list[dict]:
        """Retrieve the top-k most semantically similar chunks for a question."""
        if not question or not question.strip():
            return []

        query_embedding = self.embedder.encode(
            [question.strip()],
            normalize_embeddings=True,
        ).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        if not results or not results.get("ids") or not results["ids"][0]:
            return hits

        for chunk_id, doc, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({
                "chunk_id": chunk_id,
                "page": meta["page"],
                "source": meta["source"],
                "text": doc,
                "distance": dist,
            })

        return hits
