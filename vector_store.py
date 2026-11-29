import os
import json
import numpy as np
import faiss

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    RecursiveCharacterTextSplitter = None

def chunk_pages(pages: list[dict], chunk_size: int = 800, chunk_overlap: int = 120) -> list[dict]:
    """Splits extracted page texts into overlapping chunks while preserving metadata."""
    chunks = []
    if RecursiveCharacterTextSplitter is not None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        for p in pages:
            for piece in splitter.split_text(p["text"]):
                if piece.strip():
                    chunks.append({
                        "source": p["source"],
                        "page": p["page"],
                        "text": piece.strip()
                    })
    else:
        step = max(chunk_size - chunk_overlap, 1)
        for p in pages:
            txt = p["text"]
            for start in range(0, len(txt), step):
                piece = txt[start:start + chunk_size].strip()
                if piece:
                    chunks.append({
                        "source": p["source"],
                        "page": p["page"],
                        "text": piece
                    })
                if start + chunk_size >= len(txt):
                    break
    return chunks

class FAISSVectorStore:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.embedder = None
        self.tfidf = None
        self.backend = "sentence-transformers"
        try:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(model_name)
        except Exception:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
            self.backend = "tfidf-fallback"

        self.index = None
        self.chunks = []

    def _encode(self, texts: list[str], fit: bool = False) -> np.ndarray:
        if self.backend == "sentence-transformers":
            vecs = self.embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            return vecs.astype("float32")
        else:
            if fit:
                mat = self.tfidf.fit_transform(texts).toarray()
            else:
                mat = self.tfidf.transform(texts).toarray()
            norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-10
            return (mat / norms).astype("float32")

    def build_index(self, chunks: list[dict]):
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        embeddings = self._encode(texts, fit=True)
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        if self.index is None or not self.chunks:
            return []
        q_vec = self._encode([query], fit=False)
        scores, indices = self.index.search(q_vec, min(top_k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                item = dict(self.chunks[idx])
                item["score"] = round(float(score), 4)
                results.append(item)
        return results

    def save_local(self, folder_path: str = "vector_store/saved_index"):
        os.makedirs(folder_path, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, os.path.join(folder_path, "faiss.index"))
            with open(os.path.join(folder_path, "chunks.json"), "w", encoding="utf-8") as f:
                json.dump(self.chunks, f, indent=2)

    def load_local(self, folder_path: str = "vector_store/saved_index") -> bool:
        idx_file = os.path.join(folder_path, "faiss.index")
        chk_file = os.path.join(folder_path, "chunks.json")
        if os.path.exists(idx_file) and os.path.exists(chk_file):
            self.index = faiss.read_index(idx_file)
            with open(chk_file, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            return True
        return False
