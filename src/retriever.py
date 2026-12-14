"""Bước 2 — Tìm kiếm lai (hybrid retrieval) + chấm lại (rerank).

  1. BM25 trên âm tiết + cặp âm tiết (bigram)  -> bắt đúng thuật ngữ: "Hamming", "RS-485", "10BASE-T"
  2. Embedding dày BGE-M3 (đa ngôn ngữ, hiểu tiếng Việt) -> bắt câu diễn đạt khác chữ
  3. Gộp hai danh sách bằng Reciprocal Rank Fusion (RRF)
  4. Cross-encoder bge-reranker-v2-m3 đọc (câu hỏi, đoạn) cùng lúc, chấm lại top-N

Index (vector + BM25) được dựng một lần và lưu ở data/index/ để chạy offline.
"""
import json
import math
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = Path(os.environ.get("RAG_CHUNKS", ROOT / "data" / "chunks.jsonl"))  # đổi kho tri thức để thử A/B
INDEX_DIR = ROOT / "data" / "index"
EMBED_MODEL = os.environ.get("RAG_EMBED", "BAAI/bge-m3")
RERANK_MODEL = os.environ.get("RAG_RERANK", "BAAI/bge-reranker-v2-m3")

STOP = set("và của là các cho được trong với một những này có không thì để khi đó như từ theo trên tại ra vào bị đã sẽ "
           "nào sau đây gì bao nhiêu thế nào".split())


def tokenize(text: str):
    text = unicodedata.normalize("NFC", text.lower())
    toks = re.findall(r"[\w\-./]+", text)
    toks = [t.strip(".-/") for t in toks]
    toks = [t for t in toks if t and t not in STOP]
    return toks + [a + "_" + b for a, b in zip(toks, toks[1:])]


class BM25:
    def __init__(self, docs, k1=1.4, b=0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(t.values()) for t in self.tfs], dtype=float)
        self.avg = self.lens.mean()
        df = Counter(w for tf in self.tfs for w in tf)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query):
        q = tokenize(query)
        s = np.zeros(len(self.tfs))
        for i, tf in enumerate(self.tfs):
            norm = self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
            for w in q:
                f = tf.get(w)
                if f:
                    s[i] += self.idf[w] * f * (self.k1 + 1) / (f + norm)
        return s


def load_chunks():
    return [json.loads(l) for l in CHUNKS.read_text(encoding="utf8").splitlines() if l.strip()]


def doc_text(c):
    # đưa tên mục vào văn bản được index: câu hỏi hay nhắc tên hệ thống/mục
    return f"{c['section']}\n{c['text']}"


class Retriever:
    def __init__(self, device="cuda", use_rerank=True):
        from sentence_transformers import SentenceTransformer, CrossEncoder
        self.chunks = load_chunks()
        self.docs = [doc_text(c) for c in self.chunks]
        self.bm25 = BM25(self.docs)
        # fp16 cho embedder + reranker: giảm ~2 GB VRAM để LLM không bị tràn sang RAM hệ thống
        self.embedder = SentenceTransformer(EMBED_MODEL, device=device, model_kwargs={"torch_dtype": "float16"})
        self.embedder.max_seq_length = 1024
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        # chỉ mục vector gắn với MÃ BĂM nội dung: đổi chữ trong kho -> tự tính lại (không chỉ so số lượng)
        import hashlib
        h = hashlib.sha1("\x00".join(self.docs).encode("utf8")).hexdigest()[:12]
        vec_path = INDEX_DIR / f"dense_{h}.npy"
        if vec_path.exists():
            self.vecs = np.load(vec_path)
        else:
            self.vecs = self.embedder.encode(self.docs, batch_size=16, normalize_embeddings=True,
                                             show_progress_bar=True)
            np.save(vec_path, self.vecs)
        self.reranker = CrossEncoder(RERANK_MODEL, device=device, max_length=1024,
                                     model_kwargs={"torch_dtype": "float16"}) if use_rerank else None

    def search(self, query, k=6, pool=30, rrf_k=60, keep_rrf=2):
        bm = self.bm25.scores(query)
        qv = self.embedder.encode([query], normalize_embeddings=True)[0]
        dense = self.vecs @ qv
        fused = Counter()
        for ranking in (np.argsort(-bm)[:pool], np.argsort(-dense)[:pool]):
            for r, i in enumerate(ranking):
                fused[int(i)] += 1.0 / (rrf_k + r + 1)
        cand = [i for i, _ in fused.most_common(pool)]
        if self.reranker is not None:
            import torch
            with torch.inference_mode():
                scores = self.reranker.predict([(query, self.docs[i]) for i in cand], batch_size=8)
            torch.cuda.empty_cache()
            order = np.argsort(-np.asarray(scores))
            rrf_top = cand[:keep_rrf]
            cand = [cand[j] for j in order]
            # Reranker đôi khi đẩy đoạn căn cứ xuống (vd e78: RRF hạng 1 -> rerank hạng 21).
            # Giữ chắc 2 đoạn đứng đầu RRF (BM25 + dense cùng đồng ý): nếu reranker loại thì THÊM vào (k+1, k+2),
            # không thay thế -> không đẩy căn cứ nào đang có ra ngoài.
            missing = [i for i in rrf_top if i not in cand[:k]]
            top = cand[:k] + missing
            return [self.chunks[i] for i in top]
        return [self.chunks[i] for i in cand[:k]]


    def search_debug(self, query, k=6, pool=30, rrf_k=60):
        """Như search, nhưng trả về THỨ HẠNG của mọi ứng viên ở từng tầng: BM25, dense, RRF, rerank (để phân tích)."""
        import torch
        bm = self.bm25.scores(query)
        qv = self.embedder.encode([query], normalize_embeddings=True)[0]
        dense = self.vecs @ qv
        bm_rank = {int(i): r + 1 for r, i in enumerate(np.argsort(-bm)[:200])}
        de_rank = {int(i): r + 1 for r, i in enumerate(np.argsort(-dense)[:200])}
        fused = Counter()
        for ranking in (np.argsort(-bm)[:pool], np.argsort(-dense)[:pool]):
            for r, i in enumerate(ranking):
                fused[int(i)] += 1.0 / (rrf_k + r + 1)
        cand = [i for i, _ in fused.most_common(pool)]
        rrf_rank = {i: r + 1 for r, i in enumerate(cand)}
        with torch.inference_mode():
            scores = self.reranker.predict([(query, self.docs[i]) for i in cand], batch_size=8)
        torch.cuda.empty_cache()
        order = np.argsort(-np.asarray(scores))
        rr = [cand[j] for j in order]
        return {"top": [self.chunks[i]["id"] for i in rr[:k]],
                "ranks": {self.chunks[i]["id"]: {"bm25": bm_rank.get(i), "dense": de_rank.get(i), "rrf": rrf_rank.get(i),
                                                 "rerank": r + 1, "score": float(scores[order[r]])}
                          for r, i in enumerate(rr)},
                "all_bm25": {self.chunks[i]["id"]: r for i, r in bm_rank.items()},
                "all_dense": {self.chunks[i]["id"]: r for i, r in de_rank.items()}}


def query_for(q):
    opts = " ".join(v for v in q["options"].values() if v.lower() not in ("đúng", "sai"))
    return f"{q['question']} {opts}".strip()
