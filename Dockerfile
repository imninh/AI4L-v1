# ─────────────────────────────────────────────────────────────
# AI4Industry 2026 — trợ lý kỹ thuật RAG, chạy OFFLINE trên GPU
# Build:  docker build -t <tendoi>/ai4i-rag:v1 .
# Thử:    docker run --gpus all --network none -p 8000:8000 <tendoi>/ai4i-rag:v1
# ─────────────────────────────────────────────────────────────
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    RAG_LLM=/app/models/Qwen3-VL-4B-Instruct \
    RAG_EMBED=/app/models/bge-m3 \
    RAG_RERANK=/app/models/bge-reranker-v2-m3 \
    PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# 1) Thư viện (ít đổi) — torch cu128 kèm sẵn thư viện CUDA, chỉ cần driver NVIDIA ở máy chủ
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2) Trọng số mô hình (~12,7 GB, ít đổi) — chép sẵn để không cần Internet.
#    Tách nhiều lớp (mỗi lớp <= 5 GB) để đẩy/kéo image ổn định, đứt mạng không phải làm lại từ đầu.
COPY models/bge-m3/ /app/models/bge-m3/
COPY models/bge-reranker-v2-m3/ /app/models/bge-reranker-v2-m3/
COPY models/Qwen3-VL-4B-Instruct/*.json models/Qwen3-VL-4B-Instruct/merges.txt /app/models/Qwen3-VL-4B-Instruct/
COPY models/Qwen3-VL-4B-Instruct/model-00002-of-00002.safetensors /app/models/Qwen3-VL-4B-Instruct/
COPY models/Qwen3-VL-4B-Instruct/model-00001-of-00002.safetensors /app/models/Qwen3-VL-4B-Instruct/

# 3) Dữ liệu tri thức + chỉ mục vector đã dựng sẵn
COPY data/chunks.jsonl /app/data/chunks.jsonl
COPY data/index/ /app/data/index/

# 4) Code (hay đổi nhất -> để cuối cho build lại nhanh)
COPY src/ /app/src/
COPY web/ /app/web/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=5 \
  CMD curl -fs http://localhost:8000/health | grep -q '"ok"' || exit 1
CMD ["python", "src/server.py", "--port", "8000"]
