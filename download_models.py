"""Tải trọng số các mô hình vào ./models để chép vào Docker image (chạy offline trên máy BTC).

  python download_models.py            # mặc định: Qwen3-VL-4B + BGE-M3 + reranker
  RAG_LLM=Qwen/Qwen3-4B-Instruct-2507 python download_models.py
"""
import os
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = {
    "llm": os.environ.get("RAG_LLM", "Qwen/Qwen3-VL-4B-Instruct"),
    "embed": "BAAI/bge-m3",
    "rerank": "BAAI/bge-reranker-v2-m3",
}
# chỉ lấy file cần cho PyTorch (bỏ bản ONNX, ảnh minh hoạ... cho image nhẹ hơn)
ALLOW = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "*.jinja", "1_Pooling/*", "sentencepiece*",
         "*.py", "merges.txt", "vocab*"]

out = Path(__file__).parent / "models"
for role, repo in MODELS.items():
    dst = out / repo.split("/")[-1]
    print(f"[{role}] {repo} -> {dst}")
    snapshot_download(repo, local_dir=dst, allow_patterns=ALLOW)
print("Xong. Tổng dung lượng:", round(sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9, 2), "GB")
