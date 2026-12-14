"""Kiểm tra đoạn căn cứ (evidence_chunk) có lọt top-k sau rerank không. Chạy CPU, không tranh GPU với server.
  python tools/retrieval_diag.py dev_book.json [id ...]"""
import json, sys, os
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retriever import Retriever, query_for
ROOT = Path(__file__).resolve().parents[1]
qs = json.loads((ROOT / "data" / sys.argv[1]).read_text(encoding="utf8"))
ids = set(sys.argv[2:])
if ids:
    qs = [q for q in qs if q["id"] in ids]
r = Retriever(device="cpu")
hit = 0
for q in qs:
    res = r.search(query_for(q), k=6)
    got = [c["id"] for c in res]
    rank = got.index(q["evidence_chunk"]) + 1 if q["evidence_chunk"] in got else None
    hit += rank is not None
    print(f"{q['id']:5} evid={q['evidence_chunk']:5} rank={rank} top6={got} | {[c['section'][:30] for c in res[:3]]}", flush=True)
print(f"recall@6 = {hit}/{len(qs)}")
