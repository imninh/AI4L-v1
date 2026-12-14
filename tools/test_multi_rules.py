"""Thử luật câu chọn nhiều (multi_rules) OFFLINE trên CPU: ngữ cảnh thật (retriever) + xác suất đã lưu của lần chạy gần nhất.
  python tools/test_multi_rules.py results/all3_r4.json results/holdout_r4.json"""
import ast, glob, json, os, sys
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from retriever import Retriever, query_for
from answer import format_context
import multi_rules
qs = {}
for f in glob.glob(str(ROOT / "data" / "*.json")):
    try:
        d = json.load(open(f, encoding="utf8"))
    except Exception:
        continue
    for q in d if isinstance(d, list) else []:
        if isinstance(q, dict) and q.get("type") == "multi" and q.get("options"):
            qs[q["id"]] = q
rows = {}
for f in sys.argv[1:]:
    for r in json.load(open(f, encoding="utf8"))["rows"]:
        if r["id"] in qs:
            rows[r["id"]] = r
r = Retriever(device="cpu")
thr, before, after = 0.45, 0, 0
for i, row in rows.items():
    q = qs[i]
    probs = row["probs"] if isinstance(row["probs"], dict) else ast.literal_eval(row["probs"])
    g = row["gold"]; gold = sorted(g if isinstance(g, list) else ast.literal_eval(g))
    ctx = format_context(r.search(query_for(q), k=6))
    p2, notes = multi_rules.adjust(q, ctx, probs, thr)
    a = sorted(k for k, v in probs.items() if v >= thr)
    b = sorted(k for k, v in p2.items() if v >= thr)
    before += a == gold; after += b == gold
    if a != b or notes:
        print(f"{i}: {a} -> {b} gold {gold} {'SỬA' if b == gold and a != gold else 'HỎNG' if a == gold and b != gold else ''} {notes}", flush=True)
print(f"đúng {before}/{len(rows)} -> {after}/{len(rows)}")
