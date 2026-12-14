"""Phân tích khâu tìm kiếm trên các bộ đề có trích dẫn căn cứ (dev, dev2, book), qua server đang chạy.

Với mỗi câu: tìm (các) đoạn trong kho chứa câu trích dẫn (so khớp BỎ DẤU, chịu lỗi OCR), rồi xem đoạn đó:
  - có lọt top-6 đưa cho mô hình không; đứng thứ mấy sau rerank
  - thứ hạng ở BM25 và ở dense (vector) -> căn cứ đến từ nhánh nào
  python tools/retrieval_report.py   -> results/retrieval_report.json + in tóm tắt
"""
import json, re, sys, unicodedata, urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY = (ROOT / ".app_key").read_text().strip()


def base(s):
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


chunks = [json.loads(l) for l in (ROOT / "data" / "chunks.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
cb = {c["id"]: base(c["section"] + " " + c["text"]) for c in chunks}
src = {c["id"]: c.get("source", "?") for c in chunks}


def gold_chunks(quote):
    """Các đoạn chứa trích dẫn: thử cả câu; nếu không thấy thì cắt trích dẫn theo '...'/câu và lấy đoạn chứa từng mảnh dài."""
    pieces = [p for p in re.split(r"\.\.\.|…|\n|(?<=[.;:])\s", quote) if len(base(p)) >= 25] or [quote]
    found = []
    for p in pieces:
        bp = base(p)
        hit = [cid for cid, t in cb.items() if bp in t]
        if not hit and len(bp) > 60:  # trích dẫn bị lệch vài chữ: thử khúc giữa 60 ký tự
            mid = bp[len(bp) // 2 - 30: len(bp) // 2 + 30]
            hit = [cid for cid, t in cb.items() if mid in t]
        for h in hit:
            if h not in found:
                found.append(h)
    return found


def post(qs):
    req = urllib.request.Request("http://127.0.0.1:8000/api/retrieve_debug",
                                 json.dumps({"questions": qs}, ensure_ascii=False).encode("utf8"),
                                 {"Content-Type": "application/json", "X-App-Key": KEY})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


rows = []
for setname, f in (("dev", "dev_extra.json"), ("dev2", "dev_extra2.json"), ("book", "dev_book.json")):
    qs = json.loads((ROOT / "data" / f).read_text(encoding="utf8"))
    res = []
    for i in range(0, len(qs), 10):
        res += post([{"question": q["question"], "options": q["options"]} for q in qs[i:i + 10]])
    for q, r in zip(qs, res):
        gold = gold_chunks(q["evidence"])
        info = []
        for g in gold:
            rk = r["ranks"].get(str(g)) or r["ranks"].get(g) or {}
            info.append({"chunk": g, "source": src.get(g), "rerank": rk.get("rerank"), "rrf": rk.get("rrf"),
                         "bm25": r["all_bm25"].get(str(g)) or r["all_bm25"].get(g),
                         "dense": r["all_dense"].get(str(g)) or r["all_dense"].get(g)})
        best = min((x for x in info if x["rerank"]), key=lambda x: x["rerank"], default=None)
        rows.append({"set": setname, "id": q["id"], "type": q["type"], "gold": info, "top6": r["top"],
                     "best_rerank": best["rerank"] if best else None,
                     "in_top6": bool(best and best["rerank"] <= 6)})
    print(setname, "xong", flush=True)

(ROOT / "results" / "retrieval_report.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf8")

found = [r for r in rows if r["gold"]]
print(f"\nTìm được đoạn căn cứ trong kho: {len(found)}/{len(rows)} câu (không thấy = trích dẫn lệch chữ so với kho)")
for setname in ("dev", "dev2", "book", None):
    rs = [r for r in found if setname is None or r["set"] == setname]
    pos = Counter(min(r["best_rerank"], 7) if r["best_rerank"] else 99 for r in rs)
    n = len(rs)
    print(f"[{setname or 'TẤT CẢ'}] n={n} | top1 {pos[1]} | top2 {pos[1]+pos[2]} | top6 {sum(v for k, v in pos.items() if k <= 6)}"
          f" ({100*sum(v for k, v in pos.items() if k <= 6)/max(1,n):.1f}%) | ngoài top6 {n - sum(v for k, v in pos.items() if k <= 6)}")
# căn cứ đến từ nhánh nào: so thứ hạng BM25 vs dense của đoạn căn cứ tốt nhất
win = Counter()
for r in found:
    g = min(r["gold"], key=lambda x: x["rerank"] or 999)
    b, d = g["bm25"] or 999, g["dense"] or 999
    win["cả hai top-5" if b <= 5 and d <= 5 else "BM25 tốt hơn" if b < d else "dense tốt hơn" if d < b else "ngang"] += 1
    win[f"bm25_top30={b <= 30}"] += 1
    win[f"dense_top30={d <= 30}"] += 1
print("Nhánh mang căn cứ về:", dict(win))
print("\nNGOÀI TOP-6:")
for r in found:
    if not r["in_top6"]:
        g = min(r["gold"], key=lambda x: x["rerank"] or 999)
        print(f"  {r['set']:5} {r['id']:5} {r['type']:6} rerank={g['rerank']} rrf={g['rrf']} bm25={g['bm25']} dense={g['dense']} chunk={g['chunk']}")
