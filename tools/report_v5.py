"""Tổng hợp lượt đo v5 so với v4 -> results/report_v5.json (dữ liệu cho trang báo cáo).
Chạy: python tools/report_v5.py"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"
SETS = [("diag", "Sơ đồ (ảnh)", True), ("diag2", "Sơ đồ 2 (ảnh)", True), ("hard", "Hình khó (ảnh)", True),
        ("user", "Câu team báo", False), ("holdout", "Đề chưa thấy", False), ("all3", "Chữ tổng hợp", False),
        ("ext", "Bộ đội bạn", False), ("calc", "Tính toán", False), ("meet2", "Ảnh Meet", True)]
TYPES = {"tf": "Đúng/Sai", "single": "Chọn 1", "multi": "Chọn nhiều", "calc": "Tính toán", "img": "Câu ảnh"}


def rows(tag):
    p = R / f"{tag}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["rows"] if isinstance(d, dict) else d


def sec(r):
    s = r.get("seconds")
    if s is None:
        s = (r.get("timings") or {}).get("total")
    return float(s) if s is not None else None


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p
    lo = int(k); hi = min(lo + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 1)


out = {"sets": [], "types": [], "regressions": [], "fixed": [], "slowest": []}
times = {k: [] for k in TYPES}
all_rows = []
for key, name, is_img in SETS:
    a, b = rows(f"{key}_img4"), rows(f"{key}_img5")
    if b is None:
        out["sets"].append({"key": key, "name": name, "done": False})
        continue
    ka = {(r["id"], r.get("rep", 0)): r for r in (a or [])}
    s5 = [sec(r) for r in b if sec(r) is not None]
    s4 = [sec(r) for r in (a or []) if sec(r) is not None]
    out["sets"].append({"key": key, "name": name, "done": True, "img": is_img,
                        "n": len(b), "ok5": sum(bool(r["ok"]) for r in b), "ok4": sum(bool(ka.get((r["id"], r.get("rep", 0)), {}).get("ok")) for r in b),
                        "avg5": round(sum(s5) / len(s5), 1) if s5 else None, "max5": round(max(s5), 1) if s5 else None,
                        "avg4": round(sum(s4) / len(s4), 1) if s4 else None, "max4": round(max(s4), 1) if s4 else None})
    for r in b:
        old = ka.get((r["id"], r.get("rep", 0)))
        item = {"set": name, "id": r["id"], "pred": r.get("pred"), "gold": r.get("gold"), "s": sec(r)}
        if old is not None and old["ok"] and not r["ok"]:
            out["regressions"].append(item)
        if old is not None and not old["ok"] and r["ok"]:
            out["fixed"].append(item)
        t = "img" if is_img else r.get("type", "single")
        if sec(r) is not None and t in times:
            times[t].append(sec(r))
            all_rows.append({**item, "type": TYPES[t]})

for k, name in TYPES.items():
    xs = times[k]
    if xs:
        out["types"].append({"key": k, "name": name, "n": len(xs), "p50": pct(xs, .5), "p90": pct(xs, .9),
                             "p95": pct(xs, .95), "max": round(max(xs), 1),
                             "hist": [sum(1 for x in xs if lo <= x < lo + 2) for lo in range(0, 90, 2)]})
out["slowest"] = sorted(all_rows, key=lambda r: -r["s"])[:10]
out["total"] = {"n": sum(s.get("n", 0) for s in out["sets"]), "ok5": sum(s.get("ok5", 0) for s in out["sets"]),
                "ok4": sum(s.get("ok4", 0) for s in out["sets"] if s.get("done"))}
(R / "report_v5.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("total", "regressions", "fixed")}, ensure_ascii=False))
for t in out["types"]:
    print(t["name"], t["n"], "p50", t["p50"], "p95", t["p95"], "max", t["max"])

# trang báo cáo: nhúng dữ liệu vào mẫu -> ../BAO_CAO_V5.html
import time as _t
tpl = (Path(__file__).resolve().parent / "report_v5_template.html").read_text(encoding="utf-8")
html = tpl.replace("__DATA__", json.dumps(out, ensure_ascii=False).replace("</", "<\\/")).replace("__TIME__", _t.strftime("%H:%M %d/%m/%Y"))
(R.parent.parent / "BAO_CAO_V5.html").write_text(html, encoding="utf-8")
print("-> BAO_CAO_V5.html")
