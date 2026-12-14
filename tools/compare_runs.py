"""So sánh TỪNG CÂU giữa hai lần chạy (chặn 'tăng chỗ này tụt chỗ khác').
python tools/compare_runs.py results/all3_v7.json results/all3_v8.json
In: câu mới ĐÚNG, câu mới SAI (hồi quy), và thời gian TB / max của mỗi lần. Thoát mã 1 nếu có hồi quy."""
import json
import sys


def load(path):
    d = json.load(open(path, encoding="utf8"))
    rows = d["rows"] if isinstance(d, dict) else d
    out = {}
    for r in rows:
        sec = r.get("seconds", r.get("sec", 0)) or 0
        out[r["id"]] = (bool(r["ok"]), float(sec))
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(a) & set(b))
fixed = [i for i in common if not a[i][0] and b[i][0]]
broke = [i for i in common if a[i][0] and not b[i][0]]
for name, d in (("TRƯỚC", a), ("SAU", b)):
    s = [d[i][1] for i in common]
    print(f"{name:5} đúng {sum(d[i][0] for i in common)}/{len(common)} | TB {sum(s) / len(s):.1f}s | max {max(s):.1f}s")
print("Mới ĐÚNG:", fixed or "-")
print("HỒI QUY (mới SAI):", broke or "-")
sys.exit(1 if broke else 0)
