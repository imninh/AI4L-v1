"""Giải TẤT ĐỊNH câu tra BẢNG ĐÁNH DẤU (ô 'X' / trống / '0') khi đề nêu rõ "Bảng x.y".

Mô hình 4B đọc bảng dấu X hay nhầm hàng/cột và bỏ quên vế phủ định ("chỉ đáp ứng MÀ KHÔNG yêu cầu").
Ở đây đọc thẳng bảng trong kho tri thức rồi lọc bằng code. Hai dạng:
  A) đề nêu MỘT hàng, các phương án là tập cột  ("hàm mã 19 được bộ điều khiển nào hỗ trợ?" -> "884 và M84")
  B) các phương án là tên hàng, đề nêu điều kiện trên cột ("PLC chỉ đáp ứng mà không yêu cầu" -> các dịch vụ thoả)
Chỉ trả lời khi mọi phương án đều nhận diện được và kết quả là duy nhất (chọn 1) / khác rỗng (chọn nhiều);
còn lại trả None để mô hình làm như cũ.
"""
import json
import re
from functools import lru_cache

from multi_rules import fold

MARK_YES = {"x", "✓", "v"}
MARK_NO = {"", "0", "-", "o"}


def _unk(v):
    """Ô có chú thích ('(1)', 'X(2)'): không kết luận được -> hàng chạm ô này thì bỏ cuộc."""
    return re.fullmatch(r"x?\s*\(\d\)\s*", v) is not None


@lru_cache(maxsize=1)
def _tables():
    from retriever import CHUNKS
    out = {}
    for line in CHUNKS.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        text = json.loads(line)["text"]
        for m in re.finditer(r"Bảng\s*(\d+\.\d+)[^\n]*\n((?:\s*\|.*\n?)+)", text):
            rows = [[c.strip() for c in r.strip().strip("|").split("|")]
                    for r in m.group(2).strip().splitlines() if r.strip().startswith("|")]
            rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c) or not c for c in r)]
            if len(rows) < 3:
                continue
            head, body = rows[0], [r for r in rows[1:] if len(r) == len(rows[0])]
            if len(body) < 2:
                continue
            marks = [k for k in range(len(head))
                     if all(fold(r[k]) in MARK_YES | MARK_NO or _unk(fold(r[k])) for r in body) and any(fold(r[k]) in MARK_YES for r in body)]
            if len(marks) < 2 or sum(fold(r[k]) in MARK_YES for r in body for k in marks) < 3:
                continue
            out.setdefault(m.group(1), (head, body, marks))
    return out


def _col_keys(head, marks):
    """Cụm nhận diện từng cột đánh dấu: bỏ các từ chung mọi cột ('PLC yêu cầu' / 'PLC đáp ứng' -> 'yeu cau' / 'dap ung')."""
    words = [fold(head[k]).split() for k in marks]
    from collections import Counter
    cnt = Counter(w for ws in words for w in set(ws))
    common = {w for w, c in cnt.items() if c >= 2}   # từ lặp ở >= 2 cột ('PLC') không phân biệt được cột
    keys = {}
    for k, w in zip(marks, words):
        key = " ".join(x for x in w if x not in common) or " ".join(w)
        keys[k] = key
    return keys


def _has(text_f, key):
    return re.search(r"(?<![\w])" + re.escape(key) + r"(?![\w])", text_f) is not None


def _row_of(text_f, head, body, marks):
    """Các hàng có tên (ô không phải cột đánh dấu, dài >= 4) xuất hiện trong text."""
    hits = []
    for i, r in enumerate(body):
        names = [fold(r[k]) for k in range(len(head)) if k not in marks and len(r[k]) >= 4 and not r[k].isdigit()]
        if any(_has(text_f, n) for n in names):
            hits.append(i)
    return hits


def table_solve(q):
    text = q["question"]
    m = re.search(r"Bảng\s*(\d+\.\d+)", text)
    if not m:
        return None
    tab = _tables().get(m.group(1))
    if not tab:
        return None
    head, body, marks = tab
    keys = _col_keys(head, marks)
    qf = fold(text)
    opts = {k: fold(v) for k, v in q["options"].items()}
    multi = q["type"] == "multi"

    # ---- Dạng A: đề nêu đúng 1 hàng; phương án là tập cột ----
    rows_q = _row_of(qf, head, body, marks)
    col_sets = {o: {k for k, key in keys.items() if _has(v, key)} for o, v in opts.items()}
    if len(rows_q) == 1 and all(col_sets.values()) and not multi:
        if re.search(r"\bkhong\b", qf):
            return None   # hỏi phủ định ("không hỗ trợ") -> để mô hình
        row = body[rows_q[0]]
        if any(_unk(fold(row[k])) for k in marks):
            return None
        yes = {k for k in marks if fold(row[k]) in MARK_YES}
        hit = [o for o, s in col_sets.items() if s == yes]
        if len(hit) == 1:
            return hit, f"Bảng {m.group(1)}, hàng '{' | '.join(row[:2])}': có X ở " + ", ".join(head[k] for k in sorted(yes))
        return None

    # ---- Dạng B: phương án là tên hàng; đề nêu điều kiện trên cột ----
    opt_rows = {}
    for o, v in opts.items():
        r = _row_of(v, head, body, marks)
        r = [i for i in r if any(fold(body[i][k]) == v.strip(" .") or v.strip(" .") in fold(body[i][k])
                                 for k in range(len(head)) if k not in marks)] or r
        if len(r) != 1:
            return None
        opt_rows[o] = r[0]
    cond = {}
    for k, key in keys.items():
        for mm in re.finditer(r"(?<![\w])" + re.escape(key) + r"(?![\w])", qf):
            before = qf[max(0, mm.start() - 30):mm.start()]
            neg = re.search(r"\bkhong\b", before) is not None
            if cond.get(k, neg) != neg:
                return None   # cùng cột vừa khẳng định vừa phủ định -> không chắc
            cond[k] = neg
    if not cond:
        return None
    if any(_unk(fold(body[i][k])) for i in opt_rows.values() for k in cond):
        return None
    ok = [o for o, i in opt_rows.items()
          if all((fold(body[i][k]) in MARK_NO) if neg else (fold(body[i][k]) in MARK_YES) for k, neg in cond.items())]
    if (multi and ok) or (not multi and len(ok) == 1):
        why = "; ".join(f"{'KHÔNG ' if neg else ''}có X ở '{head[k]}'" for k, neg in cond.items())
        return ok, f"Bảng {m.group(1)}, điều kiện: {why} -> " + ", ".join(body[opt_rows[o]][1] if len(head) > 1 else o for o in ok)
    return None
