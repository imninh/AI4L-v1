"""Hai quy tắc TẤT ĐỊNH cho câu chọn nhiều đáp án — sửa đúng hai kiểu bẫy mà mô hình 4B sai tự tin.
Chỉ ghi đè khi điều kiện khớp rất chặt; còn lại giữ nguyên điểm của mô hình.

1) TƯƠNG LAI: phương án chỉ được nhắc trong tài liệu ở câu nói về tương lai / dự kiến
   ("Trong tương lai OPC sẽ hỗ trợ ... điều khiển mẻ (Batch)") -> phương án SAI.
2) LIỆT KÊ ĐỊNH NGHĨA: đề hỏi "những X nào được gọi là Y"; trong tài liệu có câu chứa đúng cụm Y và kể tên (trong ngoặc)
   >= 2 phương án ("hai kiểu còn lại (variable list và program invocation) được gọi là đối tượng động")
   -> đúng là các phương án được kể trong câu đó, các phương án còn lại SAI.
"""
import re
import unicodedata


def fold(s):
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    return re.sub(r"\s+", " ", "".join(c for c in s if unicodedata.category(c) != "Mn"))


FUTURE = re.compile(r"tuong lai|se ho tro|se duoc|du kien|chua duoc|dang duoc phat trien|se co")


CONTRAST = re.compile(r"\s*(?:ben canh do|ben canh nhung)\b")


PRESENT = re.compile(r"hien tai|hien nay|da duoc|hien dang")   # "trong hiện tại và tương lai" -> KHÔNG chỉ tương lai


def _sentences(ctx):
    return [s for s in re.split(r"(?<=[.!?;])\s+|\n+", ctx) if s.strip()]


def _terms(option):
    """Cụm nhận diện phương án: nội dung trong ngoặc (thường là tên tiếng Anh) + phần trước ngoặc."""
    terms = []
    for m in re.findall(r"\(([^)]{3,60})\)", option):
        terms.append(fold(m).strip())
    head = fold(re.sub(r"\([^)]*\)", "", option)).strip(" .,:")
    if len(head) >= 5:
        terms.append(head)
    return [t for t in terms if len(t) >= 3]


def _mentions(sents_f, term):
    return [s for s in sents_f if re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", s)]


def adjust(q, ctx, probs, thr):
    sents = _sentences(ctx)
    sf = [fold(s) for s in sents]
    notes = []
    probs = dict(probs)
    opt_terms = {k: _terms(v) for k, v in q["options"].items()}

    # 2) liệt kê định nghĩa
    m = re.search(r"được gọi là\s+([^?(,.]{4,60})", q["question"])
    key = None
    if m:
        key = fold(m.group(1)).strip()
        key = re.sub(r"\s+(co the|khi|trong|neu|va)\b.*$", "", key).strip()
    else:
        m = re.search(r"(được cấu thành|hợp thành|cấu thành)", q["question"])
        if m:
            key = "cau thanh" if "cấu thành" in m.group(1) else "hop thanh"
    if key:
        cands = [s for s in sf if key in s]
        if len(cands) == 1:
            s = cands[0]
            named = {k for k, ts in opt_terms.items() if any(_mentions([s], t) for t in ts)}
            if len(named) >= 2 and len(named) < len(q["options"]):
                for k in q["options"]:
                    probs[k] = 1.0 if k in named else 0.0
                notes.append(f"liệt kê '{key}': {sorted(named)}")
                return probs, notes

    # 3) "bên cạnh đó" tách nhóm: phương án CHỈ được nhắc trong câu mở đầu bằng "Bên cạnh đó ...", còn câu ngay trước
    #    chứa cụm then chốt của đề + phương án khác được chọn ("... dựa trên nền Ethernet, ví dụ IE, Ethernet/IP.
    #    Bên cạnh đó phải kể đến PROFIBUS-FMS, ControlNet và Modbus Plus") -> phương án thuộc nhóm KHÁC.
    qw = [w for w in re.findall(r"[a-z0-9/]+", fold(q["question"])) if len(w) >= 2]
    opt_f = " ".join(fold(v) for v in q["options"].values())
    bigrams = {f"{a} {b}" for a, b in zip(qw, qw[1:]) if f"{a} {b}" not in opt_f}
    chosen = {k for k in q["options"] if probs.get(k, 0) >= thr}
    for k, ts in opt_terms.items():
        if k not in chosen:
            continue
        idx = [j for j, s in enumerate(sf) for t in ts if _mentions([s], t)]
        if not idx or not all(CONTRAST.match(sf[j]) for j in idx):
            continue
        good = True
        for j in idx:
            window = " ".join(sf[max(0, j - 3):j])
            others = [o for o in chosen - {k} if any(_mentions([window], t) for t in opt_terms[o])]
            keyhit = [b for b in bigrams if b in window and b not in sf[j]]
            if not others or not keyhit:
                good = False
        if good:
            probs[k] = min(probs[k], 0.05)
            notes.append(f"{k}: chỉ nhắc sau 'bên cạnh đó' (nhóm khác)")

    # 1) tương lai
    for k, ts in opt_terms.items():
        if probs.get(k, 0) < thr:
            continue
        ment = [s for t in ts for s in _mentions(sf, t)]
        if ment and all(FUTURE.search(s) and not PRESENT.search(s) for s in ment):
            probs[k] = min(probs[k], 0.05)
            notes.append(f"{k}: chỉ nhắc ở thì tương lai")
    return probs, notes
