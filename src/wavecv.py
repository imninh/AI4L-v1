"""Đọc DẠNG SÓNG tín hiệu số bằng xử lý ảnh cổ điển (không qua mô hình) rồi SO KHUÔN với từng phương án.

Vì sao: mô hình 4B chép dạng sóng không ổn định (nhịp 'C-C' ở Manchester, lệch nhịp khi nhãn trục lệch...).
Trong khi hình dạng sóng trên slide là nét đậm, liên tục -> tách được chính xác bằng thành phần liên thông.

Cách làm:
  1. Tìm thành phần liên thông TỐI (nét sóng) rộng nhất, không phải đường thẳng.
  2. Mỗi cột ảnh: nếu nét mỏng (đoạn ngang) -> lấy toạ độ y; cột có cạnh dọc thì bỏ.
  3. Chia bề rộng nét sóng thành N nhịp (N = độ dài dãy bit của phương án), lấy mẫu ở 1/4 và 3/4 mỗi nhịp.
  4. Với MỖI phương án, dựng các mức mà nó phải tạo ra (NRZ / NRZ đảo / Manchester 2 quy ước / AMI) và đếm số mẫu lệch.
  5. Chỉ trả lời khi phương án tốt nhất gần như khớp hoàn toàn VÀ cách biệt rõ với phương án nhì; ngược lại trả None.
"""
import re

import numpy as np


def _strokes(mask, minrun):
    """Các đoạn NGANG tối dài >= minrun, gộp các hàng liền kề (nét dày) -> [(y_tb, x0, x1)]."""
    H, W = mask.shape
    raw = []
    for y in range(H):
        d = np.diff(np.concatenate([[0], mask[y].astype(np.int8), [0]]))
        st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        for s0, e0 in zip(st, en):
            if e0 - s0 >= minrun:
                raw.append([y, y, s0, e0])
    # gộp các lượt chạy thuộc cùng một nét dày: y lệch <= 2 và phần x chồng nhau >= 50% đoạn ngắn hơn
    groups = []
    for y, _, s0, e0 in sorted(raw):
        for g in groups:
            if y - g["y1"] <= 2 and min(e0, g["x1"]) - max(s0, g["x0"]) >= 0.5 * min(e0 - s0, g["x1"] - g["x0"]):
                g["y1"] = y; g["ys"].append(y); g["x0"] = min(g["x0"], s0); g["x1"] = max(g["x1"], e0)
                break
        else:
            groups.append({"y1": y, "ys": [y], "x0": s0, "x1": e0})
    out = []
    for g in groups:
        if g["x1"] - g["x0"] >= 0.95 * W or g["y1"] < 4 or min(g["ys"]) > H - 5:
            continue   # viền khung / mép ảnh, không phải nét sóng
        out.append((float(np.mean(g["ys"])), g["x0"], g["x1"], g["y1"] - min(g["ys"]) + 1))
    return out


def find_trace(img, dark_thr=110):
    """Trả về (x0, x1, ys) — ys[x] = toạ độ y của đoạn ngang tại cột x (NaN ở chỗ cạnh dọc) — hoặc None.
    Nét sóng = CHUỖI đoạn ngang nối tiếp nhau theo x (đoạn sau bắt đầu ngay chỗ đoạn trước kết thúc), >= 2 mức y."""
    a = np.asarray(img.convert("L"), dtype=np.int16)
    H, W = a.shape
    st = _strokes(a < dark_thr, max(12, int(W * 0.025)))
    if len(st) < 2:
        return None
    gap = max(4, int(W * 0.012))
    st.sort(key=lambda t: t[1])
    best = None
    for i in range(len(st)):   # chuỗi dài nhất bắt đầu từ đoạn i (quy hoạch động đơn giản)
        chain = [st[i]]
        while True:
            last = chain[-1]
            nxt = [t for t in st if abs(t[1] - last[2]) <= gap and t is not last and abs(t[0] - last[0]) <= 0.5 * H
                   and t[2] > last[2] + gap]
            if not nxt:
                break
            chain.append(min(nxt, key=lambda t: abs(t[1] - last[2])))
        width = chain[-1][2] - chain[0][1]
        if len(chain) >= 2 and (best is None or width > best[0]):
            best = (width, chain)
    if best is None or best[0] < 0.25 * W or len({round(t[0] / 4) for t in best[1]}) < 2:
        return None   # quá hẹp, hoặc chỉ một mức (đường thẳng) -> không phải dạng sóng
    chain = best[1]
    x0, x1 = chain[0][1], chain[-1][2]
    ys = np.full(x1 - x0, np.nan)
    for y, s0, e0, _ in chain:
        ys[s0 - x0 + 2: e0 - x0 - 2] = y
    return x0, x1, ys


def sample_halves(trace, n):
    """Mẫu y ở 1/4 và 3/4 mỗi nhịp (trung vị trong cửa sổ nhỏ)."""
    x0, x1, ys = trace
    w = (x1 - x0) / n
    out = []
    for i in range(n):
        pair = []
        for f in (0.25, 0.75):
            c = int(i * w + f * w)
            r = max(1, int(w * 0.08))
            win = ys[max(0, c - r): c + r + 1]
            win = win[~np.isnan(win)]
            pair.append(float(np.median(win)) if len(win) else np.nan)
        out.append(pair)
    return out


def _classify(samples, three=False):
    v = np.array([s for p in samples for s in p], float)
    ok = ~np.isnan(v)
    if ok.sum() < len(v) * 0.8:
        return None
    lo, hi = np.nanmin(v), np.nanmax(v)   # y nhỏ = mức cao
    if hi - lo < 4:
        return None
    if three:
        t1, t2 = lo + (hi - lo) / 3, lo + 2 * (hi - lo) / 3
        lab = lambda y: "?" if np.isnan(y) else ("C" if y < t1 else ("T" if y > t2 else "Z"))
    else:
        mid = (lo + hi) / 2
        lab = lambda y: "?" if np.isnan(y) else ("C" if y < mid else "T")
    return [(lab(a), lab(b)) for a, b in samples]


def _expected(bits, enc):
    if enc == "nrz":
        return [("C", "C") if b == "1" else ("T", "T") for b in bits]
    if enc == "nrz_inv":
        return [("T", "T") if b == "1" else ("C", "C") for b in bits]
    if enc == "man_fall":   # 1 = sườn xuống giữa nhịp
        return [("C", "T") if b == "1" else ("T", "C") for b in bits]
    if enc == "man_rise":
        return [("T", "C") if b == "1" else ("C", "T") for b in bits]
    raise ValueError(enc)


def _mismatch(meas, exp, ami=False):
    n = 0
    for (a, b), (c, d) in zip(meas, exp):
        if ami:   # AMI: chỉ phân biệt mức 0 (Z) và có xung (C/T), cả hai nửa nhịp
            n += ((a == "Z") != (c == "Z")) + ((b == "Z") != (d == "Z"))
        else:
            n += (a != c) + (b != d)
    return n


def solve_waveform(img, question, options):
    """Chữ cái đáp án + chi tiết, hoặc None nếu không chắc."""
    low = question.lower()
    opts = {k: re.sub(r"\s", "", v) for k, v in options.items()}
    if not all(re.fullmatch(r"[01]{3,}", v) for v in opts.values()):
        return None
    n = {len(v) for v in opts.values()}
    if len(n) != 1:
        return None
    n = n.pop()
    if "manchester" in low:
        from direct import _manchester_convention
        conv = _manchester_convention(low.replace("suôn", "sườn").replace("sươn", "sườn"))
        encs = ["man_rise"] if conv == "rising" else ["man_fall"] if conv == "falling" else ["man_fall", "man_rise"]
        ami = False
    elif re.search(r"\bami\b|lưỡng cực|bipolar", low):
        encs, ami = ["ami"], True
    elif re.search(r"\bnrz\b", low):
        inv = re.search(r"mức (?:cao|dương)\s*(?:=|là|ứng với|biểu diễn)\s*(?:bit\s*)?0|mức thấp\s*(?:=|là|ứng với|biểu diễn)\s*(?:bit\s*)?1|đảo|nrz-?i\b|inverted", low)
        encs, ami = (["nrz_inv"] if inv else ["nrz"]), False
    else:
        return None
    meas = None
    for scale in (1, 2):   # ảnh nhỏ / mờ (Meet nén) -> thử phóng to x2
        im = img if scale == 1 else img.resize((img.width * 2, img.height * 2))
        tr = find_trace(im)
        if tr is not None:
            meas = _classify(sample_halves(tr, n), three=ami)
            if meas is not None:
                break
    if meas is None:
        return None
    best = None
    for enc in encs:
        scores = {}
        for k, bits in opts.items():
            exp = [("Z", "Z") if b == "0" else ("C", "C") for b in bits] if ami else _expected(bits, enc)
            scores[k] = _mismatch(meas, exp, ami=ami)
        ranked = sorted(scores.items(), key=lambda kv: kv[1])
        (k1, s1), (k2, s2) = ranked[0], ranked[1]
        total = 2 * n
        # khớp HOÀN TOÀN và phương án nhì lệch ít nhất 2 mẫu (= 1 bit), hoặc gần khớp và cách biệt >= 4 mẫu
        if (s1 == 0 and s2 >= 2) or (s1 <= max(1, round(total * 0.06)) and s2 - s1 >= 4):
            if best is None or s1 < best[1]:
                best = (k1, s1, enc, scores)
    if best is None:
        return None
    k1, s1, enc, scores = best
    lv = " ".join(a + b for a, b in meas)
    return k1, f"đọc dạng sóng bằng xử lý ảnh ({enc}, {n} nhịp, lệch {s1}): {lv} | điểm lệch: {scores}"
