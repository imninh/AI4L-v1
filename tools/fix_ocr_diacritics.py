"""Sửa lỗi OCR đọc nhầm DẤU (chủ/tó -> chủ/tớ, dài tần -> dải tần) bằng Sigma làm thước đo chính tả.
Quy tắc: cặp âm tiết liền nhau (bigram) trong sách KHÔNG có trong Sigma, nhưng một biến thể CHỈ KHÁC DẤU
xuất hiện >= MIN lần trong Sigma  -> thay bằng biến thể đó. Chỉ sửa 1 âm tiết của cặp; giữ nguyên chữ hoa/thường.
  python tools/fix_ocr_diacritics.py            # xem danh sách sửa (không ghi)
  python tools/fix_ocr_diacritics.py --apply    # ghi data/book_ocr_fixed/*.txt
"""
import collections, re, sys, unicodedata
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MIN = 3
# cụm GỐC hợp lệ trong tiếng Việt mà Sigma tình cờ không có -> không sửa (soát tay từ danh sách sửa)
KEEP = {("cờ", "lỗi"), ("một", "cặp"), ("kiểu", "cặp"), ("dùng", "với"), ("với", "mọi"), ("một", "mục"),
        ("ở", "mục"), ("từ", "kỹ"), ("là", "mối"), ("một", "dài"), ("đồng", "một")}
SYL = re.compile(r"[A-Za-zÀ-ỹĐđ]+")

def base(s):
    s = unicodedata.normalize("NFD", s.lower()).replace("đ", "d")
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")

nfc = lambda s: unicodedata.normalize("NFC", s)
sig_words = [w.lower() for w in SYL.findall(nfc((ROOT / "data" / "sigma_raw.txt").read_text(encoding="utf8")))]
sig_bi = collections.Counter(zip(sig_words, sig_words[1:]))
by_base = collections.defaultdict(collections.Counter)
for (a, b), c in sig_bi.items():
    by_base[(base(a), base(b))][(a, b)] += c

def fix_text(text, log):
    toks = list(SYL.finditer(text))
    repl = {}
    for t1, t2 in zip(toks, toks[1:]):
        if text[t1.end():t2.start()] not in (" ", "/", "-", " - "):
            continue
        a, b = t1.group().lower(), t2.group().lower()
        if sig_bi.get((a, b)) or (a, b) in KEEP or (base(a), base(b)) not in by_base:
            continue
        (va, vb), c = by_base[(base(a), base(b))].most_common(1)[0]
        if c < MIN:
            continue
        for tok, old, new in ((t1, a, va), (t2, b, vb)):
            if old != new and len(new) > 1 and tok.start() not in repl:
                w = tok.group()
                repl[tok.start()] = (tok.end(), new.capitalize() if w[0].isupper() else new)
                log[(old, new, f"{a} {b} -> {va} {vb}")] += 1
    out, last = [], 0
    for s in sorted(repl):
        e, new = repl[s]
        out.append(text[last:s]); out.append(new); last = e
    out.append(text[last:])
    return "".join(out)

if __name__ == "__main__":
    log = collections.Counter()
    src, dst = ROOT / "data" / "book_ocr", ROOT / "data" / "book_ocr_fixed"
    if "--apply" in sys.argv:
        dst.mkdir(exist_ok=True)
    for f in sorted(src.glob("p*.txt")):
        t = fix_text(nfc(f.read_text(encoding="utf8")), log)
        if "--apply" in sys.argv:
            (dst / f.name).write_text(t, encoding="utf8")
    print(f"{sum(log.values())} chỗ sửa, {len(log)} kiểu")
    for (o, n, ctx), c in log.most_common(int(sys.argv[sys.argv.index('--top') + 1]) if '--top' in sys.argv else 80):
        print(f"{c:4}  {o} -> {n}   [{ctx}]")
