"""Bộ ảnh thử THỨ HAI cho câu có hình cần đọc chi tiết (dạng sóng, lưới parity) — số liệu/quy ước khác bộ 1,
để kiểm tra cách sửa không chỉ khớp với 3 câu cũ. Ảnh đặt trong khung chụp màn hình Meet.
  python tools/make_diagram_tests2.py -> data/test_diagrams2/*.jpg + gold.json
"""
import json, random, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_meet_tests import meet_frame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "test_diagrams2"
OUT.mkdir(parents=True, exist_ok=True)
F = "C:/Windows/Fonts/arial.ttf"
font, small, bold = ImageFont.truetype(F, 24), ImageFont.truetype(F, 19), ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 22)
W = 1400
gold = {}
rnd = random.Random(2026)


def wrap(d, text, x, y, f, maxw):
    line = ""
    for w in text.split(" "):
        t = (line + " " + w).strip()
        if d.textlength(t, font=f) > maxw:
            d.text((x, y), line, fill="black", font=f); y += f.size + 8; line = w
        else:
            line = t
    d.text((x, y), line, fill="black", font=f)
    return y + f.size + 8


def make(name, question, options, draw_fig, fig_h, answer):
    img = Image.new("RGB", (W, 1200), "white")
    d = ImageDraw.Draw(img)
    y = wrap(d, question, 30, 25, font, W - 60) + 10
    draw_fig(d, 30, y)
    y += fig_h + 10
    for k, v in options.items():
        y = wrap(d, f"{k}. {v}", 30, y, font, W - 60)
    slide = img.crop((0, 0, W, y + 25))
    meet_frame(slide, hash(name) % 1000).save(OUT / f"{name}.jpg", quality=72)
    gold[name] = [answer]


def opts_for(true, n, alts):
    """4 phương án: đúng + nhiễu điển hình (đảo bit, lệch 1 nhịp, đảo quy ước)."""
    cand = [true] + [a for a in alts if a != true]
    cand = list(dict.fromkeys(cand))[:4]
    while len(cand) < 4:
        x = list(true); i = rnd.randrange(n); x[i] = "1" if x[i] == "0" else "0"; x = "".join(x)
        if x not in cand:
            cand.append(x)
    rnd.shuffle(cand)
    letters = "ABCD"
    return {letters[i]: c for i, c in enumerate(cand)}, letters[cand.index(true)]


def wave(d, x, y, halves, w, label, nb):
    """Vẽ dạng sóng theo danh sách (mức nửa đầu, nửa sau) cho từng nhịp; mức: 1 cao, 0 thấp, 0.5 giữa."""
    d.text((x + 120, y), label, fill="black", font=small)
    x0, top, bot = x + 80, y + 60, y + 170
    Y = lambda v: bot - (bot - top) * v
    cur = None
    for i, (a, b) in enumerate(halves):
        for k, v in enumerate((a, b)):
            xs = x0 + i * w + k * w / 2
            if cur is not None and cur != v:
                d.line((xs, Y(cur), xs, Y(v)), fill="black", width=3)
            d.line((xs, Y(v), xs + w / 2, Y(v)), fill="black", width=3)
            cur = v
        d.line((x0 + i * w, y + 45, x0 + i * w, y + 200), fill=(170, 170, 170), width=1)
    d.line((x0 + nb * w, y + 45, x0 + nb * w, y + 200), fill=(170, 170, 170), width=1)
    for i in range(nb):
        d.text((x0 + i * w + w / 2 - 6, y + 205), str(i + 1), fill=(90, 90, 90), font=small)


def flip(s):
    return "".join("1" if c == "0" else "0" for c in s)


# h1: NRZ 10 bit (cao = 1)
b = "".join(rnd.choice("01") for _ in range(10))
o, a = opts_for(b, 10, [flip(b), b[1:] + b[0], b[::-1]])
make("h1_nrz10", "Câu 1. (Chọn 1 đáp án) Hình 1 là tín hiệu mã NRZ (mức cao = 1, mức thấp = 0) trong 10 nhịp bit. Dãy bit được truyền là:",
     o, lambda d, x, y: wave(d, x, y, [(int(c), int(c)) for c in b], 110, "Hình 1: Tín hiệu NRZ, 10 nhịp bit", 10), 235, a)

# h2: Manchester quy ước NGƯỢC: bit 1 = sườn LÊN giữa nhịp
b2 = "".join(rnd.choice("01") for _ in range(8))
halves = [((0, 1) if c == "1" else (1, 0)) for c in b2]
o, a = opts_for(b2, 8, [flip(b2), b2[::-1]])
make("h2_manch_up", "Câu 2. (Chọn 1 đáp án) Hình 2 biểu diễn 8 bit được mã hoá Manchester theo quy ước: bit 1 là sườn lên ở giữa nhịp, bit 0 là sườn xuống ở giữa nhịp. Dãy bit là:",
     o, lambda d, x, y: wave(d, x, y, halves, 130, "Hình 2: Tín hiệu Manchester, 8 nhịp bit", 8), 235, a)

# h3: Manchester 9 bit, quy ước bit 1 = sườn xuống (ghi trong đề)
b3 = "".join(rnd.choice("01") for _ in range(9))
halves3 = [((1, 0) if c == "1" else (0, 1)) for c in b3]
o, a = opts_for(b3, 9, [flip(b3), b3[1:] + "0"])
make("h3_manch9", "Câu 3. (Chọn 1 đáp án) Tín hiệu Manchester trên Hình 3 mã hoá 9 bit, trong đó bit 1 ứng với sườn xuống giữa nhịp và bit 0 ứng với sườn lên giữa nhịp. Dãy bit được truyền là:",
     o, lambda d, x, y: wave(d, x, y, halves3, 120, "Hình 3: Mã Manchester", 9), 235, a)

# h4: AMI 8 bit: 0 = mức giữa, 1 = xung luân phiên +/-
b4 = "".join(rnd.choice("01") for _ in range(8))
lv, sign = [], 1
for c in b4:
    if c == "1":
        lv.append((1 if sign > 0 else 0, 1 if sign > 0 else 0)); sign = -sign
    else:
        lv.append((0.5, 0.5))
o, a = opts_for(b4, 8, [flip(b4), b4[::-1]])
make("h4_ami", "Câu 4. (Chọn 1 đáp án) Hình 4 là tín hiệu mã AMI (bit 0: mức 0 ở giữa; bit 1: xung luân phiên dương/âm) của 8 bit. Dãy bit là:",
     o, lambda d, x, y: wave(d, x, y, lv, 120, "Hình 4: Tín hiệu AMI (3 mức: +, 0, -)", 8), 235, a)


def parity_case(name, n_rows, n_cols, even, num):
    data = ["".join(rnd.choice("01") for _ in range(n_cols)) for _ in range(n_rows)]
    p = lambda s: str((s.count("1") + (0 if even else 1)) % 2)
    rows = [r + p(r) for r in data]
    colp = "".join(p("".join(r[j] for r in rows)) for j in range(n_cols + 1))
    recv = [list(r) for r in rows] + [list(colp)]
    er, ec = rnd.randrange(n_rows), rnd.randrange(n_cols)
    recv[er][ec] = "0" if recv[er][ec] == "1" else "1"
    true = f"Hàng {er + 1}, cột {ec + 1}"
    alts = {true, f"Hàng {ec + 1}, cột {er + 1}", f"Hàng {er + 1}, cột {min(ec + 2, n_cols)}", f"Hàng {min(er + 2, n_rows)}, cột {ec + 1}",
            f"Hàng {max(er, 1)}, cột {max(ec, 1)}"}
    cand = [true] + [x for x in sorted(alts) if x != true][:3]
    rnd.shuffle(cand)
    o = {"ABCD"[i]: c for i, c in enumerate(cand)}

    def fig(d, x, y):
        d.text((x + 150, y), f"Hình {num}: Khối nhận được, parity {'chẵn' if even else 'lẻ'} 2 chiều "
                             f"(cột {n_cols + 1} và hàng {n_rows + 1} là bit parity)", fill="black", font=small)
        for i, r in enumerate(recv):
            for j, bit in enumerate(r):
                fill = (235, 235, 235) if (i == n_rows or j == n_cols) else "white"
                d.rectangle((x + 330 + j * 56, y + 40 + i * 46, x + 386 + j * 56, y + 86 + i * 46), outline="black", width=2, fill=fill)
                d.text((x + 351 + j * 56, y + 50 + i * 46), bit, fill="black", font=bold)
    make(name, f"Câu {num}. (Chọn 1 đáp án) Bên nhận nhận được khối dữ liệu như Hình {num}, biết có đúng một bit dữ liệu bị lỗi. Bit lỗi nằm ở:",
         o, fig, 50 + 46 * (n_rows + 1), "ABCD"[cand.index(true)])


parity_case("h5_par_even45", 4, 5, True, 5)
parity_case("h6_par_odd34", 3, 4, False, 6)
parity_case("h7_par_even55", 5, 5, True, 7)

# h8: NRZ 12 bit, quy ước NGƯỢC (mức thấp = 1)
b8 = "".join(rnd.choice("01") for _ in range(12))
o, a = opts_for(b8, 12, [flip(b8), b8[::-1]])
make("h8_nrz_inv", "Câu 8. (Chọn 1 đáp án) Hình 8 là tín hiệu NRZ 12 nhịp bit với quy ước mức THẤP biểu diễn bit 1, mức CAO biểu diễn bit 0. Dãy bit là:",
     o, lambda d, x, y: wave(d, x, y, [(1 - int(c), 1 - int(c)) for c in b8], 100, "Hình 8: Tín hiệu NRZ, 12 nhịp", 12), 235, a)

(OUT / "gold.json").write_text(json.dumps(gold, ensure_ascii=False, indent=1), encoding="utf8")
print(len(gold), "ảnh ->", OUT, gold)
