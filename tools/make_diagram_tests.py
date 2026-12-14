"""Tạo bộ ảnh thử: câu hỏi tính toán có SƠ ĐỒ (số liệu nằm trong hình). Đáp án tính sẵn.
  python tools/make_diagram_tests.py  -> data/test_diagrams/*.png + gold.json"""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "data" / "test_diagrams"
OUT.mkdir(parents=True, exist_ok=True)
F = "C:/Windows/Fonts/arial.ttf"
FB = "C:/Windows/Fonts/arialbd.ttf"
font, small, bold = ImageFont.truetype(F, 22), ImageFont.truetype(F, 18), ImageFont.truetype(FB, 20)
W = 1000


def wrap(d, text, x, y, f, maxw):
    for para in text.split("\n"):
        line = ""
        for w in para.split(" "):
            t = (line + " " + w).strip()
            if d.textlength(t, font=f) > maxw:
                d.text((x, y), line, fill="black", font=f); y += f.size + 8; line = w
            else:
                line = t
        d.text((x, y), line, fill="black", font=f); y += f.size + 8
    return y


def make(name, question, options, draw_fig, fig_h=260):
    img = Image.new("RGB", (W, 1400), "white")
    d = ImageDraw.Draw(img)
    y = wrap(d, question, 30, 25, font, W - 60) + 10
    draw_fig(d, 30, y)
    y += fig_h + 10
    for k, v in options.items():
        y = wrap(d, f"{k}. {v}", 30, y, font, W - 60)
    img.crop((0, 0, W, y + 25)).save(OUT / f"{name}.png")


def box(d, x, y, w, h, text, f=small):
    d.rounded_rectangle((x, y, x + w, y + h), 10, outline="black", width=2)
    tw = d.textlength(text, font=f)
    d.text((x + (w - tw) / 2, y + h / 2 - f.size / 2 - 2), text, fill="black", font=f)


def arrow(d, x1, y1, x2, y2):
    d.line((x1, y1, x2, y2), fill="black", width=2)
    import math
    a = math.atan2(y2 - y1, x2 - x1)
    for s in (-0.4, 0.4):
        d.line((x2, y2, x2 - 12 * math.cos(a + s), y2 - 12 * math.sin(a + s)), fill="black", width=2)


gold = {}

# 1. bus: khoảng cách xa nhất -> tỷ số lan truyền / chu kỳ bit
def f1(d, x, y):
    d.line((x + 40, y + 120, x + 900, y + 120), fill="black", width=4)
    for i, (px, lab) in enumerate([(80, "Trạm 1"), (380, "Trạm 2"), (880, "Trạm 3")]):
        d.line((x + px, y + 120, x + px, y + 170), fill="black", width=2); box(d, x + px - 50, y + 170, 100, 40, lab)
    d.text((x + 180, y + 85), "300 m", fill="black", font=bold); d.text((x + 580, y + 85), "500 m", fill="black", font=bold)
    d.text((x + 300, y + 20), "Hình 1: Cấu trúc bus, cáp đôi dây xoắn", fill="black", font=small)
make("g1_bus_ratio", "Câu 1. (Chọn 1 đáp án) Cho mạng như Hình 1, tốc độ truyền 500 kbit/s, vận tốc lan truyền tín hiệu trên dây dẫn 2·10^8 m/s. Tỷ số giữa thời gian lan truyền tín hiệu giữa hai trạm xa nhau nhất và chu kỳ bit là:",
     {"A": "2", "B": "1,5", "C": "4", "D": "0,8"}, f1)
gold["g1_bus_ratio"] = ["A"]   # 800 m / 2e8 = 4 µs ; TB = 2 µs

# 2. NRZ waveform -> dãy bit
bits2 = "10110010"
def f2(d, x, y):
    d.text((x + 250, y), "Hình 2: Tín hiệu NRZ (mức cao = 1, mức thấp = 0)", fill="black", font=small)
    x0, hi, lo, w = x + 80, y + 60, y + 160, 100
    prev = None
    for i, b in enumerate(bits2):
        yy = hi if b == "1" else lo
        if prev is not None and prev != yy:
            d.line((x0 + i * w, prev, x0 + i * w, yy), fill="black", width=3)
        d.line((x0 + i * w, yy, x0 + (i + 1) * w, yy), fill="black", width=3)
        prev = yy
        d.line((x0 + i * w, y + 45, x0 + i * w, y + 200), fill=(170, 170, 170), width=1)
    d.line((x0 + 8 * w, y + 45, x0 + 8 * w, y + 200), fill=(170, 170, 170), width=1)
    d.text((x0 - 60, y + 210), "nhịp: 1    2    3    4    5    6    7    8", fill="black", font=small)
make("g2_nrz", "Câu 2. (Chọn 1 đáp án) Hình 2 biểu diễn một tín hiệu mã hóa NRZ trong 8 nhịp bit. Dãy bit được truyền là:",
     {"A": "01001101", "B": "10110010", "C": "10110100", "D": "11010010"}, f2)
gold["g2_nrz"] = ["B"]

# 3. Manchester (quy ước ghi trong đề) -> dãy bit
bits3 = "1100101"
def f3(d, x, y):
    d.text((x + 120, y), "Hình 3: Mã Manchester (bit 1: sườn xuống giữa nhịp; bit 0: sườn lên giữa nhịp)", fill="black", font=small)
    x0, hi, lo, w = x + 80, y + 60, y + 160, 110
    cur = None
    for i, b in enumerate(bits3):
        first, second = (hi, lo) if b == "1" else (lo, hi)
        if cur is not None and cur != first:
            d.line((x0 + i * w, cur, x0 + i * w, first), fill="black", width=3)
        d.line((x0 + i * w, first, x0 + i * w + w / 2, first), fill="black", width=3)
        d.line((x0 + i * w + w / 2, first, x0 + i * w + w / 2, second), fill="black", width=3)
        d.line((x0 + i * w + w / 2, second, x0 + (i + 1) * w, second), fill="black", width=3)
        cur = second
        d.line((x0 + i * w, y + 45, x0 + i * w, y + 200), fill=(170, 170, 170), width=1)
    d.line((x0 + 7 * w, y + 45, x0 + 7 * w, y + 200), fill=(170, 170, 170), width=1)
make("g3_manchester", "Câu 3. (Chọn 1 đáp án) Hình 3 là tín hiệu mã Manchester của 7 bit. Dãy bit được truyền là:",
     {"A": "0011010", "B": "1101001", "C": "1100101", "D": "1010101"}, f3)
gold["g3_manchester"] = ["C"]

# 4. Token ring: chu kỳ token tối đa
def f4(d, x, y):
    import math
    cx, cy, r = x + 470, y + 130, 105
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline="black", width=3)
    for i in range(5):
        a = -math.pi / 2 + i * 2 * math.pi / 5
        px, py = cx + r * math.cos(a), cy + r * math.sin(a)
        box(d, px - 45, py - 18, 90, 36, f"Trạm {i+1}")
    d.text((x + 640, y + 40), "Mỗi trạm giữ token tối đa: 2 ms", fill="black", font=small)
    d.text((x + 640, y + 70), "Chuyển token giữa 2 trạm", fill="black", font=small)
    d.text((x + 640, y + 95), "kề nhau: 0,1 ms", fill="black", font=small)
    d.text((x + 20, y + 230), "Hình 4: Mạng Token Ring 5 trạm", fill="black", font=small)
make("g4_token", "Câu 4. (Chọn 1 đáp án) Với mạng Token Ring như Hình 4, thời gian tối đa để token đi hết một vòng (mọi trạm đều dùng hết thời gian giữ token) là:",
     {"A": "10 ms", "B": "10,1 ms", "C": "10,5 ms", "D": "12 ms"}, f4)
gold["g4_token"] = ["C"]   # 5*2 + 5*0.1

# 5. Star/hub: đường truyền dài nhất giữa 2 trạm
def f5(d, x, y):
    cx, cy = x + 470, y + 125
    box(d, cx - 45, cy - 22, 90, 44, "Hub", bold)
    pts = [(cx - 330, cy - 80, "40 m"), (cx + 330, cy - 80, "60 m"), (cx - 330, cy + 80, "80 m"), (cx + 330, cy + 80, "100 m")]
    for i, (px, py, lab) in enumerate(pts):
        d.line((cx, cy, px, py), fill="black", width=3)
        box(d, px - 50, py - 18, 100, 36, f"Trạm {'ABCD'[i]}")
        d.text(((cx + px) / 2 - 20, (cy + py) / 2 - 28), lab, fill="black", font=bold)
    d.text((x + 330, y + 230), "Hình 5: Cấu trúc hình sao", fill="black", font=small)
make("g5_star", "Câu 5. (Chọn 1 đáp án) Trong mạng hình sao ở Hình 5, chiều dài đường truyền tín hiệu lớn nhất giữa hai trạm bất kỳ là:",
     {"A": "100 m", "B": "160 m", "C": "200 m", "D": "180 m"}, f5)
gold["g5_star"] = ["D"]   # 100 + 80

# 6. Khung ký tự UART trong hình -> thời gian truyền
def f6(d, x, y):
    parts = [("Start", 1), ("Dữ liệu", 8), ("Parity", 1), ("Stop", 1)]
    xx = x + 60
    for name, n in parts:
        w = 60 * n if n > 1 else 110
        box(d, xx, y + 70, w, 60, f"{name} ({n} bit)")
        xx += w
    d.text((x + 260, y + 20), "Hình 6: Cấu trúc một ký tự truyền không đồng bộ", fill="black", font=small)
make("g6_uart_time", "Câu 6. (Chọn 1 đáp án) Mỗi ký tự có cấu trúc như Hình 6. Ở tốc độ 9600 bit/s, thời gian tối thiểu để truyền 960 ký tự là:",
     {"A": "0,8 s", "B": "1,0 s", "C": "1,1 s", "D": "1,2 s"}, f6, fig_h=150)
gold["g6_uart_time"] = ["C"]   # 960*11/9600

# 7. Chủ/tớ: chu kỳ bus tối thiểu
def f7(d, x, y):
    box(d, x + 400, y + 10, 140, 44, "Trạm chủ", bold)
    times = ["2 ms", "3 ms", "4 ms", "5 ms"]
    for i in range(4):
        px = x + 90 + i * 240
        box(d, px, y + 180, 130, 40, f"Trạm tớ {i+1}")
        arrow(d, x + 470, y + 54, px + 65, y + 178)
        d.text(((x + 470 + px + 65) / 2 + 8, y + 105), times[i], fill="black", font=bold)
    d.text((x + 120, y + 230), "Hình 7: Thời gian hỏi + đáp ứng của từng trạm tớ", fill="black", font=small)
make("g7_master_slave", "Câu 7. (Chọn 1 đáp án) Theo phương pháp chủ/tớ, trạm chủ hỏi tuần tự các trạm tớ như Hình 7. Chu kỳ bus tối thiểu là:",
     {"A": "5 ms", "B": "14 ms", "C": "3,5 ms", "D": "20 ms"}, f7, fig_h=270)
gold["g7_master_slave"] = ["B"]

# 8. Parity 2 chiều: tìm bit lỗi
grid = ["1011", "0110", "1100"]          # dữ liệu gốc (chẵn)
def par(s): return str(s.count("1") % 2)
rows = [r + par(r) for r in grid]
colp = "".join(par("".join(r[j] for r in rows)) for j in range(5))
recv = [list(r) for r in rows] + [list(colp)]
recv[1][2] = "0" if recv[1][2] == "1" else "1"   # lỗi ở hàng 2, cột 3
def f8(d, x, y):
    d.text((x + 200, y), "Hình 8: Khối dữ liệu nhận được, parity chẵn 2 chiều (cột 5 và hàng 4 là bit parity)", fill="black", font=small)
    for i, r in enumerate(recv):
        for j, b in enumerate(r):
            fill = (235, 235, 235) if (i == 3 or j == 4) else "white"
            d.rectangle((x + 330 + j * 60, y + 40 + i * 50, x + 390 + j * 60, y + 90 + i * 50), outline="black", width=2, fill=fill)
            d.text((x + 352 + j * 60, y + 52 + i * 50), b, fill="black", font=bold)
make("g8_parity2d", "Câu 8. (Chọn 1 đáp án) Bên nhận nhận được khối dữ liệu như Hình 8 và biết có đúng một bit bị lỗi. Bit lỗi nằm ở:",
     {"A": "Hàng 1, cột 2", "B": "Hàng 3, cột 1", "C": "Hàng 2, cột 4", "D": "Hàng 2, cột 3"}, f8, fig_h=250)
gold["g8_parity2d"] = ["D"]

(OUT / "gold.json").write_text(json.dumps(gold, ensure_ascii=False, indent=1), encoding="utf8")
print("đã tạo", len(gold), "ảnh ->", OUT)
