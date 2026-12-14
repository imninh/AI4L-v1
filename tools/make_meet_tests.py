"""Giả lập ảnh CHỤP MÀN HÌNH GOOGLE MEET lúc thi: slide đề nằm giữa khung tối, xung quanh là ô camera,
nén JPEG, kích thước màn hình laptop. Dùng để đo đường ảnh (OCR + trả lời) sát điều kiện thật.

  python tools/make_meet_tests.py   -> data/test_meet/*.jpg + gold.json
Nguồn đề: 20 câu chữ từ dev_book.json (đủ dạng) + 8 câu sơ đồ trong data/test_diagrams.
"""
import json
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "test_meet"
OUT.mkdir(parents=True, exist_ok=True)
F, FB = "C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/timesbd.ttf"
TYPE_LABEL = {"multi": "(Chọn nhiều đáp án)", "tf": "(Đúng/Sai)", "single": "", "calc": ""}


def wrap(d, text, f, maxw):
    lines = []
    for para in text.split("\n"):
        line = ""
        for w in para.split(" "):
            t = (line + " " + w).strip()
            if d.textlength(t, font=f) > maxw and line:
                lines.append(line); line = w
            else:
                line = t
        lines.append(line)
    return lines


def slide_text(q, n):
    """Slide 16:9 kiểu PowerPoint của BTC: tiêu đề câu, đề, 4 phương án chữ thường a) b)..."""
    S = Image.new("RGB", (1600, 900), (250, 250, 252))
    d = ImageDraw.Draw(S)
    d.rectangle((0, 0, 1600, 90), fill=(24, 58, 140))
    d.text((50, 22), f"CÂU HỎI {n}", fill="white", font=ImageFont.truetype(FB, 42))
    f = ImageFont.truetype(F, 40)
    y = 130
    stem = (TYPE_LABEL.get(q["type"], "") + " " + q["question"]).strip()
    for ln in wrap(d, stem, ImageFont.truetype(FB, 40), 1480):
        d.text((60, y), ln, fill=(20, 20, 20), font=ImageFont.truetype(FB, 40)); y += 54
    y += 20
    letters = "abcdef"
    for i, (k, v) in enumerate(q["options"].items()):
        for j, ln in enumerate(wrap(d, f"{letters[i]}) {v}", f, 1440)):
            d.text((90 if j == 0 else 125, y), ln, fill=(20, 20, 20), font=f); y += 50
        y += 8
    if y > 880:  # đề dài -> co slide lại cho vừa như người làm slide sẽ làm
        S = S.crop((0, 0, 1600, y + 20))
    return S


def meet_frame(slide, seed, screen=(1366, 768)):
    """Đặt slide vào khung Meet: nền tối, slide chiếm phần lớn, dải ô camera bên phải, thanh điều khiển dưới."""
    rnd = random.Random(seed)
    W, H = 1920, 1080
    fr = Image.new("RGB", (W, H), (32, 33, 36))
    d = ImageDraw.Draw(fr)
    area = (20, 20, 1560, 960)
    s = slide.copy()
    s.thumbnail((area[2] - area[0], area[3] - area[1]))
    fr.paste(s, (area[0] + (area[2] - area[0] - s.width) // 2, area[1] + (area[3] - area[1] - s.height) // 2))
    for i in range(4):  # ô camera
        y = 30 + i * 230
        d.rounded_rectangle((1590, y, 1900, y + 210), 12, fill=(60 + rnd.randint(0, 40), 64, 70))
        d.ellipse((1705, y + 55, 1785, y + 135), fill=(120, 130, 150))
        d.text((1600, y + 180), f"Thành viên {i + 1}", fill="white", font=ImageFont.truetype(F, 20))
    d.rectangle((0, 990, W, H), fill=(32, 33, 36))
    for i in range(6):
        d.ellipse((760 + i * 70, 1005, 810 + i * 70, 1055), fill=(60, 64, 67))
    d.text((30, 1015), "10:24 | Vòng bảng - Trận 3", fill=(220, 220, 220), font=ImageFont.truetype(F, 24))
    return fr.resize(screen, Image.LANCZOS)  # chụp trên màn hình laptop 1366x768


def main():
    gold = {}
    book = json.loads((ROOT / "data" / "dev_book.json").read_text(encoding="utf8"))
    rnd = random.Random(7)
    pick = []
    for t, n in (("single", 6), ("tf", 5), ("multi", 5), ("calc", 4)):
        pool = [q for q in book if q["type"] == t]
        pick += rnd.sample(pool, min(n, len(pool)))
    for i, q in enumerate(pick):
        name = f"m_{q['id']}"
        meet_frame(slide_text(q, i + 1), i).save(OUT / f"{name}.jpg", quality=72)
        ans = q["answer"] if isinstance(q["answer"], list) else [q["answer"]]
        gold[name] = {"answer": sorted(ans), "type": q["type"], "kind": "text"}
    dg = json.loads((ROOT / "data" / "test_diagrams" / "gold.json").read_text(encoding="utf8"))
    for i, (k, v) in enumerate(dg.items()):
        img = Image.open(ROOT / "data" / "test_diagrams" / f"{k}.png").convert("RGB")
        slide = Image.new("RGB", (max(1600, img.width + 100), max(900, img.height + 60)), "white")
        slide.paste(img, ((slide.width - img.width) // 2, 30))
        meet_frame(slide, 100 + i).save(OUT / f"m_{k}.jpg", quality=72)
        ans = v["answer"] if isinstance(v, dict) else v
        gold[f"m_{k}"] = {"answer": sorted(ans if isinstance(ans, list) else [ans]), "type": "single", "kind": "diagram"}
    (OUT / "gold.json").write_text(json.dumps(gold, ensure_ascii=False, indent=1), encoding="utf8")
    print(len(gold), "ảnh ->", OUT)


if __name__ == "__main__":
    main()
