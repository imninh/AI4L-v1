"""Dựng kho tri thức từ SÁCH BTC (Data-AI4I-Hackathon.pdf) đã OCR ở data/book_ocr/pNNN.txt,
rồi gộp với Sigma (data/chunks_sigma.jsonl) thành data/chunks.jsonl.

  python src/build_book_corpus.py            # sách BTC + Sigma (mặc định)
  python src/build_book_corpus.py --book-only

Sách BTC là NGUỒN CHÍNH của đề thi -> các chunk sách đứng trước, gắn source="book".
Sigma (bản bài giảng có lớp chữ sạch) giữ làm nguồn phụ: bù cho lỗi OCR lặt vặt ("cơ cấu" -> "có câu").
"""
import os
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OCR_DIR = ROOT / "data" / os.environ.get("BOOK_OCR_DIR", "book_ocr_fixed")  # bản đã sửa lỗi dấu (tools/fix_ocr_diacritics.py)
SIGMA = ROOT / "data" / "chunks_sigma.jsonl"
OUT = ROOT / "data" / "chunks.jsonl"

HEADING = re.compile(r"^(#+\s*)?(Chương\s*\d+\s*[:.].*|\d\.\d+(\.\d+)*\.?\s+\S.*|\d+\.\s+[A-ZĐ].{3,80})$")
NOISE = re.compile(r"^(\d{1,3}|Trang \d+|Chương \d+:.*\d{1,3})$")


def page_paragraphs(i, text):
    """Một trang OCR -> danh sách (page, kind, text). kind: heading | table | para."""
    out, table = [], []
    for raw in text.splitlines():
        line = raw.strip().replace("**", "")
        if not line or NOISE.match(line):
            if table:
                out.append((i, "table", "\n".join(table))); table = []
            continue
        if line.startswith("|"):
            table.append(line)
            continue
        if table:
            out.append((i, "table", "\n".join(table))); table = []
        if HEADING.match(line) and len(line) < 100 and not line.endswith((".", ";", ",")) or line.startswith("#"):
            out.append((i, "heading", line.lstrip("# ").strip()))
        else:
            out.append((i, "para", line))
    if table:
        out.append((i, "table", "\n".join(table)))
    return out


def merge_broken(paras):
    """Đoạn văn bị cắt ngang giữa hai trang (không kết thúc bằng dấu câu) -> nối với đoạn đầu trang sau."""
    out = []
    for p in paras:
        if (out and p[1] == "para" and out[-1][1] == "para" and p[0] == out[-1][0] + 1
                and not re.search(r"[.:;?!)]$", out[-1][2]) and p[2][:1].islower()):
            out[-1] = (out[-1][0], "para", out[-1][2] + " " + p[2])
        else:
            out.append(p)
    return out


def build_book():
    files = sorted(OCR_DIR.glob("p*.txt"))
    # bỏ bìa + lời nói đầu + MỤC LỤC: bắt đầu từ trang đầu tiên mở đầu bằng "Chương 1"
    # (mục lục toàn tiêu đề + số trang -> làm nhiễu tìm kiếm)
    start = next((k for k, f in enumerate(files)
                  if re.match(r"\s*(#+\s*)?Chương\s*1\b", f.read_text(encoding="utf8"))), 0)
    files = files[start:]
    paras = []
    for f in files:
        i = int(f.stem[1:])
        paras += page_paragraphs(i, f.read_text(encoding="utf8"))
    paras = merge_broken(paras)

    sections, cur, chapter = [], {"title": "Mở đầu", "chapter": "", "page": 0, "items": []}, ""
    cur_ch = None
    for page, kind, text in paras:
        mch = re.match(r"chương\s*(\d+)", text.lower()) if kind == "heading" else None
        if mch:
            if mch.group(1) == cur_ch:
                continue          # tiêu đề chạy đầu trang ("Chương1: Mô đầu") lặp lại -> bỏ, không mở mục mới
            cur_ch = mch.group(1)
        if kind == "heading":
            if cur["items"]:
                sections.append(cur)
            if text.lower().startswith("chương"):
                chapter = text
            cur = {"title": text, "chapter": chapter, "page": page, "items": []}
        else:
            cur["items"].append((page, kind, text))
    sections.append(cur)

    chunks = []
    for sec in sections:
        items = sec["items"]
        i = 0
        while i < len(items):
            if items[i][1] == "table":  # bảng: một chunk riêng, kèm câu dẫn phía trước (thường là "Bảng x.y: ...")
                cap = items[i - 1][2] if i and items[i - 1][1] == "para" and len(items[i - 1][2]) < 200 else ""
                chunks.append({"section": sec["title"], "chapter": sec["chapter"], "page": items[i][0] + 1,
                               "text": (cap + "\n" + items[i][2]).strip()[:3000], "kind": "table", "source": "book"})
                i += 1
                continue
            j, size = i, 0
            while j < len(items) and items[j][1] != "table" and (size < 900 or j == i):
                size += len(items[j][2]) + 1
                j += 1
            chunks.append({"section": sec["title"], "chapter": sec["chapter"], "page": items[i][0] + 1,
                           "text": "\n".join(t for _, _, t in items[i:j]), "source": "book"})
            if j >= len(items) or items[j][1] == "table":
                i = j
            else:
                i = j - 1 if j - 1 > i else j   # chồng lấp 1 đoạn để câu hỏi nằm giữa hai chunk vẫn tìm được
    return chunks, len(files), len(sections)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book-only", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    book, npages, nsec = build_book()
    chunks = list(book)
    if not a.book_only:
        for l in SIGMA.read_text(encoding="utf8").splitlines():
            if l.strip():
                c = json.loads(l)
                c["source"] = "sigma"
                chunks.append(c)
    for k, c in enumerate(chunks):
        c["id"] = k
    with open(a.out, "w", encoding="utf8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    lens = [len(c["text"]) for c in book] or [0]
    print(f"sách BTC: {npages} trang OCR, {nsec} mục, {len(book)} chunk (TB {sum(lens)//max(len(book),1)} ký tự, "
          f"{sum(c.get('kind') == 'table' for c in book)} bảng) | tổng {len(chunks)} chunk -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
