"""Bước 1 — Làm sạch giáo trình và chia thành các đoạn (chunk) để tìm kiếm.

Đầu vào : data/sigma_raw.txt (pdftotext -enc UTF-8 Sigma.pdf, các trang ngăn bởi \f)
Đầu ra  : data/chunks.jsonl  — mỗi dòng {id, section, page, text}

Các việc làm sạch:
  * bỏ watermark Studocu, dòng footer bản quyền, header lặp đầu trang, số trang;
  * đổi chữ trong hình vẽ từ bảng mã TCVN3 (ABC) cũ sang Unicode;
  * ghép các dòng bị ngắt giữa câu;
  * cắt theo mục (2.4.4 Token Passing ...), rồi gói đoạn văn thành chunk ~900 ký tự,
    gối đầu (overlap) 1 đoạn để không mất ngữ cảnh ở ranh giới.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "sigma_raw.txt"
OUT = ROOT / "data" / "chunks_sigma.jsonl"  # gộp với sách BTC bằng merge_corpus.py -> chunks.jsonl

NOISE = (
    "lOMoARcPSD",
    "messages.pdf_cover_qr_code_label",
    "messages.downloaded_by",
    "Bài giảng: Mạng truyền thông công nghiệp ©",
)

# Bảng mã TCVN3 (font .VnTime) -> Unicode. Chỉ áp dụng cho dòng bị nhận ra là TCVN3.
TCVN3 = dict(zip(
    "¸µ¶·¹¨¾»¼½Æ©ÊÇÈÉË®ÐÌÎÏÑªÕÒÓÔÖÝ×ØÜÞãßáâä«èåæçé¬íêëìîóïñòô\xadøõö÷ùýúûüþ¡¢§£¤¥¦",
    "áàảãạăắằẳẵặâấầẩẫậđéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵĂÂĐÊÔƠƯ",
))
TCVN3_MARKERS = set("¸µ¶·¹¨¾»¼½Æ©ËÐÎÏÑª«¬®ÖÝ×ØÜÞßäåæçîïñ÷øþ\xad")

HEADING = re.compile(r"^(Chương\s*\d+:.*|\d\.\d+(\.\d+)*\s+\S.*)$")


def fix_tcvn3(line: str) -> str:
    if sum(ch in TCVN3_MARKERS for ch in line) >= 1:
        return "".join(TCVN3.get(ch, ch) for ch in line)
    return line


def clean_page(page: str):
    """Trả về (số trang sách, danh sách dòng nội dung)."""
    lines = [l.strip() for l in page.splitlines()]
    lines = [l for l in lines if l and not any(n in l for n in NOISE)]
    book_page = None
    # header đầu trang: "<tên mục chạy>" rồi "<số trang>"
    if len(lines) >= 2 and lines[1].isdigit():
        book_page = int(lines[1])
        lines = lines[2:]
    out = []
    for l in lines:
        if re.fullmatch(r"[\d\s.,]{1,3}", l):  # số lẻ loi (nhãn hình, rác)
            continue
        out.append(fix_tcvn3(l))
    return book_page, out


def is_sentence_end(s: str) -> bool:
    return s.endswith((".", ":", "?", "!", ";")) or HEADING.match(s) is not None


def table_chunks(pages, chunks):
    """Bảng trong PDF bị dàn phẳng khi trích chữ (số liệu tách khỏi cột). Dùng PyMuPDF find_tables()
    để lấy lại cấu trúc hàng/cột, mỗi bảng thành một chunk markdown kèm tiêu đề 'Bảng x.y'."""
    try:
        import pymupdf
    except ImportError:
        print("(bỏ qua bảng: chưa cài pymupdf)", file=sys.stderr)
        return []
    pdf = pymupdf.open(ROOT.parent / "Sigma.pdf")
    by_page = {}
    for c in chunks:
        by_page.setdefault(c["page"], c)
    out, seen = [], set()
    for i, page in enumerate(pdf):
        if i < 6:
            continue
        tabs = page.find_tables().tables
        if not tabs:
            continue
        book_page, _ = clean_page(pages[i]) if i < len(pages) else (None, [])
        text = page.get_text()
        captions = re.findall(r"Bảng\s*\d+\.\d+\s*[:.].*", text)
        sec = by_page.get(book_page) or next((c for c in reversed(chunks) if (c["page"] or 0) <= (book_page or 0)), chunks[0])
        for j, t in enumerate(tabs):
            # đổi TCVN3 theo TỪNG Ô: một ô dùng font cũ không được kéo cả bảng Unicode đổi theo
            md = "\n".join("|".join(fix_tcvn3(cell) for cell in line.split("|"))
                           for line in t.to_markdown().splitlines()).replace("<br>", " ")
            if len(md) < 40 or md in seen:  # bỏ bảng rỗng / trùng (find_tables có thể trả cùng bảng 2 lần)
                continue
            if len(re.findall(r"\|Col\d+", md)) >= 3 or not captions:
                continue  # "bảng" giả: hình vẽ phép chia CRC, lưới bit... bị nhận nhầm (không có tiêu đề Bảng x.y)
            seen.add(md)
            cap = captions[j] if j < len(captions) else (captions[0] if captions else "Bảng")
            out.append({"id": len(chunks) + len(out), "section": sec["section"], "chapter": sec.get("chapter", ""),
                        "page": book_page or sec["page"], "text": f"{cap.strip()}\n{md}", "kind": "table"})
    print(f"+ {len(out)} chunk bảng", file=sys.stderr)
    return out


def main():
    pages = RAW.read_text(encoding="utf8").split("\f")
    stream = []  # (page, line)
    for p in pages[6:]:  # bỏ bìa + mục lục
        book_page, lines = clean_page(p)
        stream += [(book_page, l) for l in lines]

    # Cắt thành các mục theo heading
    sections, cur = [], {"title": "Mở đầu", "page": 1, "lines": []}
    chapter = ""
    for page, line in stream:
        if HEADING.match(line) and len(line) < 90:
            if cur["lines"]:
                sections.append(cur)
            if line.startswith("Chương"):
                chapter = line
            cur = {"title": line, "chapter": chapter, "page": page, "lines": []}
        else:
            cur["lines"].append((page, line))
    sections.append(cur)

    chunks = []
    for sec in sections:
        # gom dòng thành đoạn văn: dòng ngắn (nhãn hình) giữ riêng, dòng dài nối tiếp
        paras, buf, buf_page = [], "", None
        for page, line in sec["lines"]:
            if buf_page is None:
                buf_page = page
            buf = (buf + " " + line).strip()
            if is_sentence_end(line) or len(line) < 40:
                paras.append((buf_page, buf))
                buf, buf_page = "", None
        if buf:
            paras.append((buf_page, buf))

        # gói đoạn văn thành chunk ~900 ký tự, overlap 1 đoạn
        i = 0
        while i < len(paras):
            j, size = i, 0
            while j < len(paras) and (size < 900 or j == i):
                size += len(paras[j][1]) + 1
                j += 1
            body = "\n".join(p[1] for p in paras[i:j])
            chunks.append({
                "id": len(chunks),
                "section": sec["title"],
                "chapter": sec.get("chapter", ""),
                "page": paras[i][0] or sec["page"],
                "text": body,
            })
            if j >= len(paras):
                break
            i = j - 1 if j - 1 > i else j

    chunks += table_chunks(pages, chunks)

    with OUT.open("w", encoding="utf8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    lens = [len(c["text"]) for c in chunks]
    print(f"{len(sections)} mục, {len(chunks)} chunk, dài TB {sum(lens)//len(lens)} ký tự, max {max(lens)}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
