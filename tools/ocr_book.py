"""Đọc toàn bộ sách scan Data-AI4I-Hackathon.pdf qua server (/api/ocr_page). Chạy lại được: bỏ qua trang đã đọc.
  python tools/ocr_book.py [--from 0] [--to 271] [--dpi 150]
Kết quả: data/book_ocr/p000.txt ... (mỗi file một trang, số trang = chỉ số trang PDF, bắt đầu 0)."""
import argparse, io, json, sys, time, urllib.request, uuid
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "book_ocr"


def post_image(url, key, png, max_tokens):
    b = uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="max_tokens"\r\n\r\n{max_tokens}\r\n'
            f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="p.png"\r\nContent-Type: image/png\r\n\r\n').encode()
    body += png + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(url, body, {"Content-Type": f"multipart/form-data; boundary={b}", "X-App-Key": key})
    for i in range(60):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001  server khởi động lại / đang nạp -> chờ
            if i == 59:
                raise
            print("  chờ server:", e, flush=True)
            time.sleep(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--to", type=int, default=10**6)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--max-tokens", type=int, default=2500)
    ap.add_argument("--url", default="http://127.0.0.1:8000/api/ocr_page")
    a = ap.parse_args()
    key = (ROOT / ".app_key").read_text().strip() if (ROOT / ".app_key").exists() else ""
    OUT.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(ROOT.parent / "Data-AI4I-Hackathon.pdf")
    for i in range(a.start, min(a.to, doc.page_count)):
        f = OUT / f"p{i:03d}.txt"
        if f.exists():
            continue
        png = doc[i].get_pixmap(dpi=a.dpi).tobytes("png")
        d = post_image(a.url, key, png, a.max_tokens)
        f.write_text(d["text"], encoding="utf8")
        print(f"trang {i:3d}: {len(d['text']):5d} ký tự, {d['seconds']:5.1f}s", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
