"""Web app dùng khi thi: dán chữ hoặc ảnh câu hỏi -> đáp án + căn cứ trong giáo trình.

  python src/server.py --port 8000
  GET  /           giao diện (web/index.html)
  GET  /health     {"status": "ok"|"loading", ...}  — dùng cho healthcheck Docker
  POST /api/solve  form: text=<câu hỏi> | image=<file ảnh>; type=auto|single|multi|tf
"""
import argparse
import io
import os
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="AI4I RAG")
STATE = {"status": "loading", "error": None}
LOCK = threading.Lock()  # 1 GPU -> xử lý tuần tự
# Mã truy cập (tuỳ chọn): khi mở app ra internet (Cloudflare tunnel) đặt APP_KEY để người lạ không gọi được /api.
# Người dùng mở link dạng https://.../?key=<APP_KEY> một lần, trình duyệt tự nhớ. Không đặt APP_KEY -> mở tự do (khi thi).
APP_KEY = os.environ.get("APP_KEY", "")


@app.middleware("http")
async def require_key(request, call_next):
    if APP_KEY and request.url.path.startswith("/api/") and request.headers.get("x-app-key") != APP_KEY:
        return JSONResponse({"error": "Sai hoặc thiếu mã truy cập. Mở lại link có ?key=… mà nhóm gửi."}, status_code=401)
    return await call_next(request)


def load_models():
    try:
        from answer import Answerer
        from llm import LLM
        from retriever import Retriever
        retr = Retriever()
        llm = LLM()
        STATE["answerer"] = Answerer(retr, llm, k=int(os.environ.get("RAG_K", 6)), calc_mode="pot")
        n_embed = sum(p.numel() for p in retr.embedder.parameters())
        n_rerank = sum(p.numel() for p in retr.reranker.model.parameters()) if retr.reranker else 0
        STATE["params"] = {"llm": llm.n_params, "embedder": n_embed, "reranker": n_rerank,
                           "total": llm.n_params + n_embed + n_rerank, "llm_name": llm.name, "vlm": llm.is_vlm}
        STATE["status"] = "ok"
        print(f"[server] sẵn sàng. Tổng tham số pipeline: {STATE['params']['total']/1e9:.2f}B", flush=True)
    except Exception as e:  # noqa: BLE001
        STATE["status"], STATE["error"] = "error", repr(e)
        raise


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    p = STATE.get("params") or {}
    return {"status": STATE["status"], "error": STATE["error"],
            "params_b": {k: round(v / 1e9, 3) for k, v in p.items() if isinstance(v, int) and not isinstance(v, bool)},
            "llm": p.get("llm_name"), "vlm": p.get("vlm")}


def solve_one(ans, q, opts_d, t0, timings, text, image=None):
    """Giải MỘT câu đã phân tích. Trả về dict kết quả (đáp án, xác suất, căn cứ...)."""
    tq = time.time()
    letters, info = ans.answer(q, opts=opts_d, image=image)
    multi_hint = None
    if q["type"] == "single" and not q.get("labeled") and time.time() - t0 < 70:   # sát 90 s thì bỏ bước kiểm tra phụ
        # không có nhãn dạng câu -> kiểm tra thêm: có >= 2 phương án rất chắc đúng không?
        from answer import format_context
        ctx = format_context([c for c in ans.r.chunks if c["id"] in set(info["chunks"])])
        _, pm = ans._lp_multi(q, ctx)
        strong = sorted(k for k, p in pm.items() if p >= 0.8)
        if len(strong) >= 2:
            multi_hint = strong
    chunks = {c["id"]: c for c in ans.r.chunks}
    out = {
        "question_text": text, "question": q, "answer": letters,
        "answer_text": [q["options"].get(l, "") for l in letters],
        "probs": info.get("probs"), "reasoning": info.get("cot"), "code_result": info.get("code_result"),
        "figure": info.get("figure"), "votes": getattr(ans, "vote_info", None),
        "labeled": q.get("labeled", False), "multi_hint": multi_hint,
        "evidence": [{"section": chunks[i]["section"], "page": chunks[i]["page"], "text": chunks[i]["text"]}
                     for i in info["chunks"][:3]],
        "timings": {**timings, "answer": round(time.time() - tq, 2), "total": round(time.time() - t0, 2)},
    }
    if os.environ.get("LOG_QUESTIONS", "1") == "1" and not (opts_d or {}).get("_eval"):  # lưu câu team thử (bỏ câu của bài đánh giá)
        import json
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "question": q, "answer": letters,
               "probs": out["probs"], "code_result": out["code_result"], "multi_hint": multi_hint,
               "seconds": out["timings"]["answer"], "chunks": info["chunks"]}
        (ROOT / "logs").mkdir(exist_ok=True)
        with (ROOT / "logs" / "team_questions.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def split_questions(text):
    """Tách đoạn chữ (gõ/dán/OCR) thành danh sách câu hỏi hợp lệ (>= 2 phương án).
    - Có nhãn 'Câu N.' ở bất kỳ dòng nào -> bỏ phần thừa phía trên câu đầu (vd 'D. 6' của câu trước).
    - Không có nhãn nào -> coi cả đoạn là một câu."""
    from parse_questions import parse_text
    lines = text.strip().splitlines()
    is_row = lambda l: re.match(r"^\s*[A-Za-z]{0,4}\d+\t", l)  # dòng bảng tính: Q001<TAB>single_choice<TAB>...
    from parse_questions import Q_LABEL
    if not any(re.match(Q_LABEL, l, re.I) or is_row(l) for l in lines):
        lines = ["Câu 1. " + lines[0]] + lines[1:] if lines else lines
    return [q for q in parse_text(lines) if len(q["options"]) >= 2]


@app.post("/api/solve")
def solve(text: str = Form(""), type: str = Form("auto"), opts: str = Form(""),
          image: UploadFile | None = File(None), excluded: str = Form("")):
    if STATE["status"] != "ok":
        return JSONResponse({"error": f"Hệ thống đang {STATE['status']}…"}, status_code=503)
    ans = STATE["answerer"]
    t0 = time.time()
    timings = {}
    img_for_answer = None
    with LOCK:
        if image is not None and image.filename:
            from PIL import Image
            img = Image.open(io.BytesIO(image.file.read()))
            from imgprep import crop_slide
            img, cropped = crop_slide(img)   # ảnh chụp Meet/Zoom: bỏ khung tối, ô camera -> đọc nhanh + chuẩn hơn
            timings["cropped"] = cropped
            try:
                text = ans.llm.read_image(img)
            except RuntimeError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
            timings["ocr"] = round(time.time() - t0, 2)
            img_for_answer = img.convert("RGB")
            img_for_answer.thumbnail((1280, 1280))   # đủ nét để đọc sơ đồ, không quá nhiều token ảnh
        qs = split_questions(text)
        if not qs:
            if os.environ.get("LOG_QUESTIONS", "1") == "1":  # ghi cả lần đọc đề thất bại để sửa bộ phân tích
                import json
                (ROOT / "logs").mkdir(exist_ok=True)
                with (ROOT / "logs" / "team_questions.jsonl").open("a", encoding="utf8") as f:
                    f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "failed_parse": text,
                                        "from_image": bool(timings.get("ocr"))}, ensure_ascii=False) + "\n")
            return JSONResponse({"error": "Không đọc được câu hỏi và các phương án A/B/C/D.", "question_text": text},
                                status_code=422)
        # chip dạng câu chỉ áp dụng khi có đúng 1 câu (nhiều câu -> mỗi câu theo nhãn riêng của nó)
        if len(qs) == 1 and type in ("single", "multi", "tf"):
            qs[0]["type"], qs[0]["labeled"] = type, True
        # LOẠI PHƯƠNG ÁN (thi đối kháng: đội bạn đã trả lời sai): bỏ các phương án đó rồi chấm lại trên phần còn lại.
        # Chỉ khi có đúng 1 câu và còn >= 1 phương án; không gửi 'excluded' thì đường trả lời giữ nguyên như cũ.
        ex = {x.strip().upper() for x in excluded.split(",") if x.strip()}
        if ex and len(qs) == 1:
            left = {k: v for k, v in qs[0]["options"].items() if k.upper() not in ex}
            if left:
                qs[0]["options"] = left
                timings["excluded"] = sorted(ex)
        import json as _json
        opts_d = _json.loads(opts) if opts else None
        items = [solve_one(ans, q, opts_d, t0, timings, text, image=img_for_answer) for q in qs]
    out = dict(items[0])            # tương thích cũ: các trường của câu đầu ở cấp ngoài
    out["items"] = items            # tất cả các câu
    out["timings"] = {**timings, "total": round(time.time() - t0, 2)}
    return out


PAGE_PROMPT = (
    "Đây là một trang sách giáo trình tiếng Việt về mạng truyền thông công nghiệp. Hãy chép lại CHÍNH XÁC và ĐẦY ĐỦ "
    "toàn bộ chữ trên trang theo đúng thứ tự đọc, giữ nguyên tiếng Việt có dấu, số liệu, ký hiệu, đơn vị.\n"
    "- Mỗi đoạn văn một dòng; giữ nguyên tiêu đề mục (vd '4.2.1 Cấu trúc mạng').\n"
    "- Bảng: chép dạng markdown | cột | cột |, giữ đúng hàng/cột.\n"
    "- Công thức: viết dạng văn bản (vd TB = 1/v).\n"
    "- Hình vẽ: chỉ ghi [Hình x.y: chú thích] và các nhãn chữ quan trọng trong hình.\n"
    "- Bỏ số trang và tiêu đề chạy ở đầu/cuối trang. Không thêm lời bình."
)


@app.post("/api/retrieve_debug")
def retrieve_debug(payload: dict):
    """Phân tích tìm kiếm: {"questions":[{question, options}]} -> thứ hạng từng tầng cho mỗi câu."""
    from retriever import query_for
    with LOCK:
        a = STATE["answerer"]
        return [a.r.search_debug(query_for(q)) for q in payload["questions"]]


@app.post("/api/ocr_page")
def ocr_page(image: UploadFile = File(...), max_tokens: int = Form(2500)):
    """Đọc một trang sách scan (dùng để dựng kho tri thức từ sách BTC). Dùng chung mô hình VL đang nạp."""
    if STATE["status"] != "ok":
        return JSONResponse({"error": f"Hệ thống đang {STATE['status']}…"}, status_code=503)
    from PIL import Image
    img = Image.open(io.BytesIO(image.file.read())).convert("RGB")
    if max(img.size) > 1800:
        img.thumbnail((1800, 1800))
    t0 = time.time()
    with LOCK:
        text = STATE["answerer"].llm.generate("Bạn là công cụ OCR chính xác.", PAGE_PROMPT,
                                               max_new_tokens=max_tokens, image=img).strip()
    return {"text": text, "seconds": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = ap.parse_args()
    threading.Thread(target=load_models, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
