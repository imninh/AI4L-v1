# AI4I-RAG — Trợ lý trả lời câu hỏi Mạng truyền thông công nghiệp (chạy offline)

Hệ thống RAG (Retrieval-Augmented Generation) trả lời câu hỏi trắc nghiệm từ **giáo trình của BTC**, nhận
**chữ hoặc ảnh chụp màn hình** (Meet, slide, sơ đồ dạng sóng, lưới bit...). Chạy hoàn toàn **offline trên 1 GPU**,
đóng gói thành **một Docker image**.

- Tổng tham số ≈ **5,6 B** (≤ 7 B theo thể lệ): Qwen3-VL-4B-Instruct (đọc ảnh + trả lời) · BGE-M3 (embedding) · bge-reranker-v2-m3
- Không gọi API ngoài, không cần Internet khi chạy (`--network none`)
- Thời gian: trung bình ~4 s/câu chữ, ~15 s/câu ảnh; câu chậm nhất < 60 s (giới hạn thi 90 s)

---

## 1. Pipeline

```mermaid
flowchart TD
    A[Ảnh / chữ câu hỏi] --> B{Ảnh?}
    B -- có --> C[Cắt vùng slide<br/>imgprep.py] --> D[OCR bằng Qwen3-VL<br/>câu hỏi + phương án + mô tả hình]
    B -- không --> E
    D --> E[Phân loại câu<br/>chọn 1 / chọn nhiều / đúng-sai / tính toán]
    E --> F{Đường tất định?<br/>direct.py · wavecv.py}
    F -- giải được --> Z[Đáp án + căn cứ]
    F -- không --> G[Tìm kiếm lai<br/>BM25 + BGE-M3 → RRF → rerank]
    G --> H{Dạng câu}
    H -- chọn 1 / đúng-sai --> I[Xác suất token chữ cái A/B/C/D]
    H -- chọn nhiều --> J[Xác suất từng phương án, ngưỡng 0,45<br/>+ luật bẫy multi_rules.py]
    H -- tính toán --> K[Program-of-Thought: mô hình viết Python<br/>gọi hàm công thức theo quy ước giáo trình<br/>chạy sandbox → khớp phương án]
    I --> Z
    J --> Z
    K --> Z
```

**Các ý chính**

| Khâu | Cách làm | Lý do |
|---|---|---|
| Kho tri thức | Sách BTC (bản scan) được OCR từng trang, sửa dấu tiếng Việt, cắt đoạn theo mục; bảng markdown được viết lại thành **bản ghi 1 dòng / đối tượng** (vd "Mã 19: có X ở 884, M84; KHÔNG có X ở 384…") | Mô hình nhỏ đọc bảng dạng lưới rất dễ nhầm hàng/cột |
| Tìm kiếm | BM25 + dense (BGE-M3) gộp bằng RRF → rerank lấy top 6, giữ thêm top 2 của RRF | Từ khoá kỹ thuật (Modbus, SD2, 4B5B) cần BM25; diễn đạt khác cần dense |
| Chọn 1 / đúng-sai | Không sinh chữ: đọc **xác suất token** "A/B/C/D" | Nhanh (~2–4 s), ổn định, không bị lan man |
| Chọn nhiều | Chấm xác suất **từng phương án** độc lập, ngưỡng 0,45; thêm luật bắt bẫy (thì tương lai "sẽ hỗ trợ", liệt kê "được gọi là / cấu thành bởi") | Câu chọn nhiều hay có phương án "gần đúng" |
| Tính toán | **Program-of-Thought**: mô hình viết code Python dùng sẵn các hàm công thức đã kiểm chứng (CRC, LRC, Manchester, CAN, PROFIBUS, Modbus RTU, CSMA/CD, BEB, Nyquist/Shannon…), chạy trong sandbox, rồi khớp số với phương án (có quy đổi đơn vị) | Mô hình 4B tính nhẩm sai nhiều; để Python tính thì chính xác |
| Đường tất định | Không dùng LLM cho dạng có thuật toán rõ: đọc dạng sóng NRZ/Manchester/AMI từ ảnh bằng xử lý ảnh (`wavecv.py`), parity 1 & 2 chiều, LRC (`direct.py`) | Đúng 100% và chỉ ~1 s |
| Giới hạn giờ | Ngân sách 50 s/câu; mọi bước thử lại đều kiểm tra thời gian còn lại; hết bộ nhớ GPU → tự giảm số đoạn ngữ cảnh | Thể lệ 90 s/câu, không được treo |

---

## 2. Cấu trúc thư mục

```
rag/
├── Dockerfile, docker-compose.yml, .dockerignore
├── requirements.txt
├── download_models.py      # tải trọng số 3 mô hình vào ./models (chỉ cần khi build)
├── src/
│   ├── server.py           # FastAPI: GET / (giao diện), GET /health, POST /api/solve
│   ├── answer.py           # bộ trả lời chính: phân loại, ngữ cảnh, logprob, PoT, hàm công thức, khớp phương án
│   ├── llm.py              # nạp Qwen3-VL, sinh có điều kiện dừng (lặp / bình luận quá dài / hết giờ)
│   ├── retriever.py        # BM25 + BGE-M3 + RRF + reranker
│   ├── direct.py           # giải tất định: parity, LRC, dạng sóng đã chép
│   ├── wavecv.py           # đọc dạng sóng trực tiếp từ ảnh (numpy)
│   ├── multi_rules.py      # luật bẫy cho câu chọn nhiều
│   ├── table_solve.py      # tra bảng đánh dấu X theo "Bảng x.y" bằng code
│   ├── imgprep.py          # cắt vùng slide trong ảnh chụp màn hình
│   ├── build_book_corpus.py, build_corpus.py   # dựng kho tri thức từ sách đã OCR
│   ├── parse_questions.py  # đọc đề .docx
│   └── eval_api.py, evaluate.py, run.py         # chấm điểm trên bộ đề thử
├── tools/                  # OCR sách, sửa dấu, sinh ảnh thử, so sánh 2 lần chạy (compare_runs.py)
└── web/index.html          # giao diện dán chữ / dán ảnh
```

`data/` (sách đã OCR, kho đoạn, chỉ mục vector, bộ đề thử), `models/`, `results/`, `logs/` **không có trên GitHub**
(xem `.gitignore`); chúng chỉ nằm trên máy dựng và trong Docker image.

---

## 3. Chạy

**Docker (cách dùng khi thi)**

```bash
docker build -t <tendoi>/ai4i-rag:v1 .
docker run --gpus all --network none -p 8000:8000 <tendoi>/ai4i-rag:v1   # thử offline
# hoặc: docker compose up -d
```

Mở `http://localhost:8000`, đợi `/health` báo `"ok"` (~1–2 phút nạp mô hình). Cần GPU NVIDIA ≥ 12 GB.

**Chạy trực tiếp (phát triển)**

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
python download_models.py              # cần Internet, ~12,7 GB
python src/server.py --port 8000
```

**API**

```bash
curl -F "text=<câu hỏi + phương án>" -F "type=auto" http://localhost:8000/api/solve
curl -F "image=@cau1.png" http://localhost:8000/api/solve
```

---

## 4. Kết quả trên các bộ thử nội bộ

Bộ "đề mới chưa thấy" là 70 câu soạn từ sách **sau khi** đã chỉnh hệ thống, không dùng để tinh chỉnh.

| Bộ thử | Số câu | Đúng | Trung bình / câu |
|---|---|---|---|
| Câu chữ tổng hợp (chọn 1 · chọn nhiều · đúng-sai · tính toán) | 220 | **100 %** | 4,4 s |
| Câu tính toán | 40 | **100 %** | 9,7 s |
| Đề mới chưa thấy | 70 | **100 %** | 4,7 s |
| Ảnh chụp Meet | 28 | **28/28** | 15 s |
| Ảnh sơ đồ / dạng sóng | 16 | **16/16** | 6–18 s |

Câu chậm nhất: ~56 s (ảnh), ~34 s (chữ) — dưới giới hạn 90 s.

Các dạng khó đã xử lý riêng: tra bảng đánh dấu X bằng code (`table_solve.py`), câu chọn nhiều có bẫy "bên cạnh đó" / thì tương lai / liệt kê (`multi_rules.py`), câu "So sánh A và B" tìm ngữ cảnh riêng cho từng phương án, câu không ghi nhãn nhưng hỏi "những nhận định nào" tự nhận là chọn nhiều.

**Quy tắc khi sửa:** mọi thay đổi phải chạy lại toàn bộ bộ thử và so **từng câu** với lần trước
(`python tools/compare_runs.py results/cu.json results/moi.json`) — không nhận thay đổi nào làm câu đang đúng thành sai.
