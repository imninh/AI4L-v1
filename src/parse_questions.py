"""Đọc file câu hỏi .docx (định dạng như Sample-AI4I-Hackathon.docx) -> list câu hỏi chuẩn hoá.

Mỗi câu: {"id", "type": single|multi|tf, "question", "options": {"A": ..., ...}}
Dạng câu đọc từ nhãn trong ngoặc: (Chọn 1 đáp án) / (Chọn nhiều đáp án) / (Đúng/sai).
"""
import json
import re
import sys
import zipfile
from pathlib import Path

TYPE_MAP = {"chọn 1": "single", "chọn một": "single", "chọn nhiều": "multi", "đúng/sai": "tf", "đúng / sai": "tf"}


def docx_paragraphs(path):
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf8")
    paras = []
    for p in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
        p = re.sub(r"<w:tab/>", "\t", p)
        p = re.sub(r"<w:br/>", "\n", p)
        text = re.sub(r"<[^>]+>", "", p)
        text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
        paras.append(text)
    return paras


# nhãn câu: "Câu 3." / "CÂU HỎI 3." (OCR chép tiêu đề slide) / "Câu hỏi 3:" / "Question 3)"
Q_LABEL = r"^\s*(?:Câu(?:\s*hỏi)?|Question|Bài)\s*(\d+)\s*[.:)]"
Q_RE = re.compile(Q_LABEL + r"\s*(?:\(([^)]*)\))?\s*(.*)$", re.I)
# nhãn dạng câu đặt CHỖ KHÁC trong đề: "...? (Chọn nhiều đáp án)", "[Đúng/Sai]"
TYPE_ANY = re.compile(r"[\(\[]\s*(chọn\s*(?:1|một|nhiều)[^)\]]*|đúng\s*/\s*sai)\s*[\)\]]", re.I)

# không có nhãn nhưng cách hỏi chắc chắn là chọn nhiều: "những nhận định nào ... chính xác", "các phát biểu nào đúng"
MULTI_PHRASE = re.compile(r"\b(?:những|các)\s+(?:nhận định|phát biểu|khẳng định|mệnh đề|ý kiến|đặc điểm|ưu điểm|nhược điểm)"
                          r"\b[^?]{0,60}\bnào\b|chọn (?:tất cả|mọi) (?:các )?(?:phương án|đáp án)", re.I)

TYPE_WORDS = {  # nhãn dạng câu kiểu bảng tính / tiếng Anh: "single_choice", "multiple_choice", "true_false"
    "single": "single", "multi": "multi", "multiple": "multi", "true_false": "tf", "truefalse": "tf",
    "true/false": "tf", "tf": "tf"}
LEVEL_WORDS = {"easy", "medium", "hard", "dễ", "trung bình", "khó"}
OPT_LINE = re.compile(r"^\s*([A-Da-d])\s*[.):]\s*(\S.*)$")             # "A. x", "A.x", "a) x", "A: x"
OPT_SPLIT = re.compile(r"(?:^|\s)([A-D])\s*[.)]\s*(\S.+?)(?=\s+[A-D]\s*[.)]\s*\S|$)")  # nhiều phương án trên 1 dòng


def _clean_table_row(line):
    """'Q001<TAB>single_choice<TAB>Easy<TAB>câu hỏi' -> ('Câu 1. câu hỏi', 'single')."""
    cells = [c.strip() for c in line.split("\t") if c.strip()]
    if len(cells) < 2 or not re.fullmatch(r"[A-Za-z]{0,4}\d+", cells[0]):
        return None, None
    num = re.sub(r"\D", "", cells[0]).lstrip("0") or "1"
    qtype = None
    rest = []
    for c in cells[1:]:
        key = c.lower().replace(" ", "_").replace("-", "_")
        hit = next((v for k, v in TYPE_WORDS.items() if key.startswith(k)), None)
        if hit and qtype is None and len(c) < 20:
            qtype = hit
        elif c.lower() in LEVEL_WORDS:
            continue
        else:
            rest.append(c)
    return f"Câu {num}. " + " ".join(rest), qtype


def parse_text(lines):
    """Phân tích văn bản (gõ tay / dán / OCR / docx) thành các câu hỏi. Chịu được:
    'A.x' liền chữ, 'a) x', nhiều phương án trên một dòng, dòng kiểu bảng tính (Q001<TAB>single_choice<TAB>...),
    và phương án KHÔNG có chữ cái (mỗi dòng một phương án -> tự gán A, B, C, D)."""
    qs, cur = [], None
    q_re = Q_RE
    for raw in lines:
        for line in raw.split("\n"):
            line = line.replace("\u00a0", " ").strip()
            if not line:
                continue
            forced = None
            if "\t" in line:
                row, forced = _clean_table_row(line)
                line = row or re.sub(r"\s+", " ", line)
            m = q_re.match(line)
            if m:
                label = (m.group(2) or "").lower()
                qtype = forced or next((v for k, v in TYPE_MAP.items() if k in label), "single")
                labeled = bool(forced) or any(k in label for k in TYPE_MAP)
                cur = {"id": f"q{m.group(1)}", "type": qtype, "question": m.group(3).strip(), "options": {},
                       "labeled": labeled, "_plain": []}
                qs.append(cur)
                # câu hỏi và phương án cùng một dòng: "Hỏi gì? A. x B. y C. z D. w"
                mi = re.search(r"\s(A)\s*[.)]\s*\S", cur["question"])
                if mi:
                    many = OPT_SPLIT.findall(cur["question"][mi.start():])
                    if len(many) >= 2 and [k for k, _ in many] == list("ABCD"[:len(many)]):
                        cur["question"] = cur["question"][:mi.start()].strip()
                        cur["options"] = {k: v.strip() for k, v in many}
                continue
            if cur is None:
                continue
            if OPT_LINE.match(line):
                many = OPT_SPLIT.findall(line)
                if len(many) >= 2 and len({k for k, _ in many}) == len(many):
                    for k, v in many:
                        cur["options"][k.upper()] = v.strip()
                else:
                    k, v = OPT_LINE.match(line).groups()
                    cur["options"][k.upper()] = v.strip()
            elif not cur["options"]:
                cur["_plain"].append(line)
    for q in qs:
        plain = q.pop("_plain")
        if not q["labeled"] and q["type"] == "single" and MULTI_PHRASE.search(q["question"]):
            q["type"], q["type_guess"] = "multi", "những … nào"   # không nhãn nhưng hỏi kiểu chọn nhiều
        if not q["labeled"]:
            mt = TYPE_ANY.search(q["question"])
            if mt:
                lab = mt.group(1).lower()
                q["type"] = next((v for k, v in TYPE_MAP.items() if k in re.sub(r"\s*/\s*", "/", lab)), q["type"])
                q["labeled"] = True
                q["question"] = (q["question"][:mt.start()] + q["question"][mt.end():]).strip()
        if not q["options"] and q["type"] == "tf" and (not plain or {x.lower().rstrip(".") for x in plain} == {"đúng", "sai"}):
            q["options"] = {"A": "Đúng", "B": "Sai"}   # câu Đúng/Sai chỉ ghi mệnh đề, không ghi phương án
            plain = []
        if not q["options"] and 2 <= len(plain) <= 6 and (q["question"].rstrip().endswith(("?", ":")) or len(plain) >= 3):
            # phương án không có chữ cái: các dòng sau câu hỏi -> A, B, C, ...
            q["options"] = {"ABCDEF"[i]: v for i, v in enumerate(plain)}
        elif plain:
            q["question"] = (q["question"] + " " + " ".join(plain)).strip()
        if set(q["options"]) == {"A", "B"} and {v.lower().rstrip(".") for v in q["options"].values()} == {"đúng", "sai"}:
            q["type"] = "tf"
    return qs


def load_questions(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf8"))
    if path.suffix.lower() == ".docx":
        return parse_text(docx_paragraphs(path))
    return parse_text(path.read_text(encoding="utf8").splitlines())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(load_questions(sys.argv[1]), ensure_ascii=False, indent=1))
