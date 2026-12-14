"""Giải TẤT ĐỊNH (không qua mô hình) các câu đọc hình hay gặp, từ dữ liệu đã chép từ hình:
  - dạng sóng NRZ / NRZ đảo / Manchester (hai quy ước) / AMI  -> dãy bit
  - khối bit chẵn lẻ 2 chiều -> vị trí bit lỗi, hoặc hàng parity + bit góc
Lý do: mô hình 4B chép hình ĐÚNG nhưng hay gõ sai dãy mức khi tự viết code (vd h1: chép đúng 0100111000, code lại ra
10011110000). Phần chuyển mức -> bit là việc cơ học, làm bằng code thì không bao giờ sai.
Trả về chuỗi kết quả (đưa qua match_option) hoặc None nếu không chắc chắn."""
import re

_LV = {"C": "C", "H": "C", "+": "C", "T": "T", "L": "T", "-": "T", "Z": "Z", "0": "Z", "M": "Z"}


def _fig_part(text):
    """Ưu tiên phần mô hình chép riêng từ hình (đã phóng to); không có thì dùng cả đề."""
    i = text.find("DỮ LIỆU CHÉP TỪ HÌNH")
    return text[i:] if i >= 0 else text


def parse_slots(text):
    """Đọc mức (nửa đầu, nửa sau) từng nhịp. Ưu tiên dòng 'MỨC: C-T C-C ...'; không có thì các dòng 'nhịp i: C-T'."""
    t = _fig_part(text)
    pair = r"([CTHLZM+\-0])\s*[-–/]\s*([CTHLZM+\-0])"
    m = list(re.finditer(r"MỨC\s*:\s*(.+)", t))
    if m:
        slots = re.findall(pair, m[-1].group(1).upper())
        if len(slots) >= 3:
            return [(_LV[a], _LV[b]) for a, b in slots]
    rows = re.findall(r"^\s*(?:nhịp\s*)?(\d+)\s*[:.)]\s*" + pair, t, re.M | re.I)
    if len(rows) >= 3:
        rows = sorted({int(i): (a.upper(), b.upper()) for i, a, b in rows}.items())
        return [(_LV[a], _LV[b]) for _, (a, b) in rows]
    return None


def _manchester_convention(low):
    """'rising' / 'falling' nếu ĐỀ nói rõ bit 1 (hoặc bit 0) ứng với sườn nào; None nếu không nói."""
    one = r"(?:bit\s*)?(?:logic\s*)?1"
    zero = r"(?:bit\s*)?(?:logic\s*)?0"
    link = r"\s*(?:=|là|:|tương ứng(?: với)?|ứng với|được (?:mã hoá|mã hóa|biểu diễn) (?:bằng|bởi)|ứng)\s*(?:một\s*)?(?:sườn|cạnh|chuyển)\s*(?:mức\s*)?"
    if re.search(one + link + r"(?:lên|dương)", low) or re.search(zero + link + r"(?:xuống|âm)", low):
        return "rising"
    if re.search(one + link + r"(?:xuống|âm)", low) or re.search(zero + link + r"(?:lên|dương)", low):
        return "falling"
    if re.search(r"sườn lên\s*(?:=|là|biểu diễn|ứng với)\s*(?:bit\s*)?1|sườn xuống\s*(?:=|là|biểu diễn|ứng với)\s*(?:bit\s*)?0", low):
        return "rising"
    if re.search(r"sườn xuống\s*(?:=|là|biểu diễn|ứng với)\s*(?:bit\s*)?1|sườn lên\s*(?:=|là|biểu diễn|ứng với)\s*(?:bit\s*)?0", low):
        return "falling"
    return None


def decode_waveform(q):
    text = q["question"]
    low = text.lower().replace("suôn", "sườn").replace("sươn", "sườn")   # lỗi OCR hay gặp
    slots = parse_slots(text)
    if not slots:
        return None
    if "manchester" in low:
        conv = _manchester_convention(low) or "falling"   # sách: chú thích hình + Ethernet + FF đều 1 = sườn xuống
        bits = ""
        for a, b in slots:
            if (a, b) == ("C", "T"):
                bits += "1" if conv == "falling" else "0"
            elif (a, b) == ("T", "C"):
                bits += "0" if conv == "falling" else "1"
            else:
                return None   # nhịp không có sườn giữa -> chép hình sai, không đoán
        return bits
    if re.search(r"\bami\b|lưỡng cực|bipolar", low):
        return "".join("0" if (a, b) == ("Z", "Z") or a == "Z" else "1" for a, b in slots)
    if re.search(r"\bnrz\b", low):
        inv = re.search(r"mức (?:cao|dương)\s*(?:=|là|ứng với|biểu diễn)\s*(?:bit\s*)?0|mức thấp\s*(?:=|là|ứng với|biểu diễn)\s*(?:bit\s*)?1|đảo|nrz-?i\b|inverted", low)
        return "".join(("0" if a == "C" else "1") if inv else ("1" if a == "C" else "0") for a, _ in slots)
    return None


def parse_grid(text):
    """Khối bit cuối cùng (các dòng chỉ gồm 0/1, cùng độ dài, >= 3 dòng) trong phần chép từ hình."""
    t = _fig_part(text)
    blocks, cur = [], []
    for line in t.split("\n"):
        s = re.sub(r"^\s*(?:hàng\s*\d+\s*[:.)]|\d+\s*[:.)])", "", line.strip(), flags=re.I)
        s = re.sub(r"[\s|,]", "", s)
        if re.fullmatch(r"[01]{3,}", s):
            if cur and len(s) != len(cur[-1]):
                blocks.append(cur); cur = []
            cur.append(s)
        else:
            if cur:
                blocks.append(cur); cur = []
    if cur:
        blocks.append(cur)
    blocks = [b for b in blocks if len(b) >= 3]
    if blocks:
        return blocks[-1]
    # OCR nối các dòng của lưới thành một dòng: '1 0 0 1 1 0 0 1 0 ...' -> cắt lại theo kích thước đề ghi
    low = t.lower()
    m = re.search(r"cột\s*(\d+)\s*(?:và|,)\s*hàng\s*(\d+)\s*(?:là|chứa)", low)
    if m:
        nc, nr = int(m.group(1)), int(m.group(2))
    else:
        m = re.search(r"(\d+)\s*hàng\s*[x×]\s*(\d+)\s*cột", low)
        if not m:
            return None
        nr, nc = int(m.group(1)), int(m.group(2))
    runs = re.findall(r"(?:(?<![\d])[01](?:\s+[01](?![\d]))+)", re.sub(r"[|;,]", " ", t))
    for run in reversed(runs):
        bits = run.split()
        if len(bits) == nr * nc:
            return ["".join(bits[i * nc:(i + 1) * nc]) for i in range(nr)]
    return None


def _locate(rows, want):
    """Vị trí bit lỗi. Nếu xét cả khối ra >1 hàng/cột sai (với parity LẺ, hàng parity cuối có thể tự lệch vì bit góc
    tính theo cột), thì chỉ xét hàng/cột DỮ LIỆU (bỏ hàng & cột parity cuối) — đề hỏi bit DỮ LIỆU bị lỗi."""
    nr, nc = len(rows), len(rows[0])
    for r_lim, c_lim in ((nr, nc), (nr - 1, nc - 1)):
        bad_r = [i + 1 for i in range(r_lim) if rows[i].count("1") % 2 != want]
        bad_c = [j + 1 for j in range(c_lim) if sum(r[j] == "1" for r in rows) % 2 != want]
        if len(bad_r) == 1 and len(bad_c) == 1:
            return f"Hàng {bad_r[0]}, cột {bad_c[0]}"
    return None


def parity2d(q):
    text = q["question"]
    low = text.lower()
    if not re.search(r"(chẵn lẻ|parity)[^.\n]{0,40}(2|hai) chiều|(2|hai) chiều[^.\n]{0,40}(chẵn lẻ|parity)", low):
        return None
    rows = parse_grid(text)
    if not rows:
        return None
    odd = re.search(r"parity\s+lẻ|chẵn lẻ\s+lẻ|\blẻ\s+(?:2|hai) chiều|kiểu lẻ|\(lẻ\)", low)
    want = 1 if odd else 0
    f = lambda bits: str((sum(map(int, bits)) + want) % 2)   # bit làm tổng (kể cả nó) có tính chẵn/lẻ mong muốn
    if re.search(r"lỗi|sai", low):
        return _locate(rows, want)
    row_par = "".join(f("".join(r[j] for r in rows)) for j in range(len(rows[0])))
    return f"{row_par} | {f(row_par)}"


def lrc_direct(q):
    """LRC Modbus ASCII: cộng các byte (bỏ tràn) rồi lấy bù hai. Chỉ khi đề hỏi LRC và liệt kê >= 2 byte hex (11H, 03H...)."""
    text = q["question"]
    if not re.search(r"\bLRC\b", text) or re.search(r"\bCRC\b", text):
        return None
    hx = re.findall(r"\b([0-9A-Fa-f]{2})\s*[Hh]\b", text)
    if len(hx) < 2:
        return None
    s = sum(int(h, 16) for h in hx) & 0xFF
    return f"{(-s) & 0xFF:02X}H"


def parity1d(q):
    """Parity 1 chiều: đúng MỘT dãy bit trong đề, nói rõ parity chẵn/lẻ, hỏi dãy gửi đi / bit parity.
    Bit p làm cho TỔNG số bit 1 (kể cả p) chẵn (parity chẵn) hoặc lẻ (parity lẻ)."""
    text = q["question"]
    low = text.lower()
    if re.search(r"(2|hai) chiều|crc|manchester|nrz|nhồi", low):
        return None
    odd = re.search(r"parity\s+lẻ|bit\s+lẻ|kiểm tra lẻ|chẵn lẻ\s+lẻ", low)
    even = re.search(r"parity\s+chẵn|bit\s+chẵn|kiểm tra chẵn", low)
    if bool(odd) == bool(even):
        return None
    if not re.search(r"gửi đi|bit parity|bit p\b|bit chẵn lẻ|thêm vào", low):
        return None
    seqs = re.findall(r"(?<![01])[01]{4,}(?![01])", text)
    if len(set(seqs)) != 1:
        return None
    bits = seqs[0]
    ones = bits.count("1")
    p = (ones % 2) if not odd else (1 - ones % 2)   # chẵn: p = tổng mod 2; lẻ: ngược lại
    first = re.search(r"(?:đầu|trước|phía trước)\s*(?:dãy)?", low) and re.search(r"thêm vào\s+đầu|ở đầu|phía trước", low)
    return (f"{p}{bits}" if first else f"{bits}{p}") + f" (p = {p})"


def line_code_direct(q):
    """Mã khối 4B5B / 8B10B: hỏi tốc độ dữ liệu HỮU ÍCH khi biết tần số nhịp / tốc độ đường truyền.
    v_hữu_ích = f x n_bit_mỗi_nhịp x (bit dữ liệu / bit mã). Vd 125 MHz, 1 bit/nhịp, 4B5B -> 100 Mbit/s."""
    text = q["question"]
    low = text.lower()
    code = re.search(r"\b(4)\s*B\s*/?\s*(5)\s*B\b|\b(8)\s*B\s*/?\s*(10)\s*B\b", text)
    if not code or not re.search(r"hữu ích", low) or not re.search(r"tốc độ", low):
        return None
    d, c = (4, 5) if code.group(1) else (8, 10)
    nums = re.findall(r"(\d+(?:[.,]\d+)?)\s*(MHz|Mbit/s|Mbps|MBd|Mbaud)", text, re.I)
    vals = {float(n.replace(",", ".")) for n, _ in nums}
    if len(vals) != 1:
        return None
    f = vals.pop()
    per = re.search(r"mỗi nhịp\s+(?:truyền\s+)?(\d+)\s*bit", low)
    n = int(per.group(1)) if per else 1
    return f"{f * n * d / c:g} Mbit/s"


def crc_direct(q):
    """CRC như giáo trình: thêm (len(G)-1) bit 0 vào I, chia modulo-2 cho G. Chỉ khi đề cho RÕ I và G dạng dãy bit và hỏi
    phần dư R hoặc dãy D gửi đi (không phải câu kiểm tra phía nhận / đa thức / octal)."""
    text = q["question"]
    if not re.search(r"\bCRC\b", text) or re.search(r"nhận được|bên nhận|phía nhận|octal|bát phân|kiểm tra lại", text, re.I):
        return None
    mi = re.search(r"\bI\s*=\s*([01]{3,})\b", text)
    mg = re.search(r"\bG\s*=\s*([01]{3,})\b", text)
    if not mi or not mg or mg.group(1)[0] != "1":
        return None
    info, gen = mi.group(1), mg.group(1)
    n = len(gen) - 1
    p = [int(b) for b in info] + [0] * n
    for i in range(len(info)):
        if p[i]:
            for j, g in enumerate(gen):
                p[i + j] ^= int(g)
    r = "".join(map(str, p[-n:]))
    asks_d = re.search(r"dãy (?:bit )?D\b|gửi đi|truyền đi|D\s*=\s*P\s*\+\s*R", text, re.I)
    asks_r = re.search(r"phần dư|\bR\b|checksum", text, re.I)
    if asks_d and not re.search(r"phần dư[^.?:]*(?:là|bằng)\s*(?:bao nhiêu|gì)?\s*[?:]?\s*$", text, re.I):
        return info + r
    if asks_r:
        return r
    return None


def direct_solve(q):
    """Kết quả tất định (chuỗi) hoặc None."""
    if q.get("type") not in ("single", "tf", None):
        return None
    try:
        return lrc_direct(q) or crc_direct(q) or parity2d(q) or parity1d(q) or line_code_direct(q) or decode_waveform(q)
    except Exception:  # noqa: BLE001 — dữ liệu chép lạ: để đường thường xử lý
        return None
