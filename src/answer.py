import os
"""Bước 3 — Ghép tài liệu truy xuất được vào prompt và chọn đáp án.

Chiến lược theo dạng câu:
  tf     : logprob trên {A: Đúng, B: Sai}
  single : logprob trên {A,B,C,D}; nếu là câu tính toán -> CoT (giải từng bước) rồi chốt
  multi  : xét TỪNG phương án như một mệnh đề Đúng/Sai (logprob), chọn những phương án đủ chắc
"""
import re
from collections import Counter
import time

SYSTEM = (
    "Bạn là chuyên gia về mạng truyền thông công nghiệp (bus trường, PROFIBUS, CAN, Modbus, AS-i, "
    "Foundation Fieldbus, Ethernet, mô hình OSI, mã hoá bit, truy nhập bus, bảo toàn dữ liệu...). "
    "Bạn trả lời câu hỏi trắc nghiệm dựa trên các đoạn trích từ giáo trình được cung cấp. "
    "Ưu tiên tuyệt đối thông tin và thuật ngữ trong tài liệu; chỉ dùng kiến thức chung khi tài liệu không đề cập."
)

NUM_RE = re.compile(r"(?<![\w.,\-/#])\d+(?:[.,]\d+)?(?![\w\-])|10\s*[−^]\s*\d+")
UNIT_NUM = re.compile(r"\d\s*(kbit|mbit|gbit|bit/s|baud|μs|us|ms|ns|m\b|km|hz|khz|mhz)", re.I)
# "tính" chỉ khi là ĐỘNG TỪ tính toán; KHÔNG khớp "tính năng", "tính tiên định", "tính bền vững"...
CALC_WORDS = re.compile(r"\b(?:hãy\s+|để\s+|cần\s+|được\s+|sẽ\s+)tính\b|\btính\s+(?:toán|giá trị|thời gian|tốc độ|số|khoảng|độ dài|"
                        r"hiệu suất|tỷ|tỉ|chu kỳ|bao|lượng|xem|ra|được|theo|từ|mã|CRC|LRC|tổng|trung bình)\b|tỷ số|tỉ số|kết quả|dãy bit|phần dư|checksum|bằng bao nhiêu|là bao nhiêu|tối đa là|tối thiểu là",
                        re.I)


LOOKUP_RE = re.compile(r"(?:theo|trong|tra|ở|dựa vào|căn cứ)\s+bảng\s*\d+\.\d+", re.I)


def is_calc(q):
    """Câu tính toán: có >= 2 đại lượng số, hoặc 1 số + từ khoá tính toán; hoặc có dãy nhị phân."""
    if q.get("type") == "calc":
        return True
    text = q["question"]
    if (LOOKUP_RE.search(text) and not re.search(r"\btính\b|tổng cộng|trung bình|tỉ số|tỷ số|gấp|phần trăm", text, re.I)
            and not tool_fns(q)):
        return False   # câu TRA BẢNG ("Theo Bảng 2.6 ... là bao nhiêu"): đọc giá trị, không phải tính -> chấm xác suất trên bảng
    nums = NUM_RE.findall(text)
    if re.search(r"\b[01]{5,}\b", text) or len(re.findall(r"\b[0-9A-F]{2}H\b", text)) >= 2:
        return True   # dãy bit, hoặc dãy byte hex (11H, 03H...) như câu tính LRC/CRC
    if UNIT_NUM.search(text) and re.search(r"bao nhiêu|tính|tối đa|tối thiểu|nhỏ hơn|lớn hơn", text, re.I):
        return True
    return len(nums) >= 2 or (len(nums) >= 1 and bool(CALC_WORDS.search(text)))


SANDBOX_WORKER = r'''
import sys, math, builtins
sys.stdout.reconfigure(encoding="utf-8"); sys.stdin.reconfigure(encoding="utf-8")
code = sys.stdin.read()
names = ("abs round min max sum len range int float str hex bin oct pow print list dict zip enumerate format "
         "divmod bool sorted reversed map any all ord chr tuple set ValueError ZeroDivisionError").split()
safe = {n: getattr(builtins, n) for n in names}

# ---- hộp công cụ đã kiểm chứng, mô hình gọi thay vì tự viết thuật toán ----
def crc_remainder(info_bits, gen_bits):
    """Phần dư CRC: thêm (len(G)-1) bit 0 vào I rồi chia modulo-2 (XOR) cho G."""
    n = len(gen_bits) - 1
    p = [int(b) for b in info_bits] + [0] * n
    g = [int(b) for b in gen_bits]
    for i in range(len(info_bits)):
        if p[i]:
            for j in range(len(g)):
                p[i + j] ^= g[j]
    return "".join(map(str, p[-n:]))
def crc_frame(info_bits, gen_bits):
    """Dãy D gửi đi = I nối với phần dư R (D = P + R trong giáo trình)."""
    return info_bits + crc_remainder(info_bits, gen_bits)
def uart_frame(byte, parity="even", sep=" "):
    """Ký tự UART 11 bit theo thứ tự thời gian: start(0) + 8 bit dữ liệu LSB->MSB + parity + stop(1).
    byte: int (0xB4) hoặc chuỗi bit MSB trước ('10110100'). parity: 'even' | 'odd' | None."""
    v = int(byte, 2) if isinstance(byte, str) else int(byte)
    data = format(v, "08b")[::-1]                      # LSB truyền trước
    parts = ["0", data]
    if parity:
        ones = data.count("1") % 2
        parts.append(str(ones if parity == "even" else 1 - ones))
    parts.append("1")
    return sep.join(parts)
def lrc(byte_list):
    """LRC Modbus ASCII: phần bù hai của tổng các byte (bỏ tràn) -> int 0..255."""
    return (-sum(byte_list)) & 0xFF
def twos_complement(x, bits=8):
    return (-x) & ((1 << bits) - 1)
def ones_complement(x, bits=8):
    return (~x) & ((1 << bits) - 1)
def bit_stuff(bits, n=5):
    """Nhồi bit: sau n bit 1 liên tiếp thì chèn một bit 0."""
    out, run = "", 0
    for b in bits:
        out += b
        run = run + 1 if b == "1" else 0
        if run == n:
            out += "0"; run = 0
    return out
def bit_unstuff(bits, n=5):
    """BÊN NHẬN tách bit nhồi: sau n bit 1 liên tiếp, bit 0 kế tiếp là bit nhồi -> bỏ (nếu là 1 thì dữ liệu lỗi)."""
    out, run, i = "", 0, 0
    bits = bits.replace(" ", "")
    while i < len(bits):
        b = bits[i]; out += b
        run = run + 1 if b == "1" else 0
        if run == n:
            if i + 1 < len(bits) and bits[i + 1] == "0":
                i += 1          # bỏ bit nhồi
            run = 0
        i += 1
    return out
def poly_bits(poly):
    """Đa thức -> (dãy bit, octal): 'x^6 + x^4 + x + 1' -> ('1010011', '123')."""
    import re as _re
    p = poly.replace(" ", "").replace("X", "x").replace("^", "")
    exps = set()
    for t in p.split("+"):
        if not t:
            continue
        if t == "1":
            exps.add(0)
        elif t == "x":
            exps.add(1)
        else:
            exps.add(int(_re.sub(r"[^0-9]", "", t)))
    bits = "".join("1" if e in exps else "0" for e in range(max(exps), -1, -1))
    return bits, format(int(bits, 2), "o")
def hamming_distance(a, b):
    return sum(x != y for x, y in zip(a, b))
def parity_bit(bits, even=True):
    ones = bits.count("1") % 2
    return str(ones if even else 1 - ones)
def _halves(levels):
    """'CT TC CC' / ['CT','TC'] / [('C','T'),...] -> [('C','T'), ...]. C/H/1/+ = cao, T/L/0/- = thấp, 0/Z = giữa."""
    norm = {"C": "C", "H": "C", "1": "C", "+": "C", "T": "T", "L": "T", "-": "T", "Z": "Z", "0": "T", "M": "Z"}
    if isinstance(levels, str):
        levels = levels.replace(",", " ").replace("|", " ").split()
    out = []
    for x in levels:
        x = "".join(x) if isinstance(x, (tuple, list)) else str(x)
        x = x.upper().replace("-", "") if len(x.replace("-", "")) == 2 else x.upper()
        out.append((norm.get(x[0], x[0]), norm.get(x[-1], x[-1])))
    return out
def manchester_decode(levels, one_falling=True):
    """Mức (nửa đầu, nửa sau) từng nhịp -> dãy bit. one_falling=True: bit 1 = sườn XUỐNG giữa nhịp (cao->thấp)."""
    bits = ""
    for a, b in _halves(levels):
        falling = (a, b) == ("C", "T")
        bits += ("1" if falling else "0") if one_falling else ("0" if falling else "1")
    return bits
def nrz_decode(levels, high_is_one=True):
    """NRZ: mỗi nhịp một mức. levels 'C T T C' hoặc 'CC TT'. Cao = 1 (mặc định)."""
    return "".join(("1" if a == "C" else "0") if high_is_one else ("0" if a == "C" else "1") for a, _ in _halves(levels))
def ami_decode(levels):
    """AMI (lưỡng cực): mức giữa (0/Z) = bit 0; xung dương hoặc âm = bit 1. levels: '+ 0 - 0 +'."""
    toks = levels.replace(",", " ").split() if isinstance(levels, str) else list(levels)
    return "".join("0" if str(t).upper() in ("0", "Z", "M") else "1" for t in toks)
def parity2d_error(rows, even=True):
    """Khối parity 2 chiều (đã gồm hàng/cột parity). Trả về (hàng, cột) của bit lỗi, đánh số từ 1; None nếu không định vị được."""
    g = [[c for c in str(r) if c in "01"] for r in rows]
    want = 0 if even else 1
    for r_lim, c_lim in ((len(g), len(g[0])), (len(g) - 1, len(g[0]) - 1)):   # lần 2: chỉ hàng/cột dữ liệu
        bad_r = [i + 1 for i in range(r_lim) if g[i].count("1") % 2 != want]
        bad_c = [j + 1 for j in range(c_lim) if sum(r[j] == "1" for r in g) % 2 != want]
        if len(bad_r) == 1 and len(bad_c) == 1:
            return f"Hàng {bad_r[0]}, cột {bad_c[0]}"
    return None
# ---- CÔNG THỨC THEO ĐÚNG QUY ƯỚC GIÁO TRÌNH (data/book_formulas.md); đơn vị SI: giây, m, bit/s ----
def frame_time(n_bytes, bits_per_char, rate):
    """Thời gian truyền n_bytes ký tự, mỗi ký tự bits_per_char bit trên đường truyền (UART/PROFIBUS 11, Modbus ASCII 10, INTERBUS 13)."""
    return n_bytes * bits_per_char / rate
def can_frame_bits(n_data_bytes, extended=False):
    """Khung dữ liệu CAN (sách): SOF 1 + phân xử 12/32 + điều khiển 6 + 8n + CRC 15+1 + ACK 2 + EOF 7 = 44+8n (chuẩn), 64+8n (mở rộng). Chưa tính bit nhồi."""
    return (64 if extended else 44) + 8 * n_data_bytes
def eth_frame_bytes(n_data_bytes, addr_bytes=6, preamble=False):
    """Khung MAC 802.3 (sách, Hình 4.21): Địa chỉ đích + nguồn (6) + Độ dài/Kiểu 2 + Dữ liệu + PAD + FCS 4.
    Dữ liệu < 46 byte thì PAD đệm cho đủ 46 -> khung tối thiểu 64 byte. preamble=True cộng thêm Mở đầu 7 + SFD 1."""
    return 2 * addr_bytes + 2 + max(46, n_data_bytes) + 4 + (8 if preamble else 0)
def interbus_frame_bits(n_data_bytes):
    """INTERBUS: loopback 2 + dữ liệu n + CRC 2 + CNTR 2 byte, mỗi byte +5 bit ở lớp 1 -> (6+n)*13 bit."""
    return (6 + n_data_bytes) * 13
def asi_cycle_time(n_slaves, retries=0):
    """Chu kỳ AS-i (sách): (số trạm tớ + 2 + số lần gửi lại) x 25 bit x 6 µs. Trả về giây."""
    return (n_slaves + 2 + retries) * 25 * 6e-6
def beb_max_wait(i, slot=51.2e-6):
    """BEB: sau xung đột thứ i chọn 0..2^i-1 khe (tối đa 1023 khe), khe = 512 bit = 51,2 µs. Thời gian chờ TỐI ĐA (giây)."""
    return (min(2 ** i, 1024) - 1) * slot
def beb_collision_prob(i):
    """Sách: xác suất hai trạm xung đột tới lần thứ i: p(i) = p(i-1)/2^(i-1), p(1)=1 -> 2^(-i(i-1)/2). (lần 2: 0,5; lần 3: 0,125)"""
    return 2.0 ** (-(i * (i - 1)) / 2)
def efficiency(m, n, p):
    """Hiệu suất truyền (sách): E = m(1-p)^n / n; m bit thông tin, n bit cả bức điện, p tỉ lệ lỗi bit."""
    return m * (1 - p) ** n / n
def mtbf(n, v, R):
    """T_MTFB = n/(v*R) (giây): n bit/bức điện, v bit/s, R tỉ lệ lỗi còn lại."""
    return n / (v * R)
def eth_opt_efficiency(v, l, n, c=2e8, e=math.e):
    """Hiệu suất tối ưu Ethernet (sách): 1/(1 + 2*e*v*l/(c*n))."""
    return 1 / (1 + 2 * e * v * l / (c * n))
def nyquist_rate(H, X):
    """Tốc độ bit tối đa = 2*H*log2(X): H dải tần (Hz), X số mức tín hiệu."""
    return 2 * H * math.log2(X)
def shannon_rate(H, snr):
    """Tốc độ bit tối đa = H*log2(1+S/N); snr là TỈ SỐ thường (nếu đề cho dB: snr = 10**(dB/10))."""
    return H * math.log2(1 + snr)
def prop_time(l, c=2e8):
    """T_S = l/(k*c) ~ l/2e8 giây (sách: k~0,67)."""
    return l / c
def csma_cd_min_bits(l, v):
    """CSMA/CD (sách): n/v > 2T_S <=> l*v < 1e8*n -> chiều dài bức điện tối thiểu n > l*v/1e8 (bit)."""
    return l * v / 1e8
def csma_ca_max_len(v):
    """CSMA/CA (sách): 1/v > 2T_S <=> l*v < 1e8 -> chiều dài dây tối đa l < 1e8/v (m)."""
    return 1e8 / v
def modbus_ascii_chars(n_data_bytes):
    """Modbus ASCII: ':' + địa chỉ 2 + mã hàm 2 + 2n dữ liệu + LRC 2 + CR LF 2 = 9 + 2n ký tự (10 bit/ký tự)."""
    return 9 + 2 * n_data_bytes
def eth_pad(data_bytes):
    """Ethernet 802.3: dữ liệu tối thiểu 46 byte (khung tối thiểu 64 byte) -> số byte PAD."""
    return max(0, 46 - data_bytes)
def parity2d_encode(rows, even=True):
    """Sinh bit chẵn lẻ 2 chiều cho khối dữ liệu (CHƯA có parity): trả về (cột_parity_mỗi_hàng, hàng_parity, bit_góc).
    Ví dụ: parity2d_encode(['1011001','0110110']) -> ('00', '1101111', '0')."""
    rows = [r.replace(' ', '') for r in rows]
    f = (lambda b: str(sum(map(int, b)) % 2)) if even else (lambda b: str(1 - sum(map(int, b)) % 2))
    col_par = ''.join(f(r) for r in rows)
    row_par = ''.join(f(''.join(r[j] for r in rows)) for j in range(len(rows[0])))
    return col_par, row_par, f(row_par)
def manchester_encode(bits, one="falling"):
    """Dãy sườn ở GIỮA mỗi chu kỳ bit. one='falling': 1 = sườn xuống, 0 = sườn lên (Ethernet theo giáo trình); one='rising' ngược lại.
    manchester_encode('1001') -> 'xuống – lên – lên – xuống'."""
    bits = bits.replace(' ', '')
    up, down = 'lên', 'xuống'
    return ' – '.join((down if (b == '1') == (one == 'falling') else up) for b in bits)
def modbus_rtu_time(n_data_bytes, v, bits_per_char=11):
    """Modbus RTU: địa chỉ 1 + mã hàm 1 + dữ liệu n + CRC 2 byte = (4+n) ký tự x 11 bit (start+8+parity+stop) / v (giây)."""
    return (4 + n_data_bytes) * bits_per_char / v
def profibus_frame_bytes(kind, n_data=0):
    """Số byte (= số ký tự UART 11 bit) của bức điện PROFIBUS theo giáo trình:
    'SD1' (không dữ liệu): SD1 DA SA FC FCS ED = 6;  'SD2' (độ dài thay đổi): SD2 LE LEr SD2 DA SA FC DU FCS ED = 9 + n;
    'SD3' (8 byte dữ liệu cố định): 6 + 8 = 14;  'SC' (xác nhận ngắn) = 1."""
    k = kind.upper().replace(" ", "")
    return {"SD1": 6, "SD2": 9 + n_data, "SD3": 14, "SC": 1}[k]
def profibus_frame_time(kind, v, n_data=0):
    """Thời gian truyền bức điện PROFIBUS (giây) = số_byte x 11 bit / v."""
    return profibus_frame_bytes(kind, n_data) * 11 / v
def modbus_silence(v, chars=3.5, bits_per_char=11):
    """Modbus RTU: khoảng lặng đánh dấu đầu/cuối thông báo = 3,5 thời gian ký tự = 3,5 x 11 bit / v (giây)."""
    return chars * bits_per_char / v
def line_code_rate(f_baud, data_bits=4, code_bits=5):
    """Tốc độ dữ liệu HỮU ÍCH khi mã hoá khối (4B5B: 4 bit dữ liệu -> 5 bit đường truyền; 8B10B):
    = tốc độ đường truyền x data_bits / code_bits. Vd 125 MHz, 4B5B -> 100 Mbit/s."""
    return f_baud * data_bits / code_bits
def segments_total_length(seg_len, n_repeaters):
    """n bộ lặp nối n+1 đoạn mạng -> khoảng cách tối đa = (n+1) x chiều dài đoạn."""
    return (n_repeaters + 1) * seg_len
KBIT = 1024   # sách: 1 kbit = 1024 bit (chỉ dùng cho LƯỢNG thông tin; tốc độ kbit/s vẫn x1000)
tools = dict(crc_remainder=crc_remainder, crc_frame=crc_frame, uart_frame=uart_frame, lrc=lrc, twos_complement=twos_complement, ones_complement=ones_complement,
             bit_stuff=bit_stuff, bit_unstuff=bit_unstuff, poly_bits=poly_bits, hamming_distance=hamming_distance, parity_bit=parity_bit, C_LIGHT=3e8,
             manchester_decode=manchester_decode, nrz_decode=nrz_decode, ami_decode=ami_decode, parity2d_error=parity2d_error,
             frame_time=frame_time, can_frame_bits=can_frame_bits, eth_frame_bytes=eth_frame_bytes, interbus_frame_bits=interbus_frame_bits,
             asi_cycle_time=asi_cycle_time, beb_max_wait=beb_max_wait, beb_collision_prob=beb_collision_prob,
             efficiency=efficiency, mtbf=mtbf, eth_opt_efficiency=eth_opt_efficiency, nyquist_rate=nyquist_rate,
             shannon_rate=shannon_rate, prop_time=prop_time, csma_cd_min_bits=csma_cd_min_bits,
             csma_ca_max_len=csma_ca_max_len, modbus_ascii_chars=modbus_ascii_chars, eth_pad=eth_pad, KBIT=KBIT,
             parity2d_encode=parity2d_encode, manchester_encode=manchester_encode, modbus_rtu_time=modbus_rtu_time,
             segments_total_length=segments_total_length, profibus_frame_bytes=profibus_frame_bytes,
             profibus_frame_time=profibus_frame_time, line_code_rate=line_code_rate, modbus_silence=modbus_silence)
import ast
try:
    tree = ast.parse(code)
    # dòng cuối là biểu thức trần (vd: bit_stuff('0111110')) -> tự in ra, giống Jupyter
    if tree.body and isinstance(tree.body[-1], ast.Expr) and not (
            isinstance(tree.body[-1].value, ast.Call) and getattr(tree.body[-1].value.func, "id", "") == "print"):
        tree.body[-1] = ast.Expr(ast.Call(ast.Name("print", ast.Load()), [tree.body[-1].value], []))
        ast.fix_missing_locations(tree)
    exec(compile(tree, "<code>", "exec"), {"__builtins__": safe, "math": math, **tools})
except Exception as e:
    print(f"lỗi: {type(e).__name__}: {e}")
'''


def run_sandboxed(code, timeout=5):
    """Chạy code do mô hình sinh trong tiến trình riêng: không import, không file, giới hạn 5 giây."""
    if re.search(r"\b(import|open|exec|eval|__\w+__|globals|locals|getattr|compile)\b", code):
        code = re.sub(r"^\s*(import|from)\s+math.*$", "", code, flags=re.M)
        if re.search(r"\b(import|open|exec|eval|__\w+__|globals|locals|getattr|compile)\b", code):
            return "(code bị chặn vì dùng lệnh không an toàn)"
    import subprocess
    import sys
    try:
        import os
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        r = subprocess.run([sys.executable, "-I", "-c", SANDBOX_WORKER], input=code, capture_output=True,
                           text=True, encoding="utf-8", timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return "(quá thời gian)"
    out = (r.stdout or r.stderr).strip()
    return out[-400:] or "(code không in gì)"


TOOL_HINTS = [
    (r"^(?![\s\S]*byte PAD)[\s\S]*?(?:khung MAC|802\.3|Ethernet)[^?]*\d+\s*byte dữ liệu|\d+\s*byte dữ liệu[^?]*(?:khung MAC|802\.3|Ethernet)", "eth_frame_bytes(n_data) = số byte từ Địa chỉ đích tới hết FCS, tự đệm PAD đủ 46 byte (preamble=True nếu tính cả Mở đầu+SFD)"),
    (r"\bLRC\b", "lrc(danh_sach_byte)"),
    (r"đa thức (?:phát|sinh)|phần dư|checksum|\bCRC\b[^.]*\b[01]{4,}\b|\b[01]{4,}\b[^.]*\bCRC\b", "crc_remainder(I, G) (phần dư R) hoặc crc_frame(I, G) (dãy D = I nối R gửi đi)"),
    (r"\bUART\b.*(dãy bit|thứ tự|truyền đi)|(dãy bit|thứ tự).*\bUART\b", "uart_frame(byte, parity='even')"),
    (r"(?:nhồi bit|bit nhồi|stuffing)[^?]*(?:bên nhận|tách|bỏ|nguồn sau)|(?:bên nhận|tách)[^?]*(?:nhồi bit|bit nhồi)", "bit_unstuff(D_nhận, n) (BÊN NHẬN tách bit nhồi)"),
    (r"(?:nhồi bit|bit stuffing)(?![^?]*(?:bên nhận|tách bit|nguồn sau))", "bit_stuff(I, n)"),
    (r"đa thức[^?]*(?:nhị phân|octal|bát phân|dạng bit)", "poly_bits('x^6 + x^4 + x + 1') -> (dãy bit, octal)"),
    (r"bù hai|two'?s complement", "twos_complement(x, bits)"),
    (r"Hamming", "hamming_distance(a, b)"),
    (r"\bCAN\b[^?]*(?:mở rộng|2\.0\s*B|29 bit)|(?:mở rộng|2\.0\s*B)[^?]*\bCAN\b", "can_frame_bits(N, extended=True) (khung MỞ RỘNG / CAN2.0B: 64+8N bit; N = số byte dữ liệu)"),
    (r"\bCAN\b[^.]*(khung|byte)|(khung|byte)[^.]*\bCAN\b", "can_frame_bits(n_byte_dữ_liệu) (44+8n bit, chưa tính bit nhồi)"),
    (r"INTERBUS", "interbus_frame_bits(N) với N = số byte DỮ LIỆU sử dụng (hàm đã cộng sẵn loopback 2 + CRC 2 + CNTR 2); thời gian = interbus_frame_bits(N)/v"),
    (r"AS-?i.*chu kỳ|chu kỳ.*AS-?i", "asi_cycle_time(n_trạm_tớ, số_lần_gửi_lại)"),
    (r"(?:\bBEB\b|backoff|xung đột)[^?]*xác suất|xác suất[^?]*xung đột", "beb_collision_prob(i) (đã ra xác suất, KHÔNG tự lặp)"),
    (r"(?:\bBEB\b|backoff|xung đột)[^?]*(?:thời gian )?chờ", "beb_max_wait(i) (đã ra GIÂY, KHÔNG nhân thêm khe)"),
    (r"hiệu suất.*m\s*\(1|E\s*=\s*m|hiệu suất truyền", "efficiency(m, n, p)"),
    (r"MTFB|MTBF|giữa hai lần lỗi", "mtbf(n, v, R)"),
    (r"hiệu suất tối ưu", "eth_opt_efficiency(v, l, n)"),
    (r"Nyquist|số mức tín hiệu", "nyquist_rate(H, X)"),
    (r"Shannon|S/N|tỉ số tín hiệu", "shannon_rate(H, snr)"),
    (r"CSMA/CD", "csma_cd_min_bits(l, v)"),
    (r"CSMA/CA", "csma_ca_max_len(v)"),
    (r"Modbus.*ASCII|ASCII.*Modbus", "modbus_ascii_chars(n) và frame_time(số_ký_tự, 10, v)"),
    (r"(?:\bSD[123]\b|\bSC\b)[^?]*(?:thời gian|bao lâu)|(?:thời gian|bao lâu)[^?]*\bSD[123]\b", "profibus_frame_time('SD2', v, n_data=N) (SD1=6, SD2=9+N, SD3=14, SC=1 byte; 11 bit/byte; N = số byte DỮ LIỆU)"),
    (r"(?:4B\s*/?\s*5B|8B\s*/?\s*10B)[^?]*(?:tốc độ|bit/s)|(?:tốc độ|bit/s)[^?]*(?:4B\s*/?\s*5B|8B\s*/?\s*10B)", "line_code_rate(f, 4, 5) (dữ liệu hữu ích = tốc độ đường truyền x 4/5)"),
    (r"PROFIBUS.*(thời gian|bức điện)|UART.*thời gian", "frame_time(số_byte, 11, v)"),
    (r"\bPAD\b|khung tối thiểu", "eth_pad(số_byte_dữ_liệu)"),
    (r"(chẵn lẻ|parity) 2 chiều|hai chiều.*(chẵn lẻ|parity)", "parity2d_encode(các_hàng) để SINH bit parity; parity2d_error(các_hàng_đã_gồm_parity) để TÌM bit lỗi"),
    (r"[Mm]anchester.*(sườn|tạo ra|mã hoá|mã hóa)", "manchester_encode(dãy_bit, one='falling' hoặc 'rising' THEO ĐỀ)"),
    (r"(?:khoảng|thời gian)\s+(?:trống|lặng|nghỉ)\s+(?:yên lặng|lặng)?[^?]*(?:Modbus|RTU)|(?:Modbus|RTU)[^?]*(?:khoảng|thời gian)\s+(?:trống|lặng)|3,5\s*(?:thời gian\s*)?ký tự", "modbus_silence(v) (= 3,5 ký tự x 11 bit / v)"),
    (r"Modbus\s*RTU", "modbus_rtu_time(N, v) với N = số byte DỮ LIỆU (KHÔNG tính địa chỉ, mã hàm, CRC — hàm đã cộng sẵn 4 byte đó)"),
    (r"bộ lặp|repeater", "segments_total_length(chiều_dài_đoạn, số_bộ_lặp) (n bộ lặp nối n+1 đoạn)"),
    (r"[Mm]anchester", "manchester_decode('C-T T-C ...', one_falling=<theo quy ước trong đề/tài liệu: bit 1 là sườn xuống?>)"),
    (r"\bNRZ\b", "nrz_decode('C T T C ...')"),
    (r"\bAMI\b|lưỡng cực", "ami_decode('+ 0 - ...')"),
    (r"(chẵn lẻ|parity).*(2 chiều|hai chiều|hàng.*cột)|(2 chiều|hai chiều).*(chẵn lẻ|parity)", "parity2d_error(['hàng1', 'hàng2', ...])"),
]


def tool_fns(q):
    text = q["question"] + " " + " ".join(q["options"].values())
    fns = [fn for pat, fn in TOOL_HINTS if re.search(pat, text, re.I)]
    if any("extended=True" in f for f in fns):   # khung mở rộng -> bỏ gợi ý khung chuẩn (44+8n)
        fns = [f for f in fns if not (f.startswith("can_frame_bits") and "extended=True" not in f)]
    if any(f.startswith("profibus_frame_time") for f in fns):   # khung PROFIBUS có tên -> hàm chuyên biệt thay frame_time
        fns = [f for f in fns if not f.startswith("frame_time")]
        kind = re.search(r"\b(SD[123]|SC)\b", text)
        k = kind.group(1) if kind else "SD2"
        nd = ", n_data=N" if k == "SD2" else ""
        fns = [f"profibus_frame_time('{k}', v{nd}) (khung {k}: " + {"SD1": "6 byte", "SD2": "9+N byte, N = số byte DỮ LIỆU",
               "SD3": "14 byte", "SC": "1 byte"}[k] + "; 11 bit/byte; trả về GIÂY)" if f.startswith("profibus_frame_time") else f
               for f in fns]
    if any(f.startswith("modbus_silence") for f in fns):
        if re.search(r"không kể|bỏ qua|không tính", q["question"], re.I):   # đề loại trừ khoảng lặng -> không phải câu hỏi về nó
            fns = [f for f in fns if not f.startswith("modbus_silence")]
        else:
            fns = [f for f in fns if not f.startswith("modbus_rtu_time")]
    if any(f.startswith("poly_bits") for f in fns):   # đổi dạng đa thức, không phải chia CRC
        fns = [f for f in fns if not f.startswith("crc_")]
    return fns


def tool_hint(q):
    """Câu hỏi nhắc tới thuật toán có hàm dựng sẵn -> BẮT BUỘC gọi hàm đó (mô hình nhỏ hay tự viết sai)."""
    text = q["question"] + " " + " ".join(q["options"].values())
    must = tool_fns(q)
    return ("\nBẮT BUỘC: câu này phải gọi " + ", ".join(must) + " — không tự cài đặt lại thuật toán.") if must else ""


_NUM = re.compile(r"-?\d+(?:[.,]\d+)?(?:[eE]-?\d+)?")


def _first_num(s):
    m = _NUM.search(s.replace(" ", ""))
    return float(m.group().replace(",", ".")) if m else None


def repair_code(code):
    """Sửa lỗi hay gặp của mô hình nhỏ trước khi chạy: số kiểu Việt '200.000.000' -> 200000000;
    '1,5e6' -> 1.5e6; tên biến tiếng Việt có dấu cách ('tốc độ_bit_tối đa') -> nối bằng '_'."""
    code = re.sub(r"(?<![\w.])(\d{1,3}(?:\.\d{3}){2,})(?![\w.])", lambda m: m.group(1).replace(".", ""), code)
    code = re.sub(r"(?<![\w.'\"])(\d+),(\d+)(e[-+]?\d+)(?![\w])", r"\1.\2\3", code)
    # f-string làm tròn ':.2f' làm MẤT số (0.0036 s -> '0.00') -> giữ 6 chữ số có nghĩa
    code = re.sub(r"(\{[^{}:]+):\.\d+f\}", r"\1:.6g}", code)
    code = re.sub(r"round\(([^()]*(?:\([^()]*\))?[^()]*),\s*[0-3]\)", r"\1", code)
    names = {m.group(1) for m in re.finditer(r"^\s*([^\W\d][\w ]*?\w)\s*=(?!=)", code, re.M)
             if " " in m.group(1) and not re.match(r"(?:for|if|elif|while|print|return|with|del|assert|lambda)\b", m.group(1))}
    for name in sorted(names, key=len, reverse=True):   # tên dài trước để không thay lẫn
        code = code.replace(name, re.sub(r"\s+", "_", name))
    return code


def match_option(result, options, tol=0.02):
    """Ghép kết quả code với phương án. Trả về chữ cái nếu khớp DUY NHẤT một phương án, ngược lại None.
    1) khớp chuỗi (mã bit '011', hex '7E' ~ '7EH');  2) khớp số đầu tiên, sai lệch tương đối <= 2%."""
    if not result or result.startswith(("(không", "lỗi")):
        return None
    text = result.strip().lower()
    # 0) phương án dạng CHỮ (vd "Hàng 2, cột 3") xuất hiện nguyên văn trong kết quả -> khớp
    norm = lambda x: re.sub(r"[\s,.;:]+", " ", x.lower()).strip()
    nt = " " + norm(text) + " "
    lit = [k for k, v in options.items() if re.search(r"[a-zà-ỹđ]", v.lower()) and len(norm(v)) >= 5
           and f" {norm(v)} " in nt]
    if len(lit) == 1:
        return lit[0]
    # phương án nhiều phần ("{1010011} / {123}"): MỌI cụm số của phương án đều có trong kết quả, và chỉ 1 phương án như vậy
    rtoks = set(re.findall(r"[0-9]+", text))
    multi = [k for k, v in options.items() if len(re.findall(r"[0-9]+", v)) >= 2
             and all(t in rtoks for t in re.findall(r"[0-9]+", v))]
    if len(multi) == 1:
        return multi[0]
    tokens = set(re.findall(r"[0-9a-f]+", text))
    # số nguyên trong kết quả cũng xét dưới dạng hex (126 -> 7e) và nhị phân, vì phương án có thể viết 7EH / 011
    for n in re.findall(r"(?<![\d.,])\d+(?![\d.,])", text):
        tokens |= {format(int(n), "x"), format(int(n), "02x")}
    exact = []
    for k, v in options.items():
        tok = re.split(r"[\s(]", v.strip().lower())[0].rstrip("h")
        if re.fullmatch(r"[0-9a-f]+", tok or "") and not re.fullmatch(r"\d+", tok) and tok in tokens:
            exact.append(k)          # hex như 7e
        elif re.fullmatch(r"[01]{3,}", tok or "") and tok in tokens:
            exact.append(k)          # chuỗi bit như 011
    if not exact:  # phương án là chuỗi bit có dấu cách ("0 00101101 0 1") -> so sánh sau khi bỏ dấu cách
        runs = set(re.findall(r"[01]{3,}", text.replace(" ", "")))
        exact = [k for k, v in options.items() if re.fullmatch(r"[01][01 ]{2,}", v.strip())
                 and v.replace(" ", "") in runs]
    if len(exact) == 1:
        return exact[0]
    if exact:
        return None
    nums = [float(m.replace(",", ".")) for m in _NUM.findall(text.replace(" ", ""))]
    if not nums:
        return None
    near = {k for k, v in options.items() if (x := _first_num(v)) is not None
            and any(abs(x - r) <= tol * max(abs(r), abs(x), 1e-12) for r in nums)}
    # chỉ quyết khi DUY NHẤT một phương án khớp; nhiều phương án khớp (vd in cả TS, TB, tỷ số) -> để mô hình chọn
    if near:
        return near.pop() if len(near) == 1 else None
    # lệch ĐƠN VỊ: code ra 0.000573 (s) mà phương án ghi "0,573 ms"; 2500000 (bit/s) với "2,5 Mbit/s".
    # Thử nhân/chia 10^3, 10^6, 10^9; vẫn chỉ quyết khi DUY NHẤT một phương án khớp.
    scaled = set()
    for k, v in options.items():
        x = _first_num(v)
        if x is None or x == 0:
            continue
        for e in (-9, -6, -3, 3, 6, 9):
            xs = x * 10.0 ** e
            if any(abs(xs - r) <= tol * max(abs(r), abs(xs)) for r in nums):
                scaled.add(k)
    return scaled.pop() if len(scaled) == 1 else None


MAX_CHUNK_CHARS = 1600   # một đoạn (đặc biệt bảng dài) không được chiếm hết ngữ cảnh
MAX_CTX_CHARS = 8000     # tổng ngữ cảnh: giữ thời gian + VRAM ổn định (< 90 giây / câu)


DECODE_RE = re.compile(r"manchester|\bNRZ\b|\bAMI\b|dạng sóng|mã hoá bit|mã hóa bit|chẵn lẻ|parity|bit (?:bị )?lỗi", re.I)

# Luật chấm chặt cho câu nhiều đáp án: bẫy hay gặp là phương án CÓ xuất hiện trong tài liệu nhưng sai ngữ cảnh.
STRICT_RULE = ("Lưu ý: phương án chỉ ĐÚNG khi tài liệu khẳng định nó trực tiếp thoả mãn đúng điều câu hỏi hỏi. "
               "Phương án là SAI nếu tài liệu chỉ nhắc tới nó trong ngữ cảnh khác: dự kiến/tương lai ('sẽ', 'trong tương lai'), "
               "thuộc nhóm/hệ thống khác ('cũng như các hệ thống khác', 'ngoài ra'), bị phủ định, hoặc đúng với một "
               "hàng/cột/đối tượng khác trong bảng.\n")

# Chỉ coi là "có hình" khi đề THAM CHIẾU tới hình. KHÔNG dùng chữ "hình" trơn: "mạng hình sao", "cấu trúc hình cây"
# là tên topology (câu ví dụ của BTC!) -> trước đây bị đẩy nhầm sang đường suy luận chậm.
FIG_RE = re.compile(r"\bhình\s*(?:\d|vẽ|bên|dưới|trên|sau|minh hoạ|minh họa)|(?:như|theo|trong|ở|trên|tại|vào|của)\s+hình\b(?!\s*(?:sao|cây|bus|vòng|tròn|thức|dạng|học|ảnh mạng))"
                    r"|sơ đồ|đồ thị|dạng sóng|giản đồ|biểu đồ", re.I)


def has_figure(q):
    return bool(FIG_RE.search(q["question"]))


# CÂU NHẮC "Hình x.y" MÀ KHÔNG GỬI ẢNH (vòng loại 18/12): đề chỉ ghi vị trí hình trong sách BTC.
# Tra trang chứa hình (data/fig_pages.json, dựng từ OCR) rồi cắt trang PDF đó làm ảnh đi kèm câu hỏi.
_FIG_REF = re.compile(r"[Hh]ình\s+(\d+\.\d+)")
_FIG_PAGES = None


def book_figure_image(text):
    global _FIG_PAGES
    if os.environ.get("BOOK_FIG", "1") != "1":
        return None
    m = _FIG_REF.search(text or "")
    if not m:
        return None
    try:
        import json
        from pathlib import Path
        root = Path(__file__).resolve().parent.parent / "data"
        if _FIG_PAGES is None:
            _FIG_PAGES = json.loads((Path(__file__).resolve().parent / "fig_pages.json").read_text(encoding="utf-8"))
        page = _FIG_PAGES.get(m.group(1))
        if page is None:
            return None
        import fitz
        from PIL import Image
        with fitz.open(str(root / "book.pdf")) as doc:
            pix = doc[int(page)].get_pixmap(dpi=110)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        print(f"[bookfig] Hình {m.group(1)} -> trang {page}", flush=True)
        return img
    except Exception as e:  # noqa: BLE001
        print("[bookfig] lỗi:", e, flush=True)
        return None


def _cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def table_records(text):
    """Bảng markdown -> DẠNG BẢN GHI: mỗi đối tượng một dòng 'tên: thuộc_tính=giá_trị; ...'.
    Mô hình 4B hay dò nhầm giao hàng/cột (vd e54: lấy cột Kiểu IV 500 mA thay vì 250 mA). Bảng 'chuyển vị'
    (cột đầu là tên thuộc tính dài, mỗi CỘT là một đối tượng) được xoay lại theo cột."""
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            rows = [_cells(l) for l in lines[i:j] if not re.fullmatch(r"[\s|:\-]+", l)]
            if len(rows) >= 2 and len(rows[0]) >= 2:
                head, body = rows[0], [r for r in rows[1:] if len(r) == len(rows[0])]
                first = [r[0] for r in body]
                transposed = body and sum(len(c) for c in first) / len(first) > 12 and all(re.search(r"[a-zà-ỹ]", c.lower()) for c in first)
                rec = []

                def fields(pairs):
                    """Cột đánh dấu (X / trống): gom thành 'có X ở: ...; KHÔNG có X ở: ...' — mô hình hay đọc nhầm ô trống."""
                    has_x = any(v.strip().upper() in ("X", "✓") for _, v in pairs)
                    empty = ("", "-", "0", "O") if has_x else ("", "-")   # bảng 5.1 dùng '0' = không đánh dấu
                    marks = [(h, v) for h, v in pairs if v.strip().upper() in ("X", "✓", "V") + empty]
                    other = [(h, v) for h, v in pairs if (h, v) not in marks]
                    if len(marks) >= 3 and any(v.strip() for _, v in marks):
                        yes = [h for h, v in marks if v.strip().upper() not in empty]
                        no = [h for h, v in marks if v.strip().upper() in empty]
                        return "; ".join([f"{h} = {v}" for h, v in other]
                                         + [f"có X ở: {', '.join(yes) or 'không cột nào'}",
                                            f"KHÔNG có X ở: {', '.join(no) or 'không cột nào'}"])
                    return "; ".join(f"{h} = {v}" for h, v in pairs)
                if transposed:
                    for k in range(1, len(head)):
                        rec.append(f"- {head[k]} (cột {k}): " + fields([(r[0], r[k]) for r in body]))
                else:
                    for r in body:
                        rec.append(f"- {head[0]} {r[0]}: " + fields([(head[k], r[k]) for k in range(1, len(head))]))
                out.append("(Bảng, mỗi dòng là một đối tượng)")
                out.extend(rec)
            else:
                out.extend(lines[i:j])
            i = j
        else:
            out.append(lines[i]); i += 1
    return "\n".join(out)


def format_context(chunks):
    parts, total = [], 0
    for i, c in enumerate(chunks, 1):
        text = table_records(c["text"]) if "|" in c["text"] else c["text"]
        text = text if len(text) <= MAX_CHUNK_CHARS else text[:MAX_CHUNK_CHARS] + " …"
        if parts and total + len(text) > MAX_CTX_CHARS:
            break
        parts.append(f"[Tài liệu {i} — {c['section']}, trang {c['page']}]\n{text}")
        total += len(text)
    return "\n\n".join(parts)


def format_question(q, with_options=True):
    s = q["question"].strip()
    if with_options:
        s += "\n" + "\n".join(f"{k}. {v}" for k, v in q["options"].items())
    return s


def kind_label(q):
    return {"multi": "Câu hỏi có THỂ CÓ NHIỀU đáp án đúng.",
            "tf": "Câu hỏi Đúng/Sai: A = Đúng, B = Sai."}.get(q["type"], "Câu hỏi có đúng MỘT đáp án đúng.")


def parse_letters(text, allowed):
    m = list(re.finditer(r"ĐÁP ÁN\s*[:：]\s*([^\n]*)", text, re.I))
    tail = m[-1].group(1) if m else text[-80:]
    letters = sorted(set(re.findall(r"\b([A-D])\b", tail.upper())) & set(allowed))
    return letters


# Cấu hình đang dùng. Mỗi công tắc chỉ được bật sau khi đánh giá A/B cho thấy có lợi.
DEFAULT_OPTS = {"tf_prompt": False, "perm": False, "multi_ctx": False,  # 3 công tắc đã thử A/B: đều KHÔNG thắng -> tắt
                "multi_threshold": 0.45,  # 0,5 -> 0,45: +1 câu, không chọn thừa (phương án sai cao nhất 0,378)
                "plookup": 10}  # A/B câu tính: TB 16,9 -> 12,4 s, đúng 37/40 như cũ


class Answerer:
    def __init__(self, retriever, llm, k=6, multi_threshold=0.5, calc_mode="cot"):
        self.r, self.llm, self.k = retriever, llm, k
        self.multi_threshold = multi_threshold
        self.calc_mode = calc_mode
        self.opts = {}  # công tắc thử nghiệm, xem DEFAULT_OPTS
        self.image = None  # ảnh câu hỏi (có sơ đồ) -> đưa thẳng cho mô hình nhìn ở mọi bước

    def _left(self):
        return self.budget - (time.time() - getattr(self, "t_start", time.time()))

    def _cap(self, t):
        """max_time cho một lượt sinh: không vượt t, không vượt thời gian còn lại của câu."""
        return max(3.0, min(t, self._left() - 2))

    def _gen_kw(self):
        # prompt lookup decoding: đoán trước nhiều token bằng cách chép n-gram có sẵn trong prompt (số liệu, tên biến)
        # -> sinh nhanh hơn mà KẾT QUẢ Y HỆT (greedy). Không cần mô hình phụ nên không tốn ngân sách 7B.
        n = self.opts.get("plookup", 0)
        kw = {"prompt_lookup_num_tokens": n} if n else {}
        kw["max_time"] = self._cap(float(os.environ.get("GEN_MAX_TIME", 40)))
        return kw

    # ---- các chiến lược ----
    def _lp_once(self, q, ctx):
        if q["type"] == "tf" and self.opts.get("tf_prompt"):
            user = (f"TÀI LIỆU:\n{ctx}\n\nMỆNH ĐỀ: {q['question'].strip()}\n\n"
                    "Đối chiếu TỪNG chi tiết của mệnh đề với tài liệu: số liệu, đơn vị, tối thiểu/tối đa, "
                    "tăng/giảm, luôn/không, tên giao thức/chuẩn, số lớp, chiều nguyên nhân–kết quả. "
                    "Chỉ cần MỘT chi tiết khác với tài liệu thì mệnh đề là SAI.\n"
                    "A = Đúng, B = Sai. Chỉ trả lời bằng một chữ cái.")
        else:
            user = f"TÀI LIỆU:\n{ctx}\n\n{kind_label(q)}\nCÂU HỎI: {format_question(q)}\n\nChỉ trả lời bằng một chữ cái."
        return self.llm.letter_probs(SYSTEM, user, "Đáp án: ", list(q["options"]), image=self.image)

    def _lp_choice(self, q, ctx):
        probs = self._lp_once(q, ctx)
        if self.opts.get("perm") and q["type"] != "tf" and len(q["options"]) > 2:
            # Hoán vị: đảo ngược thứ tự phương án, hỏi lại, đổi chữ cái về chỗ cũ rồi lấy trung bình.
            # Khử "thiên vị vị trí" (mô hình hay ưu ái A hoặc phương án đầu/cuối).
            keys = list(q["options"])
            rev = list(reversed(keys))
            q2 = {**q, "options": {keys[i]: q["options"][rev[i]] for i in range(len(keys))}}
            p2 = self._lp_once(q2, ctx)
            back = {rev[i]: p2[keys[i]] for i in range(len(keys))}
            probs = {k: (probs[k] + back[k]) / 2 for k in keys}
        return [max(probs, key=probs.get)], probs

    def _opt_ctx(self, q, ctx, v, n=3):
        """Ngữ cảnh RIÊNG cho một phương án: thêm tối đa n đoạn tìm theo (câu hỏi + phương án) chưa có trong ngữ cảnh chung.
        Câu so sánh 2 phương pháp ("CSMA/CA và CSMA/CD...") có phương án nằm ở mục khác hẳn đoạn tìm được cho cả câu."""
        # tìm theo CHÍNH NỘI DUNG phương án (kèm câu hỏi thì truy vấn bị kéo về chủ đề chung của câu)
        extra = [c for c in self.r.search(v, k=4) if c["text"][:200] not in ctx][:n]
        return ctx + ("\n\n" + format_context(extra) if extra else "")

    def _lp_multi(self, q, ctx):
        users = {}
        # ngữ cảnh riêng từng phương án: chỉ cho câu SO SÁNH hai phương pháp (phương án rải ở hai mục khác nhau).
        # A/B bật cho mọi câu chọn nhiều: tụt 6/73 câu -> không bật đại trà.
        use_oc = self.opts.get("opt_ctx")
        if use_oc is None:
            use_oc = re.match(r"\s*(?:câu\s*\d+\s*[.:)]\s*)?so sánh\b", q["question"], re.I) is not None
        for k, v in q["options"].items():
            octx = self._opt_ctx(q, ctx, v) if use_oc else ctx
            allopts = ("Các phương án của câu hỏi: " + "; ".join(f"{a}. {b}" for a, b in q["options"].items()) + "\n"
                       if self.opts.get("multi_ctx") else "")
            users[k] = (f"TÀI LIỆU:\n{octx}\n\nCâu hỏi gốc (có thể có nhiều đáp án đúng): {q['question']}\n"
                        f"{allopts}Xét riêng phương án {k}: \"{v}\"\n"
                        + (STRICT_RULE if self.opts.get("multi_strict") else "")
                        + "Phương án này có phải là một đáp án đúng của câu hỏi không? Trả lời A nếu ĐÚNG, B nếu SAI.")
        if self.opts.get("batch_multi", False):
            # 4 phương án chấm trong MỘT lượt GPU (nhanh hơn ~2–3 lần, kết quả như chấm lần lượt)
            res = self.llm.letter_probs_batch(SYSTEM, list(users.values()), "Trả lời: ", ["A", "B"], image=self.image)
            probs = {k: r["A"] for k, r in zip(users, res)}
        elif self.opts.get("shared_prefix", True):
            # phần tài liệu + câu hỏi giống nhau giữa các phương án -> chạy một lần, mỗi phương án chỉ chạy phần đuôi
            res = self.llm.letter_probs_shared(SYSTEM, list(users.values()), "Trả lời: ", ["A", "B"], image=self.image)
            probs = {k: r["A"] for k, r in zip(users, res)}
        else:
            probs = {k: self.llm.letter_probs(SYSTEM, u, "Trả lời: ", ["A", "B"], image=self.image)["A"]
                     for k, u in users.items()}
        thr = self.opts.get("multi_threshold", self.multi_threshold)
        if self.opts.get("multi_rules", True):
            from multi_rules import adjust
            probs, notes = adjust(q, ctx, probs, thr)
            if notes:
                self.rule_notes = notes
        chosen = sorted(k for k, p in probs.items() if p >= thr)
        if not chosen:
            chosen = [max(probs, key=probs.get)]
        return chosen, probs

    def _pot(self, q, ctx, max_new_tokens=700):
        """Program-of-Thought: mô hình viết Python để tính, ta chạy code trong sandbox,
        rồi đưa kết quả lại cho mô hình chọn đáp án bằng logprob."""
        user = (f"TÀI LIỆU:\n{ctx}\n\nCÂU HỎI: {format_question(q)}\n\n"
                "Đây là câu hỏi cần tính toán. Trả lời NGAY bằng MỘT khối ```python``` (không viết văn bản bên ngoài):\n"
                "- 1–3 dòng comment # đầu tiên: công thức/quy tắc áp dụng (ưu tiên công thức ĐỀ cho; chú ý số bit mỗi ký tự, "
                "hệ số k, đơn vị, phép chia modulo-2 dùng XOR...). Không bàn luận đề đúng hay sai.\n"
                "- Sau đó tính bằng code (biến tên rõ ràng, đổi đơn vị cẩn thận), cuối cùng print() kết quả kèm đơn vị. "
                "Không tự nhẩm kết quả. Không import. Tên biến ASCII không dấu, không dấu cách; số viết kiểu Python "
                "(2e8, 1.5e6 — KHÔNG viết 200.000.000 hay 1,5). In kết quả theo ĐÚNG đơn vị của các phương án.\n"
                "Có sẵn các hàm đã kiểm chứng, DÙNG CHÚNG khi phù hợp thay vì tự viết lại:\n"
                "  crc_remainder('101101', '1011') -> '011'   (phần dư CRC dạng chuỗi bit)\n"
                "  crc_frame('101101', '1011') -> '101101011' (dãy D gửi đi = I nối phần dư)\n"
                "  uart_frame(0xB4, parity='even') -> '0 00101101 0 1' (start, 8 bit LSB trước, parity, stop)\n"
                "  lrc([0x11, 0x03]) -> int                   (LRC Modbus = bù hai của tổng byte)\n"
                "  twos_complement(x, bits=8), ones_complement(x, bits=8)\n"
                "  bit_stuff('0111110', n=5) -> chuỗi bit sau khi nhồi\n"
                "  hamming_distance(a, b), parity_bit(bits, even=True)\n"
                "  manchester_decode('C-T T-C C-T', one_falling=True) -> '101' (mức nửa đầu-nửa sau từng nhịp)\n"
                "  nrz_decode('C T T C') -> '1001';  ami_decode('+ 0 - +') -> '1011'\n"
                "  parity2d_error(['10110','01101',...]) -> 'Hàng r, cột c' (khối đã gồm hàng/cột parity)\n"
                "  CÔNG THỨC THEO GIÁO TRÌNH (các hàm trả về GIÂY / mét / bit/s — đổi sang ms, µs khi in): frame_time(n_byte, bit_mỗi_ký_tự, v); can_frame_bits(n);\n"
                "  interbus_frame_bits(n); asi_cycle_time(n_tớ, gửi_lại); beb_max_wait(i); beb_collision_prob(i);\n"
                "  efficiency(m, n, p); mtbf(n, v, R); eth_opt_efficiency(v, l, n); nyquist_rate(H, X); shannon_rate(H, snr);\n"
                "  prop_time(l); csma_cd_min_bits(l, v); csma_ca_max_len(v); modbus_ascii_chars(n); eth_pad(n); KBIT=1024\n"
                "  parity2d_encode(rows) -> (cột_parity, hàng_parity, bit_góc); manchester_encode('1001', one='falling');\n"
                "  modbus_rtu_time(n, v); segments_total_length(l_đoạn, n_bộ_lặp); profibus_frame_time('SD2', v, n_data);\n"
                "  line_code_rate(f, 4, 5); bit_unstuff(D, 5); poly_bits('x^6+x+1')\n"
                "  Nếu ĐỀ cho sẵn công thức/quy ước khác thì làm theo ĐỀ.\n"
                "  math.*, C_LIGHT = 3e8 m/s" + tool_hint(q))
        fns = tool_fns(q)
        # có hàm dựng sẵn khớp đề -> ghi luôn vào phần code mở sẵn (mô hình hay lờ đi lời nhắc trong prompt, vd b60)
        pre = ("```python\n# Dùng hàm có sẵn: " + "; ".join(fns) + "\n# Công thức: ") if fns else "```python\n# Công thức: "   # mở sẵn khối code -> mô hình viết code ngay, không lan man (trước đây có câu hết 40 s chưa ra code)
        img = self.image   # giữ ảnh: câu tính có hình (bus, sao...) cần nhìn lại hình; tràn VRAM -> lần cuối tự bỏ ảnh
        out = pre + self.llm.generate(SYSTEM, user, max_new_tokens=max_new_tokens, prefix=pre, stop_after_code=True, image=img, **self._gen_kw())
        out, result = self._run_code(out)
        if result.startswith("lỗi") and "```" in out[len(pre):] and self._left() > 12:
            # code lỗi (cú pháp, tên biến...) -> cho mô hình SỬA MỘT LẦN, kèm thông báo lỗi (~3–6 s)
            fix_user = (user + f"\n\nĐOẠN CODE TRƯỚC BỊ LỖI:\n{out}\nLỖI: {result}\n"
                        "Viết lại toàn bộ khối code cho đúng: tên biến ASCII không dấu, không dấu cách; "
                        "số viết kiểu Python (2e8, 1.5e6), không dùng dấu chấm/phẩy ngăn cách hàng nghìn.")
            out2 = pre + self.llm.generate(SYSTEM, fix_user, max_new_tokens=max_new_tokens, prefix=pre, stop_after_code=True, image=img, max_time=self._cap(20))
            out2, result2 = self._run_code(out2)
            if not result2.startswith(("lỗi", "(không")):
                out, result = out2, result2
        if result.startswith("(không") and self._left() > 10:
            # bị ngắt vì lặp vòng / hết giờ mà chưa có code -> thử lại MỘT lần: mở code thẳng, cấm chú thích dài
            pre2 = "```python\n"
            u2 = user + "\n\nCHỈ viết code Python ngắn (tối đa 15 dòng), KHÔNG viết chú thích, KHÔNG giải thích."
            o3 = pre2 + self.llm.generate(SYSTEM, u2, max_new_tokens=350, prefix=pre2, stop_after_code=True,
                                          image=img, max_time=self._cap(20))
            o3, r3 = self._run_code(o3)
            if not r3.startswith(("lỗi", "(không")):
                out, result = o3, r3
        if result.startswith("(không") and self.opts.get("nocode_salvage", True):
            # Không có code nhưng lời giải (chú thích) đã tính ra kết quả cuối "= 64 byte" -> khớp ĐÚNG 1 phương án thì lấy.
            eqs = re.findall(r"=\s*(-?\d[\d.,]*\s*[^\s=,;()\n]*)", out)
            hit = match_option(eqs[-1], q["options"]) if eqs else None
            if hit:
                return [hit], {k: (1.0 if k == hit else 0.0) for k in q["options"]}, out, f"{eqs[-1]} (từ lời giải, không có code)"
        if result.startswith("(không") and self.opts.get("nocode_lp", True):
            # Vẫn không viết được code sau khi thử lại -> thường là câu TRA CỨU bị nhận nhầm là câu tính
            # (vd "tốc độ tối đa của CAN ở 40 m", "khung tối thiểu 802.3 là bao nhiêu byte"): chấm xác suất
            # trên đoạn sách như câu chọn 1, thay vì dựa vào "lời giải" không có code.
            letters, probs = self._lp_choice(q, ctx)
            return letters, probs, out, result + " -> chấm xác suất trên đoạn sách"
        if not result.startswith("(không") and not match_option(result, q["options"]) and self._left() > 12:
            # TỰ SỬA: kết quả không khớp phương án nào (hay gặp: nhân thêm đơn vị vào hàm đã trả GIÂY, tự chế công thức
            # thay vì gọi hàm có sẵn) -> cho mô hình xem lại MỘT lần, kèm kết quả và các phương án
            opts_txt = "; ".join(f"{k}. {v}" for k, v in q["options"].items())
            fb = (user + f"\n\nLỜI GIẢI TRƯỚC:\n{out}\nKẾT QUẢ: {result}\n"
                  f"Kết quả này KHÔNG khớp phương án nào ({opts_txt}). Kiểm tra lại: đơn vị (các hàm có sẵn trả về GIÂY, "
                  "đừng nhân thêm thời gian khe/bit), số liệu đề cho, và GỌI ĐÚNG hàm có sẵn thay vì tự viết công thức. "
                  "Viết lại toàn bộ khối code.")
            o4 = pre + self.llm.generate(SYSTEM, fb, max_new_tokens=max_new_tokens, prefix=pre, stop_after_code=True,
                                         image=img, max_time=self._cap(25))
            o4, r4 = self._run_code(o4)
            if not r4.startswith(("lỗi", "(không")) and match_option(r4, q["options"]):
                out, result = o4, r4
        n_vote = self.opts.get("pot_votes", 0)
        if n_vote:
            # BỎ PHIẾU: thêm n lời giải lấy mẫu (1 lượt GPU), mỗi lời giải chạy code + ghép phương án; lấy đa số.
            votes = Counter()
            first_hit = match_option(result, q["options"])
            if first_hit:
                votes[first_hit] += 1.5   # lời giải tham lam (greedy) nặng hơn một chút -> hoà thì theo nó
            extra = []
            for o in self.llm.generate_n(SYSTEM, user, n=n_vote, max_new_tokens=max_new_tokens, image=self.image):
                o2, r2 = self._run_code(o)
                h = match_option(r2, q["options"])
                extra.append(r2)
                if h:
                    votes[h] += 1
            self.vote_info = {"votes": dict(votes), "results": [result] + extra}
            if votes:
                best, v = votes.most_common(1)[0]
                if v >= 2:   # ít nhất 2 lời giải độc lập đồng ý (hoặc greedy + 1)
                    probs = {k: (1.0 if k == best else 0.0) for k in q["options"]}
                    return [best], probs, out, f"{result} | phiếu: {dict(votes)}"
        user2 = (f"{kind_label(q)}\nCÂU HỎI: {format_question(q)}\n\n"
                 f"LỜI GIẢI:\n{out}\n\nKẾT QUẢ CHẠY CODE: {result}\n\n"
                 "Dựa vào kết quả chạy code (nếu hợp lý), chọn phương án khớp nhất. Chỉ trả lời bằng một chữ cái.")
        hit = match_option(result, q["options"])
        if hit:  # kết quả code khớp đúng 1 phương án -> tin máy tính, KHÔNG cần thêm lượt chấm xác suất (nhanh hơn ~1–2 s)
            return [hit], {k: (1.0 if k == hit else 0.0) for k in q["options"]}, out, result
        probs = self.llm.letter_probs(SYSTEM, user2, "Đáp án: ", list(q["options"]), image=img)
        return [max(probs, key=probs.get)], probs, out, result

    @staticmethod
    def _run_code(out):
        code = re.findall(r"```(?:python)?\s*\n(.*?)```", out, re.S)
        if code:  # bỏ mọi thứ mô hình viết sau khối code (tránh tự bịa "kết quả chạy")
            out = out[: out.find(code[0]) + len(code[0])] + "```"
        return out, (run_sandboxed(repair_code(code[-1])) if code else "(không có code)")

    def _cot(self, q, ctx, max_new_tokens=700):
        fmt = "ĐÁP ÁN: <các chữ cái, cách nhau bởi dấu phẩy>" if q["type"] == "multi" else "ĐÁP ÁN: <một chữ cái>"
        user = (f"TÀI LIỆU:\n{ctx}\n\n{kind_label(q)}\nCÂU HỎI: {format_question(q)}\n\n"
                "Hãy suy luận ngắn gọn từng bước: tìm công thức/dữ kiện liên quan trong tài liệu, "
                "thay số cẩn thận (đổi đơn vị), so sánh với từng phương án. "
                f"Dòng cuối cùng ghi đúng định dạng: {fmt}")
        out = self.llm.generate(SYSTEM, user, max_new_tokens=max_new_tokens, image=self.image, **self._gen_kw())
        letters = parse_letters(out, list(q["options"]))
        return letters, out

    # ---- điều phối ----
    def answer(self, q, strategy="auto", opts=None, image=None):
        """Trả lời; nếu tràn VRAM thì dọn bộ nhớ và thử lại với ít tài liệu hơn (6 -> 3 -> 2).
        image: ảnh gốc của câu hỏi. Chỉ dùng khi câu hỏi có HÌNH (sơ đồ, dạng sóng, bảng...)."""
        import torch
        self.opts = {**DEFAULT_OPTS, **(opts or {})}
        self.t_start = time.time()   # NGÂN SÁCH THỜI GIAN mỗi câu (luật: 90 s/câu, đã tính cả OCR ~6–9 s ở server)
        self.budget = float(os.environ.get("ANSWER_BUDGET", 50))
        if image is None:
            image = book_figure_image(q["question"])
        self.image = image if (image is not None and has_figure(q)) else None
        self.fig_info = {}
        self.vote_info = None
        self.rule_notes = None
        if q["type"] in ("single", "multi") and "Bảng" in q["question"]:
            # TRA BẢNG ĐÁNH DẤU (X / trống) theo "Bảng x.y": đọc thẳng bảng trong kho và lọc bằng code
            from table_solve import table_solve
            t1 = time.time()
            try:
                tr = table_solve(q)
            except Exception as e:  # noqa: BLE001
                print("[table] lỗi:", e, flush=True); tr = None
            if tr:
                hits, why = tr
                return sorted(hits), {"chunks": [], "probs": {k: (1.0 if k in hits else 0.0) for k in q["options"]},
                                      "cot": "tra bảng tất định: " + why, "code_result": why[:200], "fast_path": True,
                                      "seconds": round(time.time() - t1, 3)}
        if q["type"] == "single":
            # ĐƯỜNG NHANH TẤT ĐỊNH (vài ms, không qua mô hình), chỉ nhận khi chắc chắn:
            #  - dạng sóng NRZ/Manchester/AMI: đọc nét sóng bằng xử lý ảnh, so khuôn từng phương án
            #  - khối parity 2 chiều đã có trong chữ OCR: tính bằng code
            t1 = time.time()
            fast = None
            if image is not None and DECODE_RE.search(q["question"]):
                from wavecv import solve_waveform
                try:
                    r = solve_waveform(image, q["question"], q["options"])
                except Exception as e:  # noqa: BLE001
                    print("[wavecv] lỗi:", e, flush=True); r = None
                if r:
                    fast = r
            if fast is None:   # bộ giải tất định chỉ trả lời khi nhận đúng dạng (LRC, parity 2 chiều, dạng sóng đã chép)
                from direct import direct_solve
                res = direct_solve(q)
                hit = match_option(res, q["options"]) if res else None
                if hit:
                    fast = (hit, "giải tất định từ chữ OCR: " + res)
            if fast:
                hit, why = fast
                return [hit], {"chunks": [], "probs": {k: (1.0 if k == hit else 0.0) for k in q["options"]},
                               "cot": why, "code_result": why.split(": ", 1)[-1][:200], "fast_path": True,
                               "seconds": round(time.time() - t1, 3)}
        if (self.image is not None and self.opts.get("fig_transcribe", True)
                and (DECODE_RE.search(q["question"]) or self.opts.get("fig_transcribe_all"))):
            # chỉ CHÉP HÌNH riêng (~10–20 s) cho dạng giải mã / parity mà đường xử lý ảnh chưa giải được
            # (ảnh Meet nhỏ: OCR có thể không chép đủ lưới bit). Câu hình khác dùng dòng 'HÌNH:' của OCR + ảnh
            # -> A/B: m_g1 hết bị cắt giờ, sơ đồ vẫn 8/8, nhanh hơn ~3 s/câu.
            # câu có hình: CHÉP HÌNH chuyên biệt (phóng to) MỘT lần rồi gắn vào đề -> các bước sau đọc dữ kiện dạng chữ
            t1 = time.time()
            fig = self.llm.describe_figure(self.image, q["question"])
            q = dict(q, question=q["question"] + "\nDỮ LIỆU CHÉP TỪ HÌNH (phóng to):\n" + fig)
            self.fig_info = {"figure": fig, "t_figure": round(time.time() - t1, 2)}
        k0 = self.opts.get("k", self.k)
        for k in (k0, 3, 2, 1):
            if k == 1:
                self.image = None   # lần cuối: bỏ ảnh (dữ liệu hình đã chép thành chữ) -> luôn có đáp án, không trả lỗi 500
            try:
                return self._answer(q, strategy, k)
            except (torch.OutOfMemoryError, RuntimeError) as e:
                msg = str(e).lower()
                if not isinstance(e, torch.OutOfMemoryError) and "memory" not in msg and "cublas" not in msg:
                    raise
                import traceback
                fr = [f"{f.name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__) if "site-packages" not in f.filename]
                print(f"[answer] tràn VRAM với k={k} (ảnh={self.image is not None}, "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB đỉnh) tại {' > '.join(fr[-4:])} | "
                      f"{q['question'][:60]!r}", flush=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            finally:
                torch.cuda.empty_cache()
        raise RuntimeError("Không đủ VRAM để trả lời câu này")

    def _answer(self, q, strategy, k):
        t0 = time.time()
        from retriever import query_for
        chunks = self.r.search(query_for(q), k=k)
        ctx = format_context(chunks)
        info = {"chunks": [c["id"] for c in chunks], "t_retrieve": round(time.time() - t0, 2)}
        calc = strategy == "auto" and q["type"] == "single" and is_calc(q)
        if (calc and not DECODE_RE.search(q["question"]) and self.opts.get("digit_opts", True)
                and sum(bool(re.search(r"\d", str(v))) for v in q["options"].values()) <= 1):
            # Tối đa 1 phương án có chữ số -> đáp án không phải là một con số: câu TRA CỨU có nhiều số trong đề
            # (vd "DIN 19 244 ... 7 bit phần dư R, bit còn lại là gì") -> chấm xác suất trên sách, không viết code.
            calc = False
        if q["type"] == "single" and (self.fig_info or DECODE_RE.search(q["question"]) or re.search(r"\bCRC\b", q["question"])):
            # GIẢI TẤT ĐỊNH: dạng sóng / khối parity đã chép thành chữ -> code tự chuyển mức thành bit, không qua mô hình
            from direct import direct_solve
            res = direct_solve(q)
            hit = match_option(res, q["options"]) if res else None
            if hit:
                info.update(self.fig_info)
                info.update(probs={k: (1.0 if k == hit else 0.0) for k in q["options"]}, code_result=res,
                            cot="(giải tất định từ dữ liệu chép hình: " + res + ")", seconds=round(time.time() - t0, 2))
                return [hit], info
        if self.fig_info:
            info.update(self.fig_info)
            if q["type"] == "single" and DECODE_RE.search(q["question"]):
                calc = True    # giải mã dạng sóng / tìm bit lỗi -> viết code gọi công cụ giải mã, không nhẩm
        if self.image is not None and q["type"] == "single" and not calc and strategy == "auto":
            strategy = "cot"   # câu có hình nhưng không phải tính số/giải mã -> suy luận từng bước
        if calc and self.calc_mode == "pot":
            letters, info["probs"], info["cot"], info["code_result"] = self._pot(q, ctx)
        elif strategy == "cot" or (calc and self.calc_mode == "cot"):
            letters, out = self._cot(q, ctx)
            info["cot"] = out
            if not letters:  # không parse được -> quay về logprob
                letters, info["probs"] = self._lp_choice(q, ctx)
        elif q["type"] == "multi":
            letters, info["probs"] = self._lp_multi(q, ctx)
        else:
            letters, info["probs"] = self._lp_choice(q, ctx)
        info["seconds"] = round(time.time() - t0, 2)
        return letters, info
