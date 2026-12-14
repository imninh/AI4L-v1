"""Bộ thử khó có hình từ giáo trình: data/test_hard/q*.png + gold.json + DAP_AN.md"""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
D = Path(__file__).resolve().parents[1] / "data" / "test_hard"
F = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
W = 1000
Q = [
 ("2.22","single","Tính toán","Theo quy ước Manchester-II trong hình, khi truyền dãy bit \"10\", hai sườn xung ở GIỮA mỗi chu kỳ bit lần lượt là:",["Sườn xuống, rồi sườn lên","Sườn lên, rồi sườn xuống","Hai sườn xuống","Hai sườn lên"],["A"],"Manchester-II: 1 = sườn xuống, 0 = sườn lên giữa chu kỳ bit"),
 ("2.21","single","Tính toán","Với mã hóa RZ như trong hình và tốc độ truyền 1 Mbit/s, độ rộng xung mức cao biểu diễn một bit 1 là:",["1 µs","0,5 µs","0,25 µs","2 µs"],["B"],"RZ: bit 1 mức cao trong nửa chu kỳ bit; T = 1 µs → 0,5 µs"),
 ("2.4","single","Tính toán","Dãy bit trong hình được truyền với tốc độ 9600 bit/s. Thời gian truyền hết dãy bit này xấp xỉ:",["8,33 µs","0,104 ms","0,833 ms","1,2 ms"],["C"],"8 bit / 9600 bit/s = 0,833 ms"),
 ("2.28","tf","Lý thuyết","Theo hình, một mức điện áp +10 V trên đường dẫn tín hiệu RS-232 biểu diễn trạng thái logic 1.",["Đúng","Sai"],["B"],"RS-232: +3…+15 V là logic 0; −3…−15 V là logic 1"),
 ("2.31","single","Đọc hình","Theo hình quy định trạng thái logic RS-485, bên nhận coi khoảng điện áp nào là khu vực quá độ (không xác định)?",["Từ −0,2 V tới +0,2 V","Từ −1,5 V tới +1,5 V","Từ −5 V tới +5 V","Từ −6 V tới +6 V"],["A"],"Ngưỡng bên nhận ±0,2 V (±1,5 V là của bên phát)"),
 ("2.33","single","Đọc đồ thị","Theo đồ thị trong hình, ở tốc độ truyền 10 Mbit/s chiều dài dây dẫn tối đa xấp xỉ:",["1200 m","300 m","30 m","12 m"],["D"],"Đường đồ thị giảm tới ~12 m tại 10M bit/s"),
 ("2.40","multi","Đọc hình","Theo hình so sánh TCP/IP với OSI, những giao thức nào thuộc Lớp Internet của TCP/IP?",["IP","ARP","UDP","ICMP"],["A","B","D"],"Lớp Internet: ICMP, IP, ARP, RARP; UDP thuộc lớp vận chuyển"),
 ("2.38","tf","Lý thuyết","Theo hình, giữa các lớp cùng cấp của bên gửi và bên nhận chỉ có quan hệ giao tiếp logic, còn dữ liệu thực sự được chuyển xuống tới lớp vật lý rồi đi qua môi trường truyền thông.",["Đúng","Sai"],["A"],"Mũi tên nét liền = đường đi dữ liệu; nét đứt = giao tiếp logic"),
 ("4.4","single","Tính toán","Theo cấu trúc ký tự UART trong hình (parity chẵn), dãy 11 bit truyền đi theo thứ tự thời gian cho byte 3AH là:",["0 00111010 0 1","0 01011100 0 1","0 01011100 1 1","1 01011100 0 0"],["B"],"3AH = 00111010, LSB trước → 01011100; có 4 bit 1 → parity chẵn = 0"),
 ("4.10","single","Tính toán","Theo khung thông báo Modbus ASCII trong hình, một thông báo mang 4 byte dữ liệu có tổng cộng bao nhiêu ký tự?",["13","17","11","21"],["B"],"1 + 2 + 2 + 8 (4 byte × 2 ký tự) + 2 + 2 = 17"),
 ("4.11","single","Tính toán","Theo khung thông báo Modbus RTU trong hình, một thông báo mang 4 byte dữ liệu (không kể khoảng lặng khởi đầu/kết thúc) dài bao nhiêu bit?",["48 bit","80 bit","64 bit","72 bit"],["C"],"8 + 8 + 32 + 16 = 64 bit"),
 ("4.21","single","Tính toán","Theo cấu trúc khung MAC trong hình (địa chỉ 6 byte), một khung chỉ mang 30 byte dữ liệu thì chiều dài tính từ Địa chỉ đích tới hết FCS là:",["48 byte","56 byte","72 byte","64 byte"],["D"],"Dữ liệu tối thiểu 46 byte (thêm PAD 16): 6 + 6 + 2 + 46 + 4 = 64"),
 ("4.22","single","Đọc đồ thị","Theo đồ thị trong hình, khi 256 trạm đồng thời muốn gửi, hiệu suất đường truyền với khung 64 byte xấp xỉ:",["0,9","0,6","0,4","0,1"],["C"],"Đường khung 64 byte ≈ 0,37–0,4 tại 256 trạm"),
 ("4.16","single","Tính toán","Theo cấu trúc bức điện Foundation Fieldbus trong hình, độ dài tối đa của FAS PDU (tính bằng byte) là:",["255","256","273","251"],["B"],"FMS PDU tối đa 255 + FAS PCI 1 byte = 256 (hình ghi 5..256)"),
 ("2.17","tf","Lý thuyết","Trong Token Bus như hình, thứ tự chuyển token theo vòng logic không nhất thiết trùng với thứ tự vị trí vật lý của các trạm trên đường dẫn.",["Đúng","Sai"],["A"],"Token Bus: vòng logic (1→2→6→5→4→3) khác vị trí vật lý"),
 ("2.19","single","Lý thuyết","Theo hình minh họa CSMA/CD, sau khi phát hiện xung đột, các trạm A và C sẽ:",["Tiếp tục gửi hết bức điện rồi mới dừng","Hủy bỏ bức điện, chờ một thời gian ngẫu nhiên rồi gửi lại","Chuyển quyền gửi cho trạm B","Chờ token rồi gửi lại"],["B"],"Chú thích trong hình"),
 ("2.16","single","Tính toán","Trong chu kỳ TDMA như hình, có N = 10 trạm, mỗi trạm được 0,5 ms, phần \"Theo yêu cầu\" dài 2 ms. Chu kỳ bus là:",["5 ms","7 ms","2,5 ms","12 ms"],["B"],"10 × 0,5 + 2 = 7 ms"),
 ("2.14","multi","Lý thuyết","Theo hình phương pháp chủ/tớ, những nhận định nào là đúng?",["Mọi trao đổi dữ liệu đều đi qua trạm chủ","Trạm tớ có thể tự gửi dữ liệu khi đường truyền rảnh","Trạm chủ hỏi tuần tự từng trạm tớ","Đây là phương pháp kiểm soát truy nhập phân tán"],["A","C"],"Chủ/tớ: kiểm soát tập trung, tớ chỉ gửi khi được hỏi"),
 ("3.6","single","Đọc đồ thị","Theo đồ thị suy giảm đường truyền trong hình, nhận định nào đúng?",["Suy giảm của cả hai loại cáp đều tăng theo tần số","Cáp đồng trục luôn suy giảm lớn hơn STP","Suy giảm không phụ thuộc tần số","Ở 1 MHz, STP suy giảm hơn 50 dB/100 m"],["A"],"Cả hai đường đều đi lên; STP nằm trên Coax"),
 ("4.9","tf","Lý thuyết","Theo hình chu trình yêu cầu–đáp ứng Modbus, thông báo đáp ứng từ slave không chứa địa chỉ thiết bị và mã hàm như thông báo yêu cầu.",["Đúng","Sai"],["B"],"Cả hai thông báo đều có: địa chỉ thiết bị, mã hàm, dữ liệu, kiểm soát lỗi"),
]
LABEL = {"single": "Chọn 1 đáp án", "multi": "Chọn nhiều đáp án", "tf": "Đúng/sai"}
def wrap(d, t, y):
    line = ""
    for w in t.split():
        s = (line + " " + w).strip()
        if d.textlength(s, font=F) > W - 60: d.text((30, y), line, fill="black", font=F); y += 30; line = w
        else: line = s
    d.text((30, y), line, fill="black", font=F); return y + 34
gold, md = {}, ["| Ảnh | Hình | Dạng | Loại | Đáp án | Giải thích |", "|---|---|---|---|---|---|"]
for i, (fig, typ, kind, q, opts, ans, why) in enumerate(Q, 1):
    f = Image.open(D / "fig" / f"h{fig}.png").convert("RGB")
    if f.width > W - 60: f = f.resize((W - 60, round(f.height * (W - 60) / f.width)))
    if f.height > 700: f = f.resize((round(f.width * 700 / f.height), 700))
    img = Image.new("RGB", (W, 1800), "white"); d = ImageDraw.Draw(img)
    y = wrap(d, f"Câu {i}. ({LABEL[typ]}) {q}", 25) + 5
    img.paste(f, ((W - f.width) // 2, y)); y += f.height + 12
    for k, v in zip("ABCD", opts): y = wrap(d, f"{k}. {v}", y)
    name = f"q{i:02d}"
    img.crop((0, 0, W, y + 20)).save(D / f"{name}.png"); gold[name] = ans
    md.append(f"| {name} | Hình {fig} | {LABEL[typ]} | {kind} | **{', '.join(ans)}** | {why} |")
(D / "gold.json").write_text(json.dumps(gold, ensure_ascii=False, indent=1), encoding="utf8")
(D / "DAP_AN.md").write_text("# Đáp án bộ thử có hình (20 câu)\n\n" + "\n".join(md) + "\n", encoding="utf8")
print(len(gold))
