"""Bọc mô hình ngôn ngữ (≤ 7B) chạy cục bộ bằng HuggingFace Transformers.

Hỗ trợ cả mô hình chỉ-chữ (Qwen3-4B) lẫn mô hình thị giác-ngôn ngữ (Qwen3-VL-4B). Với VLM, CÙNG MỘT mô hình
vừa đọc ảnh câu hỏi (OCR) vừa trả lời -> chỉ tính tham số một lần trong ngân sách 7B của pipeline.

Ba thao tác:
  * letter_probs(): 1 lượt forward, đọc xác suất token kế tiếp cho từng nhãn (A/B/C/D)
                    -> nhanh, ổn định, không cần sinh văn bản.
  * generate():     sinh lời giải / code rồi trích đáp án -> cho câu tính toán.
  * read_image():   (chỉ VLM) chép lại câu hỏi trắc nghiệm trong ảnh thành văn bản.
"""
import math
import os
import re

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # giảm phân mảnh VRAM

import torch  # noqa: E402

# Mặc định: Qwen3-VL-4B (4,44B) — vừa đọc ảnh câu hỏi vừa trả lời; tổng pipeline 5,58B ≤ 7B.
# Bản chỉ-chữ Qwen/Qwen3-4B-Instruct-2507 nhỉnh hơn ~3% trên câu chữ nhưng không đọc được ảnh.
DEFAULT_MODEL = os.environ.get("RAG_LLM", "Qwen/Qwen3-VL-4B-Instruct")

OCR_PROMPT = (
    "Ảnh chứa một câu hỏi trắc nghiệm tiếng Việt về mạng truyền thông công nghiệp. "
    "Hãy chép lại CHÍNH XÁC nguyên văn (giữ dấu tiếng Việt, ký hiệu, số liệu, đơn vị, chỉ số trên/dưới viết dạng 10^-2), "
    "theo đúng định dạng sau và không thêm gì khác:\n"
    "Câu 1. (<Chọn 1 đáp án | Chọn nhiều đáp án | Đúng/sai>) <nội dung câu hỏi>\n"
    "A. <phương án A>\nB. <phương án B>\nC. <phương án C>\nD. <phương án D>\n"
    "Nếu ảnh không ghi dạng câu, đoán theo nội dung (có 'những ... nào' thường là chọn nhiều). "
    "Câu Đúng/Sai thì ghi A. Đúng và B. Sai.\n"
    "NẾU ảnh có hình vẽ / sơ đồ / bảng / đồ thị / dạng sóng: chèn ngay SAU dòng câu hỏi và TRƯỚC phương án A "
    "một dòng bắt đầu bằng 'HÌNH:' mô tả ĐẦY ĐỦ mọi dữ kiện trong hình: tên/nhãn các khối, mọi con số kèm đơn vị và "
    "chúng gắn với đoạn/khối nào, cách các khối nối với nhau; bảng thì chép từng hàng; "
    "dạng sóng tín hiệu thì ghi mức (cao/thấp) ở NỬA ĐẦU và NỬA SAU của TỪNG nhịp bit theo thứ tự."
)


class LLM:
    def __init__(self, name=DEFAULT_MODEL, device="cuda"):
        # Trên GPU không có nhân flash-attention (vd RTX 50xx với torch cu128), attention kiểu GQA của transformers
        # rơi về nhân "math" dựng nguyên ma trận n x n: ~4,5 GB và ~4 s cho 3.900 token -> tràn VRAM 16 GB.
        # Nhân bản K/V (không dùng GQA) để PyTorch chọn nhân memory-efficient: ~0,3 GB, nhanh ~4 lần.
        if os.environ.get("ATTN_NO_GQA", "1") == "1":
            import transformers.integrations.sdpa_attention as _sdpa
            _sdpa.use_gqa_in_sdpa = lambda *a, **k: False
            print("[llm] attention: tắt GQA trong SDPA -> dùng nhân memory-efficient", flush=True)
        self.name = name
        self.is_vlm = "-VL-" in name or name.endswith("-VL")
        # use_kernels=False: không cho transformers tự tải "hub kernels" từ Internet (vi phạm offline,
        # và lỗi trên Windows vì thiếu triton)
        kw = dict(dtype=torch.bfloat16, device_map=device, use_kernels=False)
        if self.is_vlm:
            from transformers import AutoModelForImageTextToText, AutoProcessor
            self.proc = AutoProcessor.from_pretrained(name)
            self.tok = self.proc.tokenizer
            self.model = AutoModelForImageTextToText.from_pretrained(name, **kw)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.proc = None
            self.tok = AutoTokenizer.from_pretrained(name)
            self.model = AutoModelForCausalLM.from_pretrained(name, **kw)
        self.model.eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())
        print(f"[llm] {name}: {self.n_params/1e9:.2f}B tham số" + (" (VLM: đọc được ảnh)" if self.is_vlm else ""))

    # ---------- dựng prompt ----------
    def _inputs(self, system, user, prefix="", image=None):
        if self.is_vlm:
            content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": user}]
            msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": content}]
            text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix
            if image is not None:
                return self.proc(text=[text], images=[image], return_tensors="pt").to(self.model.device)
            return self.proc(text=[text], return_tensors="pt").to(self.model.device)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        kw = {"enable_thinking": False} if "Qwen3" in self.name and "Thinking" not in self.name else {}
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw) + prefix
        return self.tok(text, return_tensors="pt").to(self.model.device)

    @torch.inference_mode()
    def letter_probs(self, system, user, prefix, labels, image=None):
        """Xác suất chuẩn hoá cho từng nhãn, dựa trên token đầu tiên của nhãn. image: ảnh sơ đồ đi kèm câu hỏi."""
        ids = self._inputs(system, user, prefix, image=image)
        logits = self.model(**ids, logits_to_keep=1, use_cache=False).logits[0, -1].float()   # chỉ tính vị trí cuối: đỡ ~1,5–3 GB VRAM
        logp = torch.log_softmax(logits, -1)
        out = {}
        for lab in labels:
            cands = {self.tok.encode(v, add_special_tokens=False)[0] for v in (lab, " " + lab)}
            out[lab] = torch.logsumexp(torch.stack([logp[c] for c in cands]), 0).item()
        m = max(out.values())
        z = sum(torch.exp(torch.tensor(v - m)).item() for v in out.values())
        return {k: float(torch.exp(torch.tensor(v - m)).item() / z) for k, v in out.items()}

    @torch.inference_mode()
    def letter_probs_shared(self, system, users, prefix, labels, image=None, min_shared=256):
        """Như gọi letter_probs cho TỪNG prompt, nhưng phần đầu GIỐNG NHAU (tài liệu + câu hỏi, ~3.000 token) chỉ chạy
        MỘT lần rồi giữ lại bộ nhớ đệm K/V; mỗi prompt chỉ chạy thêm phần đuôi riêng (~40 token).
        Câu chọn nhiều: 4 lượt đầy đủ (~2,1 s) -> 1 lượt + 4 đuôi ngắn (~0,7 s). Cùng dãy token như cách cũ.
        Có ảnh, hoặc phần chung quá ngắn (ngữ cảnh riêng từng phương án) -> quay về cách cũ."""
        if image is not None or len(users) < 2:
            return [self.letter_probs(system, u, prefix, labels, image=image) for u in users]
        seqs = [self._inputs(system, u, prefix)["input_ids"] for u in users]
        n = min(s.shape[1] for s in seqs)
        same = torch.stack([s[0, :n] == seqs[0][0, :n] for s in seqs[1:]]).all(0)
        diff = (~same).nonzero()
        L = min(int(diff[0]) if len(diff) else n, n - 1)   # luôn chừa >= 1 token đuôi cho mỗi prompt
        if L < min_shared:
            return [self.letter_probs(system, u, prefix, labels) for u in users]
        # Qwen3-VL nhớ độ lệch vị trí (rope_deltas) của ẢNH GẦN NHẤT và áp vào mọi lượt chạy tiếp có bộ nhớ đệm.
        # Prompt ở đây chỉ có chữ -> phải xoá, nếu không sau một câu ảnh mọi câu chọn nhiều sẽ bị lệch vị trí (chọn cả 4).
        for mod in self.model.modules():
            if getattr(mod, "rope_deltas", None) is not None:
                mod.rope_deltas = None
        cache = self.model(input_ids=seqs[0][:, :L], use_cache=True).past_key_values
        lab_ids = {lab: sorted({self.tok.encode(v, add_special_tokens=False)[0] for v in (lab, " " + lab)}) for lab in labels}
        res = []
        for s in seqs:
            out = self.model(input_ids=s[:, L:], past_key_values=cache, use_cache=True)
            logp = torch.log_softmax(out.logits[0, -1].float(), -1)
            cache = out.past_key_values
            cache.crop(L - s.shape[1])                     # (số âm = bỏ bấy nhiêu token cuối) bỏ phần đuôi vừa thêm, giữ nguyên phần chung cho prompt kế
            sc = {lab: torch.logsumexp(logp[c], 0).item() for lab, c in lab_ids.items()}
            m = max(sc.values())
            z = sum(math.exp(v - m) for v in sc.values())
            res.append({k: math.exp(v - m) / z for k, v in sc.items()})
        del cache
        return res

    @torch.inference_mode()
    def letter_probs_batch(self, system, users, prefix, labels, image=None):
        """Như letter_probs nhưng cho NHIỀU prompt trong MỘT lượt chạy GPU (đệm trái).
        Dùng cho câu nhiều đáp án: 4 phương án -> 1 lượt thay vì 4 lượt."""
        texts, imgs = [], []
        for u in users:
            if self.is_vlm:
                content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": u}]
                msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
                texts.append(self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix)
                if image is not None:
                    imgs.append(image)
            else:
                msgs = [{"role": "system", "content": system}, {"role": "user", "content": u}]
                kw = {"enable_thinking": False} if "Qwen3" in self.name and "Thinking" not in self.name else {}
                texts.append(self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw) + prefix)
        self.tok.padding_side = "left"
        if self.is_vlm:
            ids = self.proc(text=texts, images=imgs or None, return_tensors="pt", padding=True).to(self.model.device)
        else:
            ids = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
        logp = torch.log_softmax(self.model(**ids, logits_to_keep=1, use_cache=False).logits[:, -1].float(), -1)
        res = []
        for row in logp:
            out = {}
            for lab in labels:
                cands = {self.tok.encode(v, add_special_tokens=False)[0] for v in (lab, " " + lab)}
                out[lab] = torch.logsumexp(torch.stack([row[c] for c in cands]), 0).item()
            m = max(out.values())
            z = sum(math.exp(v - m) for v in out.values())
            res.append({k: math.exp(v - m) / z for k, v in out.items()})
        return res

    @torch.inference_mode()
    def generate(self, system, user, max_new_tokens=1024, prefix="", stop_after_code=False, image=None, **gen_kw):
        from transformers import StoppingCriteria, StoppingCriteriaList
        ids = self._inputs(system, user, prefix, image=image)
        n0 = ids["input_ids"].shape[1]
        tok = self.tok

        class CodeDone(StoppingCriteria):
            """Dừng sinh ngay khi khối ```python ... ``` đầu tiên đóng lại."""
            def __call__(self, input_ids, scores, **kw):
                tail = tok.decode(input_ids[0, n0:][-12:])
                if "```" not in tail:
                    return False
                s = prefix + tok.decode(input_ids[0, n0:])
                return bool(re.search(r"```python.*?```", s, re.S))

        class Looping(StoppingCriteria):
            """Mô hình lặp vòng (cùng một đoạn ~60 ký tự xuất hiện >= 3 lần trong 600 ký tự cuối) -> dừng ngay, khỏi phí 40 s."""
            def __call__(self, input_ids, scores, **kw):
                n = input_ids.shape[1] - n0
                if n < 120 or n % 16:
                    return False
                s = tok.decode(input_ids[0, n0:][-200:])
                tail = s[-60:]
                return len(tail.strip()) > 30 and s.count(tail) >= 3

        class TooMuchComment(StoppingCriteria):
            """Mô hình 'tranh luận' trong chú thích (# ...) quá 600 ký tự mà chưa viết code -> dừng, tầng trên thử lại kiểu chỉ-code."""
            def __call__(self, input_ids, scores, **kw):
                n = input_ids.shape[1] - n0
                if n < 150 or n % 24:
                    return False
                s = prefix + tok.decode(input_ids[0, n0:])
                return sum(len(l) for l in s.split("\n") if l.lstrip().startswith("#")) > 600

        stops = StoppingCriteriaList([CodeDone(), Looping(), TooMuchComment()] if stop_after_code else [Looping()])
        # max_time: chặn cứng thời gian sinh (mặc định 40 s) -> không câu nào kẹt GPU hàng phút, chặn cả hàng đợi.
        # Hết giờ thì trả về phần đã sinh; tầng trên tự quay về chấm xác suất (logprob) nếu không có code/đáp án.
        gen_kw.setdefault("max_time", float(os.environ.get("GEN_MAX_TIME", 40)))
        out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                  temperature=None, top_p=None, top_k=None, stopping_criteria=stops, **gen_kw)
        return self.tok.decode(out[0, n0:], skip_special_tokens=True)

    @torch.inference_mode()
    def generate_n(self, system, user, n=3, max_new_tokens=700, temperature=0.7, stop_after_code=True, image=None, seed=0):
        """Sinh n lời giải KHÁC NHAU trong MỘT lượt GPU (lấy mẫu, cố định seed -> chạy lại ra y hệt).
        Dùng cho bỏ phiếu nhiều chương trình ở câu tính toán (self-consistency)."""
        from transformers import StoppingCriteria, StoppingCriteriaList
        ids = self._inputs(system, user, "", image=image)
        n0 = ids["input_ids"].shape[1]
        tok = self.tok

        class CodeDoneEach(StoppingCriteria):
            """Mỗi chuỗi dừng riêng khi khối ```python ... ``` đầu tiên của nó đóng lại."""
            def __call__(self, input_ids, scores, **kw):
                done = []
                for row in input_ids:
                    tail = tok.decode(row[n0:][-12:])
                    done.append("```" in tail and bool(re.search(r"```python.*?```", tok.decode(row[n0:]), re.S)))
                return torch.tensor(done, device=input_ids.device)

        torch.manual_seed(seed)
        out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                                  top_p=0.95, top_k=50, num_return_sequences=n,
                                  stopping_criteria=StoppingCriteriaList([CodeDoneEach()]) if stop_after_code else None,
                                  max_time=float(os.environ.get("GEN_MAX_TIME", 40)))
        return [self.tok.decode(o[n0:], skip_special_tokens=True) for o in out]

    def describe_figure(self, image, question):
        """CHÉP DỮ KIỆN HÌNH có cấu trúc (tách 'nhìn' khỏi 'tính'): ảnh phóng to x2, mô hình chỉ chép, không suy luận.
        Kết quả (mức từng nửa nhịp / từng hàng bit / khối + số liệu) được code + công cụ giải mã xử lý tiếp."""
        from PIL import Image
        img = image.convert("RGB")
        f = min(2.0, 2400 / max(img.size))
        if f > 1.05:
            img = img.resize((round(img.width * f), round(img.height * f)), Image.LANCZOS)
        prompt = (f"Câu hỏi đi kèm hình: {question}\n\n"
                  "Nhiệm vụ: CHỈ CHÉP dữ kiện trong HÌNH, không giải, không chọn đáp án. Quy ước:\n"
                  "- Dạng sóng tín hiệu số: đếm số nhịp bit theo vạch chia/nhãn, rồi với TỪNG nhịp (trái sang phải) ghi mức ở "
                  "NỬA ĐẦU và NỬA SAU: 'nhịp 1: C-T' (C = cao, T = thấp, Z = mức giữa/0 nếu tín hiệu có 3 mức). "
                  "Cuối cùng ghi một dòng 'MỨC: C-T C-C ...' gồm tất cả nhịp.\n"
                  "- Bảng/lưới bit: chép TỪNG hàng: 'hàng 1: 1 0 1 1 0', ghi rõ hàng/cột nào là parity nếu hình có ghi.\n"
                  "- Sơ đồ mạng/khối: liệt kê từng khối (nhãn), các đoạn nối và MỌI con số kèm đơn vị, gắn với đoạn/khối nào.\n"
                  "- Bảng số liệu: chép thành bảng markdown.\n"
                  "Kiểm tra lại số nhịp/số hàng khớp với câu hỏi trước khi kết thúc.")
        return self.generate("Bạn là công cụ chép dữ liệu từ hình kỹ thuật, cực kỳ cẩn thận từng chi tiết.", prompt,
                             max_new_tokens=600, image=img, max_time=float(os.environ.get("FIG_MAX_TIME", 20))).strip()

    def read_image(self, image):
        """OCR câu hỏi từ ảnh (PIL.Image). Thu nhỏ ảnh quá lớn để nhanh và đỡ tốn VRAM."""
        if not self.is_vlm:
            raise RuntimeError("Mô hình hiện tại không đọc được ảnh; hãy dùng bản VL (RAG_LLM=Qwen/Qwen3-VL-4B-Instruct).")
        from PIL import Image
        image = image.convert("RGB")
        if max(image.size) > 1600:
            image.thumbnail((1600, 1600))
        elif max(image.size) < 1200:
            # ảnh chụp màn hình nhỏ: chữ chỉ cao ~10–14 px -> đọc nhầm dấu ("trường"->"truyền").
            # Phóng to (tối đa x3) để mỗi chữ chiếm nhiều ô ảnh hơn trong bộ mã hoá thị giác.
            f = min(3.0, 1400 / max(image.size))
            image = image.resize((round(image.width * f), round(image.height * f)), Image.LANCZOS)
        # 1500 token ≈ 10 câu hỏi: ảnh chụp nhiều câu không bị cắt cụt các câu cuối
        # trần thời gian đọc ảnh (bình thường 6–9 s/câu): cùng ngân sách trả lời 50 s vẫn dưới 90 s của luật thi
        return self.generate("Bạn là công cụ OCR chính xác.", OCR_PROMPT, max_new_tokens=1500, image=image,
                             max_time=float(os.environ.get("READ_MAX_TIME", 25))).strip()
