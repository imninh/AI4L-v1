"""Đo độ chính xác trên bộ câu mẫu (+ bộ dev tự soạn), có tuỳ chọn xáo trộn phương án.

python src/evaluate.py --set sample|dev|all --strategy auto|lp|cot --k 6 --shuffle 1 --tag tên_lần_chạy
Kết quả ghi vào results/<tag>.json để so sánh giữa các cấu hình.
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from answer import Answerer, is_calc  # noqa: E402
from llm import LLM  # noqa: E402
from retriever import Retriever  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_set(name):
    qs = []
    if name in ("sample", "all"):
        sample = json.loads((ROOT / "data/sample_questions.json").read_text(encoding="utf8"))
        ans = json.loads((ROOT / "data/sample_answers.json").read_text(encoding="utf8"))
        for q in sample:
            q["answer"] = ans[q["id"]]["answer"]
        qs += sample
    if name in ("dev", "all"):
        qs += json.loads((ROOT / "data/dev_extra.json").read_text(encoding="utf8"))
    return qs


def shuffle_options(q, rng):
    """Xáo thứ tự phương án (trừ câu Đúng/Sai) và ánh xạ lại đáp án."""
    if q["type"] == "tf" or len(q["options"]) < 3:
        return q
    keys = list(q["options"])
    vals = [q["options"][k] for k in keys]
    perm = list(range(len(vals)))
    rng.shuffle(perm)
    new_opts = {keys[i]: vals[perm[i]] for i in range(len(vals))}
    old_to_new = {keys[perm[i]]: keys[i] for i in range(len(vals))}
    return {**q, "options": new_opts, "answer": sorted(old_to_new[a] for a in q["answer"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="all")
    ap.add_argument("--strategy", default="auto")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--shuffle", type=int, default=1, help="số lần xáo trộn (1 = giữ nguyên + 0 lần xáo)")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--model", default=None)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--calc-mode", default="pot")
    ap.add_argument("--ids", default="", help="chỉ chạy các id này, cách nhau dấu phẩy")
    ap.add_argument("--images", action="store_true", help="đọc câu hỏi từ data/test_images/<id>.png (cần VLM)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    qs = load_set(args.set)
    if args.ids:
        keep = set(args.ids.split(","))
        qs = [q for q in qs if q["id"] in keep]
    retr = Retriever(use_rerank=not args.no_rerank)
    llm = LLM(args.model) if args.model else LLM()
    ans = Answerer(retr, llm, k=args.k, multi_threshold=args.threshold, calc_mode=args.calc_mode)

    rng = random.Random(0)
    rows, by_type = [], defaultdict(lambda: [0, 0])
    t0 = time.time()
    for rep in range(args.shuffle):
        for q in qs:
            qq = q if rep == 0 else shuffle_options(q, rng)
            label = "calc" if qq["type"] == "calc" else None
            if label:  # đề thật không có nhãn "tính toán" -> hệ thống phải tự nhận ra
                qq = {**qq, "type": "single"}
            if args.k == 0:
                ans.r.search = lambda *a, **kw: []
            ocr = None
            img_path = ROOT / "data" / "test_images" / f"{qq['id']}.png"
            if args.images and rep == 0:
                if not img_path.exists():
                    continue
                from difflib import SequenceMatcher
                from PIL import Image
                from parse_questions import parse_text
                t_ocr = time.time()
                text = llm.read_image(Image.open(img_path))
                parsed = parse_text(text.splitlines())
                ref = qq["question"] + " " + " ".join(qq["options"].values())
                got = (parsed[0]["question"] + " " + " ".join(parsed[0]["options"].values())) if parsed else text
                ocr = {"text": text, "sim": round(SequenceMatcher(None, ref, got).ratio(), 3),
                       "type_ok": bool(parsed) and parsed[0]["type"] == qq["type"], "sec": round(time.time() - t_ocr, 1)}
                if parsed and len(parsed[0]["options"]) >= 2:
                    qq = {**qq, "question": parsed[0]["question"], "options": parsed[0]["options"],
                          "type": parsed[0]["type"]}
            pred, info = ans.answer(qq, strategy=args.strategy)
            if ocr:
                info["ocr"] = ocr
                info["seconds"] = round(info["seconds"] + ocr["sec"], 2)
            ok = pred == sorted(qq["answer"])
            t = label or qq["type"]
            info["routed_cot"] = "cot" in info
            by_type[t][0] += ok
            by_type[t][1] += 1
            rows.append({"id": qq["id"], "rep": rep, "type": qq["type"], "pred": pred, "gold": qq["answer"],
                         "ok": ok, **info})
            mark = "✓" if ok else "✗"
            extra = f"  OCR sim={ocr['sim']} type_ok={ocr['type_ok']} ({ocr['sec']}s)" if ocr else ""
            print(f"{mark} {qq['id']:>4} [{t:6}] pred={','.join(pred):7} gold={','.join(qq['answer']):7} "
                  f"{info['seconds']:5.1f}s{extra}", flush=True)
    n_ok = sum(r["ok"] for r in rows)
    summary = {
        "tag": args.tag, "model": llm.name, "params_b": round(llm.n_params / 1e9, 2), "k": args.k,
        "strategy": args.strategy, "calc_mode": args.calc_mode, "rerank": not args.no_rerank, "set": args.set, "shuffle": args.shuffle,
        "accuracy": round(n_ok / len(rows), 4), "n": len(rows),
        "by_type": {t: {"acc": round(a / b, 3), "n": b} for t, (a, b) in by_type.items()},
        "avg_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 2),
        "max_seconds": max(r["seconds"] for r in rows), "wall": round(time.time() - t0, 1),
    }
    ocr_rows = [r["ocr"] for r in rows if r.get("ocr")]
    if ocr_rows:
        summary["ocr"] = {"avg_sim": round(sum(o["sim"] for o in ocr_rows) / len(ocr_rows), 3),
                          "type_acc": round(sum(o["type_ok"] for o in ocr_rows) / len(ocr_rows), 3),
                          "avg_sec": round(sum(o["sec"] for o in ocr_rows) / len(ocr_rows), 1)}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{args.tag}.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1),
                                          encoding="utf8")


if __name__ == "__main__":
    main()
