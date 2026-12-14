"""Script inference dùng khi thi.

  python src/run.py --file de_thi.docx [--out answers.json]   # trả lời cả file (.docx / .txt / .json)
  python src/run.py                                            # chế độ tương tác: dán câu hỏi, kết thúc bằng dòng trống

Mọi mô hình chạy cục bộ; đặt HF_HUB_OFFLINE=1 để chắc chắn không ra Internet.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from answer import Answerer  # noqa: E402
from llm import LLM  # noqa: E402
from parse_questions import load_questions, parse_text  # noqa: E402
from retriever import Retriever  # noqa: E402


def show(q, letters, info):
    opts = q["options"]
    ans = ", ".join(f"{l}. {opts.get(l, '')}" for l in letters)
    print(f"\n>>> {q['id']} ĐÁP ÁN: {', '.join(letters)}   ({ans})   [{info['seconds']}s]", flush=True)
    if "probs" in info:
        print("    độ tự tin: " + "  ".join(f"{k}={v:.2f}" for k, v in info["probs"].items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--out")
    ap.add_argument("--k", type=int, default=6)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")

    ans = Answerer(Retriever(), LLM(), k=args.k)
    if args.file:
        results = []
        for q in load_questions(args.file):
            letters, info = ans.answer(q)
            show(q, letters, info)
            results.append({"id": q["id"], "answer": letters, "seconds": info["seconds"]})
        if args.out:
            Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf8")
        return

    print("Sẵn sàng. Dán câu hỏi (dạng 'Câu 1. (Chọn 1 đáp án) ...' + các dòng A. B. C. D.), "
          "kết thúc bằng một dòng trống. Ctrl+C để thoát.")
    while True:
        lines = []
        try:
            while True:
                line = input()
                if not line.strip() and lines:
                    break
                lines.append(line)
        except (EOFError, KeyboardInterrupt):
            break
        if lines and not lines[0].lstrip().lower().startswith("câu"):
            lines[0] = "Câu 1. " + lines[0]
        for q in parse_text(lines):
            if not q["options"]:
                print("Không đọc được phương án A/B/C/D.")
                continue
            letters, info = ans.answer(q)
            show(q, letters, info)


if __name__ == "__main__":
    main()
