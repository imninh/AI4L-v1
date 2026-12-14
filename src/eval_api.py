"""Đánh giá QUA SERVER đang chạy (không nạp mô hình lần hai -> team vẫn test được cùng lúc).

  python src/eval_api.py --set all --opts '{"perm": true}' --tag v9_perm --shuffle 2
  --set: sample | dev | dev2 | all (sample+dev) | full (sample+dev+dev2)
"""
import argparse
import json
import random
import time
import urllib.request
import uuid
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    p = ROOT / "data" / name
    return json.load(open(p, encoding="utf8")) if p.exists() else []


def load_set(which):
    sample = load("sample_questions.json")
    gold = load("sample_answers.json")
    for q in sample:
        q["answer"] = gold[q["id"]]["answer"]
    sets = {"sample": sample, "dev": load("dev_extra.json"), "dev2": load("dev_extra2.json"), "book": load("dev_book.json"), "calc": load("dev_calc.json"), "holdout": load("dev_holdout.json"), "user": load("dev_user.json"), "ext": load("dev_ext.json")}
    if which == "all":
        return sets["sample"] + sets["dev"]
    if which == "full":
        return sets["sample"] + sets["dev"] + sets["dev2"]
    if which == "all3":
        return sets["sample"] + sets["dev"] + sets["dev2"] + sets["book"]
    return sets[which]


def post(url, key, fields, tries=40):
    """Gửi câu hỏi; nếu server đang khởi động lại / bận nạp mô hình thì chờ rồi thử lại (không tính là sai)."""
    for i in range(tries):
        try:
            return _post(url, key, fields)
        except Exception as e:  # noqa: BLE001
            if i == tries - 1 or ("503" not in str(e) and "refused" not in str(e).lower()
                                  and "10061" not in str(e) and "reset" not in str(e).lower() and "closed" not in str(e).lower()):
                raise
            time.sleep(5)


def _post(url, key, fields):
    b = uuid.uuid4().hex
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items())
    body += f"--{b}--\r\n".encode()
    req = urllib.request.Request(url, body, {"Content-Type": f"multipart/form-data; boundary={b}", "X-App-Key": key})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def shuffled(q, rng):
    if q["type"] == "tf":
        return q, {k: k for k in q["options"]}
    keys = list(q["options"])
    vals = [q["options"][k] for k in keys]
    order = list(range(len(keys)))
    rng.shuffle(order)
    newopts = {keys[i]: vals[order[i]] for i in range(len(keys))}
    old2new = {keys[order[i]]: keys[i] for i in range(len(keys))}
    return {**q, "options": newopts}, old2new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="all")
    ap.add_argument("--opts", default="{}")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shuffle", type=int, default=1, help="số lượt: lượt 0 giữ thứ tự gốc, các lượt sau xáo phương án")
    ap.add_argument("--ids", default="")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    key = (ROOT / ".app_key").read_text().strip() if (ROOT / ".app_key").exists() else ""
    qs = load_set(args.set)
    if args.ids:
        want = set(args.ids.split(","))
        qs = [q for q in qs if q["id"] in want]
    rows = []
    for rep in range(args.shuffle):
        rng = random.Random(1000 + rep)
        for q in qs:
            gold_type = q["type"]
            q2, m = (q, {k: k for k in q["options"]}) if rep == 0 else shuffled(q, rng)
            gold = sorted(m[g] for g in q["answer"])
            text = f"Câu 1. {q2['question']}\n" + "\n".join(f"{k}. {v}" for k, v in q2["options"].items())
            t0 = time.time()
            try:
                d = post(args.url + "/api/solve", key,
                         {"text": text, "type": "single" if gold_type == "calc" else gold_type, "opts": json.dumps({**json.loads(args.opts), "_eval": True})})
                pred = sorted(d.get("answer") or [])
                err = d.get("error")
            except Exception as e:  # noqa: BLE001
                pred, err, d = [], repr(e), {}
            ok = pred == gold
            rows.append({"id": q["id"], "rep": rep, "type": gold_type, "pred": pred, "gold": gold, "ok": ok,
                         "probs": d.get("probs"), "code_result": d.get("code_result"), "error": err,
                         "seconds": round(time.time() - t0, 2)})
            print(f"{'✓' if ok else '✗'} {q['id']:>4} [{gold_type:6}] pred={','.join(pred):7} gold={','.join(gold):7}"
                  f" {rows[-1]['seconds']:5.1f}s {err or ''}", flush=True)
    by = defaultdict(list)
    for r in rows:
        by[r["type"]].append(r["ok"])
    summary = {"tag": args.tag, "opts": json.loads(args.opts), "set": args.set, "n": len(rows),
               "accuracy": round(sum(r["ok"] for r in rows) / max(len(rows), 1), 4),
               "by_type": {t: {"acc": round(sum(v) / len(v), 3), "n": len(v)} for t, v in by.items()},
               "avg_seconds": round(sum(r["seconds"] for r in rows) / max(len(rows), 1), 2),
               "max_seconds": max((r["seconds"] for r in rows), default=0)}
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump({"summary": summary, "rows": rows}, open(ROOT / "results" / f"{args.tag}.json", "w", encoding="utf8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
