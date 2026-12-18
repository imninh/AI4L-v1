"""Gửi ảnh câu hỏi qua server, so với đáp án. python tools/eval_images.py data/test_diagrams [--tag x] [--opts '{}']"""
import json, sys, time, urllib.request, uuid, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--tag", default="img"); ap.add_argument("--opts", default="{}")
a = ap.parse_args()
folder = Path(a.folder); gold = json.loads((folder / "gold.json").read_text(encoding="utf8"))
key = (ROOT / ".app_key").read_text().strip()
rows = []
for name, g in gold.items():
    g = g["answer"] if isinstance(g, dict) else g
    f = folder / f"{name}.png"
    if not f.exists():
        f = folder / f"{name}.jpg"
    png = f.read_bytes(); b = uuid.uuid4().hex
    opts = json.dumps({**json.loads(a.opts), "_eval": True})
    body = (f'--{b}\r\nContent-Disposition: form-data; name="opts"\r\n\r\n{opts}\r\n'
            f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="q.png"\r\nContent-Type: image/png\r\n\r\n').encode() + png + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(__import__("os").environ.get("EVAL_URL", "http://127.0.0.1:8000") + "/api/solve", body, {"Content-Type": f"multipart/form-data; boundary={b}", "X-App-Key": key})
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=300).read())
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            d = json.loads(raw)
        except ValueError:
            d = {"error": f"HTTP {e.code}: {raw[:200]!r}"}
    except Exception as e:  # quá giờ / mất kết nối: ghi nhận là sai, đo tiếp câu sau
        d = {"error": f"{type(e).__name__}: {e}"}
    pred = d.get("answer") or []
    ok = sorted(pred) == sorted(g)
    rows.append({"id": name, "ok": ok, "pred": pred, "gold": g, "code": d.get("code_result"), "text": d.get("question_text"),
                 "reasoning": d.get("reasoning"), "figure": d.get("figure"), "error": d.get("error"), "sec": round(time.time() - t0, 1), "timings": d.get("timings")})
    (ROOT / "results" / f"{a.tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf8")
    print(f"{'✓' if ok else '✗'} {name:16} pred={pred} gold={g} {rows[-1]['sec']}s {d.get('timings')} code={str(d.get('code_result'))[:60]} {d.get('error') or ''}", flush=True)
secs = sorted(r["sec"] for r in rows)
print(f"ĐÚNG {sum(r['ok'] for r in rows)}/{len(rows)} | TB {sum(secs)/len(secs):.1f}s | max {secs[-1]}s")
(ROOT / "results" / f"{a.tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf8")
