"""Scores every outputs/verdicts_*.json against the 26 reference verdicts, next to FACT-PT.

Correct/26, Macro-F1, per-class F1, predicted label counts, and percentile 95% CIs for Macro-F1
and for its paired difference from FACT-PT: 10,000 bootstrap resamples of the 26 claim spans,
seed 42, as in the classification experiments. Also writes outputs/RESULTS.md.
"""

import json
import random

from comum import FACTPT_RUNS, LABELS, OUTPUTS_DIR, ler_json, test_spans


def f1s(gold, pred):
    out = []
    for c in LABELS:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        out.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return out


def macro(gold, pred):
    return sum(f1s(gold, pred)) / len(LABELS)


def bootstrap(rows, preds_a, preds_b=None, n=10000, seed=42):
    rnd = random.Random(seed)
    vals = []
    for _ in range(n):
        idx = rnd.choices(range(len(rows)), k=len(rows))
        g = [rows[i]["gold"] for i in idx]
        v = macro(g, [preds_a[i] for i in idx])
        if preds_b is not None:
            v -= macro(g, [preds_b[i] for i in idx])
        vals.append(v)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def report(name, rows, pred, base):
    gold = [r["gold"] for r in rows]
    f = f1s(gold, pred)
    lo, hi = bootstrap(rows, pred)
    line = (f"{name:34s} {sum(g == p for g, p in zip(gold, pred)):2d}/26  M-F1 {macro(gold, pred):.3f} "
            f"[{lo:.3f}, {hi:.3f}]  F1 S/R/NEI {f[0]:.3f}/{f[1]:.3f}/{f[2]:.3f}  "
            f"pred S/R/NEI {pred.count('Supported')}/{pred.count('Refuted')}/{pred.count('NEI')}")
    if base is not None:
        dlo, dhi = bootstrap(rows, pred, base)
        line += f"  diff vs FACT-PT {macro(gold, pred) - macro(gold, base):+.3f} [{dlo:.3f}, {dhi:.3f}]"
    print(line)
    LINES.append(line)


LINES = []


def main():
    rows = test_spans()
    runs = {x["id"]: x["verdict"] for x in ler_json(FACTPT_RUNS)}
    base = [runs[r["id"]] for r in rows]
    report("FACT-PT", rows, base, None)
    for path in sorted(OUTPUTS_DIR.glob("verdicts_*.json")):
        got = {x["id"]: x for x in json.loads(path.read_text(encoding="utf-8"))}
        missing = [r["id"] for r in rows if r["id"] not in got]
        if missing:
            print(f"{path.name}: {len(missing)} claim spans missing, skipped")
            continue
        bad = sum(not got[r["id"]]["parsed_json"] for r in rows)
        report(path.stem.replace("verdicts_", "RAG "), rows, [got[r["id"]]["pred"] for r in rows], base)
        if bad:
            print(f"   ({bad} answers were not clean JSON; label taken from the text)")
    (OUTPUTS_DIR / "RESULTS.md").write_text("```\n" + "\n".join(LINES) + "\n```\n", encoding="utf-8")


if __name__ == "__main__":
    main()
